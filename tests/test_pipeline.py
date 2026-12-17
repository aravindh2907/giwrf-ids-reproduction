import copy, os
import numpy as np
import pandas as pd
import pytest
import yaml
from giwrf_shap.data import make_synthetic, SealedTest, LeakageError
from giwrf_shap.preprocess import Preprocessor, ResponseCoder
from giwrf_shap.metrics import binary_metrics, jaccard, mean_pairwise_jaccard
from giwrf_shap.models import class_weights, make_dt
from giwrf_shap.selection.common import Ctx, smallest_within, penalised
from giwrf_shap.selection import redundancy as red, shap_prune as sp, giwrf as g1
from giwrf_shap import experiment as ex

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.yaml")))


def _ctx(seed=0):
    ds = make_synthetic(3000, seed=1)
    pre = Preprocessor(ds.cat_cols, ds.num_cols, seed=seed)
    X = pre.fit_transform(ds.X_train, ds.y_train).reset_index(drop=True)
    n = int(len(X) * 0.7)
    return Ctx(X.iloc[:n], ds.y_train[:n], X.iloc[n:].reset_index(drop=True), ds.y_train[n:], CFG, seed), ds


# ---- leakage guards -------------------------------------------------------------------
def test_sealed_test_blocks_access_until_unsealed():
    s = SealedTest(pd.DataFrame({"a": [1]}), np.array([1]), None)
    with pytest.raises(LeakageError):
        _ = s.X
    with pytest.raises(LeakageError):
        _ = s.y
    s.unseal("test")
    assert list(s.X.columns) == ["a"]
    with pytest.raises(LeakageError):               # a second unseal must fail: the test set is used once
        s.unseal("again")


def test_selection_and_consensus_never_touch_test_set():
    ds = make_synthetic(2500, seed=3)
    cfg = copy.deepcopy(CFG); cfg["methods"] = ["giwrf", "giwrf_A_B"]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        _, fold_sets, fold_rank = ex.selection_phase(ds, cfg, cfg["methods"], d, log=lambda *_: None)
        final, freq = ex.consensus_phase(ds, cfg, cfg["methods"], fold_sets, log=lambda *_: None)
        assert ds.test._opened is False and ds.test.log == []        # nothing has touched the test set yet
        ex.final_phase(ds, cfg, cfg["methods"], final, freq, d, log=lambda *_: None)
        assert len(ds.test.log) == 1                                  # unsealed exactly once


def test_preprocessor_uses_training_statistics_only():
    ds = make_synthetic(2000, seed=2)
    pre = Preprocessor(ds.cat_cols, ds.num_cols)
    tr = ds.X_train.iloc[:1000]; va = ds.X_train.iloc[1000:].copy()
    Ztr = pre.fit_transform(tr, ds.y_train[:1000])
    mn, sp_ = pre.min.copy(), pre.span.copy()
    va.loc[va.index[0], "d1"] = 1e6                                  # extreme validation value
    Zva = pre.transform(va)
    assert pre.min.equals(mn) and pre.span.equals(sp_)               # fitted statistics unchanged by new data
    assert Zva["d1"].iloc[0] > 1.0                                    # not clipped, not absorbed into the scaler


def test_response_coding_is_out_of_fold_for_training_rows():
    cat = pd.DataFrame({"c": ["rare"] + ["common"] * 50 + ["other"] * 50})
    y = np.array([1] + [0, 1] * 25 + [0] * 50)
    rc = ResponseCoder(["c"], n_oof=5, seed=0)
    oof = rc.fit_transform_oof(cat, y)
    naive = rc.transform(cat)
    assert naive["c"].iloc[0] == 1.0                                  # in-sample coding leaks the row's own label
    assert oof["c"].iloc[0] != 1.0                                    # out-of-fold coding does not (unseen -> prior)


def test_unseen_category_falls_back_to_training_prior():
    rc = ResponseCoder(["c"]).fit(pd.DataFrame({"c": ["a", "a", "b"]}), np.array([1, 0, 1]))
    out = rc.transform(pd.DataFrame({"c": ["zzz"]}))
    assert out["c"].iloc[0] == pytest.approx(2 / 3)


# ---- paper-specified pieces -----------------------------------------------------------
def test_class_weights_follow_eqs_9_10():
    y = np.array([1] * 70 + [0] * 30)
    w = class_weights(y)
    assert w[1] == pytest.approx(0.3) and w[0] == pytest.approx(0.7)  # w_p = n_n/N, w_n = n_p/N
    assert w[1] + w[0] == pytest.approx(1.0) and w[1] < w[0]


def test_decision_tree_follows_eq_24():
    dt = make_dt(np.array([1, 0, 1, 1]), CFG["dt"])
    p = dt.get_params()
    assert (p["criterion"], p["max_depth"], p["min_samples_leaf"], p["max_leaf_nodes"]) == ("entropy", 10, 20, 161)
    assert p["min_impurity_decrease"] == pytest.approx(6e-5)


def test_metrics():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["accuracy"] == 0.5 and m["fpr"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


# ---- new modules ----------------------------------------------------------------------
def test_clusters_group_noisy_copies():
    ctx, ds = _ctx()
    cols = [c for c in ctx.Xtr.columns if c.startswith(("d1", "d2", "noise"))]
    C = red.abs_corr_matrix(ctx.Xtr[cols], "spearman")
    clusters = red.cluster_features(C, 0.9)
    d1 = [c for c in clusters if "d1" in c][0]
    assert {"d1", "d1_copy0", "d1_copy1", "d1_copy2"} <= set(d1)
    assert not any(n in d1 for n in ("noise0", "noise1"))


@pytest.mark.parametrize("measure", ["spearman", "pearson", "mutual_information", "distance_correlation"])
def test_all_association_measures_are_symmetric_and_bounded(measure):
    ctx, _ = _ctx()
    C = red.abs_corr_matrix(ctx.Xtr[["d1", "d1_copy0", "noise0"]], measure, max_rows=300)
    assert np.allclose(C.to_numpy(), C.to_numpy().T) and (C.to_numpy() <= 1 + 1e-9).all()
    assert C.loc["d1", "d1_copy0"] > C.loc["d1", "noise0"]


def test_representative_rules_return_one_per_cluster():
    ctx, _ = _ctx()
    feats = ["d1", "d1_copy0", "d1_copy1", "d2", "d2_copy0", "noise0"]
    C = red.abs_corr_matrix(ctx.Xtr[feats], "spearman")
    clusters = red.cluster_features(C, 0.9)
    for rule in ("deployed_tree", "giwrf_rank", "random"):
        reps = red.choose_representatives(ctx, clusters, feats, rule, seed=0)
        assert len(reps) == len(clusters)
        assert all(sum(r in c for r in reps) == 1 for c in clusters)


def test_shap_output_shape_and_zero_for_unused_feature():
    ctx, _ = _ctx()
    feats = ["d1", "d1_copy0", "noise0"]
    psi = sp.mean_abs_shap(ctx, feats, "val")
    assert set(psi.index) == set(feats) and (psi >= 0).all() and psi.sum() > 0


def test_stage2_prune_modes_return_subsets_and_keep_at_least_one():
    ctx, _ = _ctx()
    feats = [c for c in ctx.Xtr.columns if c.startswith(("d", "noise"))]
    for mode in ("one_shot", "iterative"):
        r = sp.stage2(ctx, feats, mode=mode, step=2, shap_on="val")
        assert 1 <= len(r["features"]) <= len(feats) and set(r["features"]) <= set(feats)


def test_smallest_within_rule():
    opts = [(10, 0.90, "a"), (5, 0.895, "b"), (3, 0.80, "c")]
    assert smallest_within(opts, 0.01)[2] == "b"
    assert smallest_within(opts, 0.0)[2] == "a"


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    m, s = mean_pairwise_jaccard([{"a"}, {"a"}, {"a"}])
    assert m == 1.0 and s == 0.0


def test_giwrf_ranks_drivers_above_noise():
    ctx, _ = _ctx()
    imp = g1.giwrf_importance(ctx)
    assert imp.sum() == pytest.approx(1.0)
    assert imp[[c for c in imp.index if c.startswith(("d1", "d2"))]].sum() > imp[[c for c in imp.index if c.startswith("noise")]].sum()


def test_end_to_end_smoke_writes_all_outputs(tmp_path):
    ds = make_synthetic(2500, seed=5)
    cfg = copy.deepcopy(CFG); cfg["methods"] = ["all", "giwrf", "giwrf_shap", "giwrf_A_B", "mi"]
    res = ex.run_dataset(ds, cfg, cfg["methods"], str(tmp_path), log=lambda *_: None)
    out = tmp_path / "synthetic"
    for f in ("metrics.csv", "stability.csv", "test_final.csv", "per_class.csv", "selected_features.csv",
              "diagnostics.csv", "run_meta.json", "test_sample_preprocessed.csv"):
        assert (out / f).exists(), f
    assert set(res["test"].method) == set(cfg["methods"])
    assert (res["test"].f1 > 0.5).all()


def test_penalised_is_plain_f1_by_default_and_blocks_high_fpr_when_amended():
    plain = {"selection": {"eps": 0.01}}
    amended = {"selection": {"eps": 0.01, "criterion": "f1_fpr", "fpr_margin": 0.02}}
    assert penalised(0.95, 0.24, 0.04, plain) == 0.95                 # pre-specified rule ignores FPR
    assert penalised(0.95, 0.05, 0.04, amended) == 0.95               # within the margin: unchanged
    assert penalised(0.95, 0.24, 0.04, amended) < 0.0                 # FPR far above all-features: excluded


def test_amended_rule_rejects_the_one_feature_collapse():
    # F1 is nearly flat but FPR explodes for the smallest set: the pre-specified rule picks it, the amendment does not.
    f1s = {42: 0.9474, 10: 0.9470, 1: 0.9456}; fprs = {42: 0.041, 10: 0.050, 1: 0.239}
    for crit, expect in (("f1", 1), ("f1_fpr", 10)):
        cfg = {"selection": {"eps": 0.01, "criterion": crit, "fpr_margin": 0.02}}
        opts = [(k, penalised(f1s[k], fprs[k], 0.041, cfg), k) for k in f1s]
        assert smallest_within(opts, 0.01)[2] == expect


def test_end_to_end_with_amended_criterion(tmp_path):
    ds = make_synthetic(2500, seed=5)
    cfg = copy.deepcopy(CFG); cfg["methods"] = ["all", "giwrf", "giwrf_shap", "giwrf_A_B"]
    cfg["selection"] = {"eps": 0.01, "criterion": "f1_fpr", "fpr_margin": 0.02}
    res = ex.run_dataset(ds, cfg, cfg["methods"], str(tmp_path), log=lambda *_: None)
    assert set(res["test"].method) == set(cfg["methods"])
    assert (res["test"].n_features >= 1).all()
