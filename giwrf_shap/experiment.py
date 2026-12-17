"""Experiment driver: repeated stratified CV for selection, stability consensus, and a single final test evaluation."""
from __future__ import annotations
import json, os, pickle, time
from collections import Counter
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import RepeatedStratifiedKFold
from .data import Dataset
from .metrics import binary_metrics, per_class_detection, mean_pairwise_jaccard, jaccard
from .models import make_dt, make_model
from .pipeline import run_method, USES_GIWRF, METHODS
from .preprocess import Preprocessor
from .selection.common import Ctx, Timer, smallest_within, criterion, penalised
from .selection.giwrf import giwrf_importance


def iter_folds(ds: Dataset, cfg: dict):
    c = cfg["cv"]
    rskf = RepeatedStratifiedKFold(n_splits=c["n_splits"], n_repeats=c["n_repeats"], random_state=cfg["seed"])
    for i, (tr, va) in enumerate(rskf.split(ds.X_train, ds.y_train)):
        pre = Preprocessor(ds.cat_cols, ds.num_cols, seed=cfg["seed"] + i)
        Xtr = pre.fit_transform(ds.X_train.iloc[tr], ds.y_train[tr])           # fitted on the training part only
        Xva = pre.transform(ds.X_train.iloc[va])
        yield i // c["n_splits"], i % c["n_splits"], i, Xtr.reset_index(drop=True), ds.y_train[tr], Xva.reset_index(drop=True), ds.y_train[va]


def _dt_val(Xtr, ytr, Xva, yva, cols, cfg, seed):
    m = make_dt(ytr, cfg.get("dt", {}), seed)
    t0 = time.perf_counter(); m.fit(Xtr[cols].to_numpy(), ytr); fit_ms = 1000 * (time.perf_counter() - t0)
    A = Xva[cols].to_numpy()
    t0 = time.perf_counter(); p = m.predict(A); inf_ms = 1000 * (time.perf_counter() - t0) / max(1, len(A))
    return binary_metrics(yva, p), fit_ms, inf_ms


def selection_phase(ds: Dataset, cfg: dict, methods: list[str], outdir: str, log=print):
    rows, fold_sets, fold_rank, diag_rows = [], {m: [] for m in methods}, {m: [] for m in methods}, []
    for rep, fold, i, Xtr, ytr, Xva, yva in iter_folds(ds, cfg):
        seed = cfg["seed"] + i
        giwrf_s = 0.0; imp = None
        if any(m in USES_GIWRF for m in methods):
            with Timer() as t:
                imp = giwrf_importance(Ctx(Xtr, ytr, Xva, yva, cfg, seed))
            giwrf_s = t.s
        shared = {}                                                            # validation-score / correlation cache shared by methods
        for m in methods:
            ctx = Ctx(Xtr, ytr, Xva, yva, cfg, seed)
            if not cfg.get("fair_timing", False):
                ctx.cache = shared                                             # faster; later methods reuse cached DT scores
            if imp is not None:
                ctx.cache["giwrf_imp"] = imp                                   # shared Stage 1 ranking; its time is added below
            with Timer() as t:
                r = run_method(m, ctx)
            sel = r["features"]
            met, fit_ms, inf_ms = _dt_val(Xtr, ytr, Xva, yva, sel, cfg, seed)
            total_s = t.s + (giwrf_s if m in USES_GIWRF else 0.0)
            rows.append(dict(dataset=ds.name, method=m, repeat=rep, fold=fold, n_features=len(sel),
                             **{f"val_{k}": v for k, v in met.items() if k in ("accuracy", "precision", "recall", "f1", "fpr")},
                             train_ms=fit_ms, infer_ms=inf_ms, select_s=total_s, giwrf_s=giwrf_s if m in USES_GIWRF else 0.0,
                             features=json.dumps(sel)))
            fold_sets[m].append(sel); fold_rank[m].append(r["ranking"])
            if r["diag"]:
                diag_rows.append(dict(dataset=ds.name, method=m, repeat=rep, fold=fold,
                                      **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r["diag"].items()}))
        log(f"[{ds.name}] fold {i + 1} done ({', '.join(f'{m}:{rows[-len(methods) + j]['n_features']}' for j, m in enumerate(methods))})")
        os.makedirs(outdir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "metrics.csv"), index=False)     # incremental save
    if diag_rows:
        pd.DataFrame(diag_rows).to_csv(os.path.join(outdir, "diagnostics.csv"), index=False)
    return pd.DataFrame(rows), fold_sets, fold_rank


def stability_table(ds_name, methods, fold_sets, fold_rank, top_k: int) -> pd.DataFrame:
    out = []
    for m in methods:
        js, jsd = mean_pairwise_jaccard(fold_sets[m])
        tops = [r[:top_k] for r in fold_rank[m]]
        jt, jtd = mean_pairwise_jaccard(tops)
        out.append(dict(dataset=ds_name, method=m, jaccard_sets_mean=js, jaccard_sets_std=jsd,
                        jaccard_topk_mean=jt, jaccard_topk_std=jtd, top_k=top_k,
                        n_features_mean=float(np.mean([len(s) for s in fold_sets[m]]))))
    return pd.DataFrame(out)


def consensus_phase(ds: Dataset, cfg: dict, methods: list[str], fold_sets, log=print):
    """Stability selection: keep features retained in >= tau of the folds. tau is chosen on VALIDATION folds
    (smallest set within eps of the best mean validation F1). The folds used here also produced the per-fold sets,
    so these validation scores are mildly optimistic; the test set is still untouched."""
    taus = cfg.get("stability", {}).get("tau_grid", [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    eps = cfg.get("selection", {}).get("eps", 0.01)
    cand = {}
    freq = {}
    for m in methods:
        cnt = Counter(f for s in fold_sets[m] for f in set(s)); n = len(fold_sets[m])
        freq[m] = {f: c / n for f, c in cnt.items()}
        cand[m] = {}
        for tau in taus:
            cols = sorted([f for f, v in freq[m].items() if v >= tau])
            if cols:
                cand[m][tau] = cols
    scores = {m: {t: [] for t in cand[m]} for m in methods}
    fprs = {m: {t: [] for t in cand[m]} for m in methods}
    refs = []
    for rep, fold, i, Xtr, ytr, Xva, yva in iter_folds(ds, cfg):
        if criterion(cfg) == "f1_fpr":
            refs.append(_dt_val(Xtr, ytr, Xva, yva, list(Xtr.columns), cfg, cfg["seed"] + i)[0]["fpr"])
        for m in methods:
            for tau, cols in cand[m].items():
                met = _dt_val(Xtr, ytr, Xva, yva, cols, cfg, cfg["seed"] + i)[0]
                scores[m][tau].append(met["f1"]); fprs[m][tau].append(met["fpr"])
    ref_mean = float(np.mean(refs)) if refs else 0.0
    final = {}
    for m in methods:
        if not cand[m]:                                                    # no feature survives: fall back to the most frequent ones
            k = int(np.median([len(s) for s in fold_sets[m]]))
            cols = [f for f, _ in sorted(freq[m].items(), key=lambda kv: -kv[1])[:k]]
            final[m] = dict(features=cols, tau=None, val_f1=float("nan"))
            continue
        opts = [(len(c), penalised(float(np.mean(scores[m][t])), float(np.mean(fprs[m][t])), ref_mean, cfg), (t, c))
                for t, c in cand[m].items()]
        size, f1, (tau, cols) = smallest_within(opts, eps)
        final[m] = dict(features=cols, tau=tau, val_f1=float(np.mean(scores[m][tau])))
    return final, freq


def final_phase(ds: Dataset, cfg: dict, methods: list[str], final: dict, freq: dict, outdir: str, log=print):
    """The only place the test set is touched. It is unsealed exactly once."""
    pre = Preprocessor(ds.cat_cols, ds.num_cols, seed=cfg["seed"])
    Xtr = pre.fit_transform(ds.X_train, ds.y_train).reset_index(drop=True)
    ds.test.unseal("final evaluation of the consensus feature sets")
    Xte = pre.transform(ds.test.X).reset_index(drop=True); yte = ds.test.y; cats = ds.test.categories
    os.makedirs(os.path.join(outdir, "models"), exist_ok=True)
    rows, pc_rows, sel_rows = [], [], []
    for m in methods:
        cols = final[m]["features"]
        for mname in cfg.get("final_models", ["dt", "rf", "xgb"]):
            model = make_model(mname, ds.y_train, cfg, cfg["seed"])
            t0 = time.perf_counter(); model.fit(Xtr[cols].to_numpy(), ds.y_train); fit_s = time.perf_counter() - t0
            A = Xte[cols].to_numpy()
            t0 = time.perf_counter(); p = model.predict(A); inf_ms = 1000 * (time.perf_counter() - t0) / len(A)
            size_kb = len(pickle.dumps(model)) / 1024
            met = binary_metrics(yte, p)
            rows.append(dict(dataset=ds.name, method=m, model=mname, n_features=len(cols), tau=final[m]["tau"],
                             consensus_val_f1=final[m]["val_f1"], train_s=fit_s, infer_ms=inf_ms, model_kb=size_kb,
                             **{k: met[k] for k in ("accuracy", "precision", "recall", "f1", "fpr")}))
            if mname == "dt":
                joblib.dump(dict(model=model, features=cols), os.path.join(outdir, "models", f"{m}.joblib"))
                if cats is not None:
                    pc_rows += [dict(dataset=ds.name, method=m, **r) for r in per_class_detection(cats, p)]
        sel_rows += [dict(dataset=ds.name, method=m, feature=f, survival=freq[m].get(f, 0.0), in_final=f in cols)
                     for f in sorted(freq[m], key=lambda x: -freq[m][x])]
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "test_final.csv"), index=False)
    pd.DataFrame(pc_rows).to_csv(os.path.join(outdir, "per_class.csv"), index=False)
    pd.DataFrame(sel_rows).to_csv(os.path.join(outdir, "selected_features.csv"), index=False)
    Xte.sample(min(1000, len(Xte)), random_state=0).to_csv(os.path.join(outdir, "test_sample_preprocessed.csv"), index=False)
    return pd.DataFrame(rows), ds.test.log


def run_dataset(ds: Dataset, cfg: dict, methods: list[str], root: str, log=print) -> dict:
    outdir = os.path.join(root, ds.name)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    metrics, fold_sets, fold_rank = selection_phase(ds, cfg, methods, outdir, log)
    stab = stability_table(ds.name, methods, fold_sets, fold_rank, cfg.get("stability", {}).get("top_k", 10))
    stab.to_csv(os.path.join(outdir, "stability.csv"), index=False)
    final, freq = consensus_phase(ds, cfg, methods, fold_sets, log)
    test, tlog = final_phase(ds, cfg, methods, final, freq, outdir, log)
    meta = dict(dataset=ds.name, seed=cfg["seed"], cv=cfg["cv"], methods=methods, test_set_log=tlog,
                elapsed_s=time.time() - t0, final={m: dict(tau=final[m]["tau"], features=final[m]["features"]) for m in methods})
    with open(os.path.join(outdir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return dict(metrics=metrics, stability=stab, test=test)
