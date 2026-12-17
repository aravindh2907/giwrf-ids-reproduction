"""Method registry. Every method sees only a fold context (training part + validation part) and returns a
selected feature list plus diagnostics. Nothing here can reach the sealed test set."""
from __future__ import annotations
import copy
import pandas as pd
from .selection.common import Ctx
from .selection import giwrf as g1, redundancy as red, shap_prune as sp, baselines as bl

USES_GIWRF = {"giwrf", "giwrf_shap", "giwrf_A", "giwrf_A_shap", "giwrf_B", "giwrf_A_B", "giwrf_A_B_grouped"}


def _stage2plus_args(ctx: Ctx) -> dict:
    s = ctx.cfg.get("stage2plus", {})
    return dict(mode=s.get("mode", "one_shot"), step=int(s.get("step", 1)), shap_on=s.get("shap_on", "val"))


def _out(features, ranking=None, **diag):
    return dict(features=list(features), ranking=list(ranking if ranking is not None else features), diag=diag)


def m_all(ctx):
    return _out(ctx.Xtr.columns)


def m_giwrf(ctx):
    s1 = g1.stage1(ctx)
    d = dict(stage1_n=len(s1["features"]), **{f"stage1_{k}": v for k, v in s1["chosen"].items()})
    dg = ctx.cfg.get("diagnosis", {})
    if dg.get("enabled", True):
        C = red.abs_corr_matrix(ctx.Xtr[s1["features"]], "spearman")
        sd = sp.shadow_diagnosis(ctx, s1["features"], s1["ranking"], C, dg.get("top_k", 10), dg.get("threshold", 0.9))
        d.update({f"diag_{k}": v for k, v in sd.items()})
    return _out(s1["features"], s1["ranking"], **d)


def m_shap_only(ctx):
    r = sp.stage2(ctx, list(ctx.Xtr.columns), mode="one_shot", shap_on="train")
    return _out(r["features"], list(r["psi"].index))


def m_giwrf_shap(ctx):                      # the paper's current method, with selection moved off the test set
    s1 = g1.stage1(ctx)
    r = sp.stage2(ctx, s1["features"], mode="one_shot", shap_on="train")
    return _out(r["features"], list(r["psi"].index), stage1_n=len(s1["features"]))


def m_giwrf_A(ctx):
    s1 = g1.stage1(ctx)
    a = red.run_redundancy(ctx, s1["features"], s1["ranking"])
    return _out(a["features"], a["features"], stage1_n=len(s1["features"]), corr_threshold=a["threshold"],
                n_multi_clusters=a["n_multi_clusters"], clusters=a["clusters"])


def m_giwrf_A_shap(ctx):
    s1 = g1.stage1(ctx)
    a = red.run_redundancy(ctx, s1["features"], s1["ranking"])
    r = sp.stage2(ctx, a["features"], mode="one_shot", shap_on="train")
    return _out(r["features"], list(r["psi"].index), corr_threshold=a["threshold"], n_multi_clusters=a["n_multi_clusters"])


def m_giwrf_B(ctx):
    s1 = g1.stage1(ctx)
    r = sp.stage2(ctx, s1["features"], **_stage2plus_args(ctx))
    return _out(r["features"], list(r["psi"].index), stage1_n=len(s1["features"]))


def _giwrf_A_B(ctx, mode):
    c2 = copy.copy(ctx); c2.cfg = copy.deepcopy(ctx.cfg); c2.cfg.setdefault("redundancy", {})["mode"] = mode
    s1 = g1.stage1(ctx)
    a = red.run_redundancy(c2, s1["features"], s1["ranking"])
    r = sp.stage2(ctx, a["features"], groups=a["groups"], **_stage2plus_args(ctx))
    return _out(r["features"], list(r["psi"].index), corr_threshold=a["threshold"],
                n_multi_clusters=a["n_multi_clusters"], clusters=a["clusters"])


def m_giwrf_A_B(ctx):
    return _giwrf_A_B(ctx, ctx.cfg.get("redundancy", {}).get("mode", "hard"))


def m_giwrf_A_B_grouped(ctx):
    return _giwrf_A_B(ctx, "grouped")


def m_mi(ctx):
    o = bl.rank_mutual_information(ctx); r = bl.choose_by_rank(ctx, o); return _out(r["features"], o)


def m_perm(ctx):
    o = bl.rank_permutation(ctx); r = bl.choose_by_rank(ctx, o); return _out(r["features"], o)


def m_rfe(ctx):
    o = bl.rank_rfe(ctx); r = bl.choose_by_rank(ctx, o); return _out(r["features"], o)


def m_shap_rfe(ctx):                        # plain iterative SHAP-guided RFE from all features
    s = _stage2plus_args(ctx)
    r = sp.stage2(ctx, list(ctx.Xtr.columns), mode="iterative", step=s["step"], shap_on="train")
    return _out(r["features"], list(r["psi"].index))


METHODS = {
    "all": m_all, "giwrf": m_giwrf, "shap_only": m_shap_only, "giwrf_shap": m_giwrf_shap,
    "giwrf_A": m_giwrf_A, "giwrf_A_shap": m_giwrf_A_shap, "giwrf_B": m_giwrf_B,
    "giwrf_A_B": m_giwrf_A_B, "giwrf_A_B_grouped": m_giwrf_A_B_grouped,
    "mi": m_mi, "perm": m_perm, "rfe": m_rfe, "shap_rfe": m_shap_rfe,
}


def run_method(name: str, ctx: Ctx) -> dict:
    if name not in METHODS:
        raise KeyError(f"unknown method {name}; available: {sorted(METHODS)}")
    return METHODS[name](ctx)
