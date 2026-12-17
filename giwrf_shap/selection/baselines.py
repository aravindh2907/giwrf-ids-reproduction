"""Baseline selectors, each reduced to a ranking; the size is then chosen by the same validation rule."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.inspection import permutation_importance
from ..models import make_dt
from .common import Ctx, smallest_within


def _sub(ctx: Ctx, n: int):
    rng = np.random.default_rng(ctx.seed)
    idx = np.sort(rng.choice(len(ctx.Xtr), min(n, len(ctx.Xtr)), replace=False))
    return ctx.Xtr.iloc[idx], ctx.ytr[idx]


def rank_mutual_information(ctx: Ctx) -> list[str]:
    X, y = _sub(ctx, ctx.cfg.get("baselines", {}).get("max_rows", 20000))
    mi = mutual_info_classif(X.to_numpy(), y, random_state=ctx.seed)
    return list(pd.Series(mi, index=X.columns).sort_values(ascending=False).index)


def rank_permutation(ctx: Ctx) -> list[str]:
    m = make_dt(ctx.ytr, ctx.cfg.get("dt", {}), ctx.seed).fit(ctx.Xtr.to_numpy(), ctx.ytr)
    rng = np.random.default_rng(ctx.seed)
    n = min(5000, len(ctx.Xva))
    pos = np.sort(rng.choice(len(ctx.Xva), n, replace=False))          # positional, so labels stay aligned
    pi = permutation_importance(m, ctx.Xva.iloc[pos].to_numpy(), ctx.yva[pos], n_repeats=3,
                                random_state=ctx.seed, scoring="f1")
    return list(pd.Series(pi.importances_mean, index=ctx.Xtr.columns).sort_values(ascending=False).index)


def rank_rfe(ctx: Ctx) -> list[str]:
    b = ctx.cfg.get("baselines", {})
    X, y = _sub(ctx, b.get("max_rows", 20000))
    est = RandomForestClassifier(n_estimators=b.get("rfe_trees", 100), n_jobs=ctx.cfg.get("n_jobs", -1),
                                 random_state=ctx.seed, max_depth=b.get("rfe_depth", 12))
    rfe = RFE(est, n_features_to_select=1, step=b.get("rfe_step", 2)).fit(X.to_numpy(), y)
    return list(pd.Series(rfe.ranking_, index=X.columns).sort_values().index)   # rank 1 = most important


def choose_by_rank(ctx: Ctx, order: list[str]) -> dict:
    p = len(order)
    ks = sorted({min(k, p) for k in ctx.cfg.get("stage1", {}).get("k_grid", [42, 30, 25, 20, 15, 10, 5, 3, 1])}, reverse=True)
    opts = [(k, ctx.score(order[:k]), order[:k]) for k in ks]
    k, f1, cols = smallest_within(opts, ctx.eps)
    return dict(features=cols, f1=f1, ranking=order)
