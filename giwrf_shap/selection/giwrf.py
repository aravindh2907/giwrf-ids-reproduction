"""Stage 1: GIWRF ranking (paper Sec. III-B) and candidate-set selection (Eqs. 12-18) on VALIDATION data.

Implementation note: the ensemble is a scikit-learn Random Forest with Gini impurity and the class weights of
Eqs. 9-10 passed as sample weights. scikit-learn's `feature_importances_` is the (normalised) sum over trees and
split nodes of the weighted impurity decrease, which is Eq. 11 up to the exact definition of the node weight w_{y_tau}
(the paper does not define it for mixed nodes). Please compare with your own implementation of Eq. 11.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from ..models import class_weights
from .common import Ctx, smallest_within


def giwrf_importance(ctx: Ctx) -> pd.Series:
    key = "giwrf_imp"
    if key in ctx.cache:
        return ctx.cache[key]
    g = ctx.cfg.get("giwrf", {})
    rf = RandomForestClassifier(
        n_estimators=g.get("n_trees", 500), criterion="gini", class_weight=class_weights(ctx.ytr),
        max_features=g.get("max_features", "sqrt"), min_samples_leaf=g.get("min_samples_leaf", 1),
        max_depth=g.get("max_depth", None), n_jobs=ctx.cfg.get("n_jobs", -1), random_state=ctx.seed)
    rf.fit(ctx.Xtr.to_numpy(), ctx.ytr)
    imp = pd.Series(rf.feature_importances_, index=ctx.Xtr.columns).sort_values(ascending=False)
    ctx.cache[key] = imp
    return imp


def stage1(ctx: Ctx) -> dict:
    """Returns the candidate set F0 and diagnostics. Modes (cfg.stage1.mode):
       topk_eff  : smallest K in the grid within eps of the best validation F1 (paper Eq. 18)
       topk_best : K maximising validation F1 (paper Eq. 15)
       threshold : feature set S_theta = {f : Ig(f) >= theta}, theta chosen like Eq. 18 (paper Eq. 12)"""
    s1 = ctx.cfg.get("stage1", {})
    imp = giwrf_importance(ctx)
    order = list(imp.index)
    mode = s1.get("mode", "topk_eff")
    p = len(order)
    if mode == "threshold":
        opts = []
        for th in s1.get("theta_grid", [0.0, 0.005, 0.01, 0.02, 0.03]):
            cols = [f for f in order if imp[f] >= th]
            if len(cols) >= 1:
                opts.append((len(cols), ctx.score(cols), (cols, th)))
        size, f1, (cols, th) = smallest_within(opts, ctx.eps)
        return dict(features=cols, ranking=order, importance=imp, chosen=dict(theta=th), f1=f1)
    ks = sorted({min(k, p) for k in s1.get("k_grid", [42, 30, 25, 20, 15, 10, 5, 3, 1])}, reverse=True)
    opts = [(k, ctx.score(order[:k]), order[:k]) for k in ks]
    if mode == "topk_best":
        k, f1, cols = max(opts, key=lambda o: o[1])
    else:
        k, f1, cols = smallest_within(opts, ctx.eps)
    return dict(features=cols, ranking=order, importance=imp, chosen=dict(K=k), f1=f1)
