"""Stage 2 (original, paper Eqs. 19-20) and Stage 2+ (extended): SHAP pruning on the deployed Decision Tree.

Extensions over the original Stage 2 (each switchable in the config):
  * SHAP is computed on a VALIDATION sample (shap_on = 'val') instead of test instances;
  * attributions are summed per correlated cluster, and whole clusters are pruned (`groups`);
  * the pruning depth d is not hand-picked: the smallest feature set within eps of the best validation F1 is used;
  * 'iterative' mode retrains and recomputes SHAP after each removal round (SHAP-guided RFE).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import shap
from ..models import make_dt
from .common import Ctx, smallest_within


def shap_class1(model, X: np.ndarray) -> np.ndarray:
    """Per-instance attributions for the attack class, robust to the different shapes SHAP versions return."""
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1] if sv.shape[2] > 1 else sv[:, :, 0]
    return sv


def mean_abs_shap(ctx: Ctx, features: list[str], shap_on: str = "val") -> pd.Series:
    """Eq. 19: psi_f = mean_i |a_f(i)| over a fixed-size sample (here drawn from the validation or training part)."""
    s = ctx.cfg.get("shap", {})
    model = make_dt(ctx.ytr, ctx.cfg.get("dt", {}), ctx.seed).fit(ctx.Xtr[features].to_numpy(), ctx.ytr)
    src = ctx.Xva if shap_on == "val" else ctx.Xtr
    S = ctx.sample_rows(src[features], int(s.get("n_samples", 2000)))
    sv = shap_class1(model, S.to_numpy())
    return pd.Series(np.abs(sv).mean(axis=0), index=features)


def _group_importance(psi: pd.Series, groups: list[list[str]]) -> pd.Series:
    return pd.Series({",".join(g): float(psi[g].sum()) for g in groups})


def stage2(ctx: Ctx, features: list[str], groups: list[list[str]] | None = None,
           mode: str = "one_shot", step: int = 1, shap_on: str = "val") -> dict:
    groups = groups or [[f] for f in features]
    psi0 = mean_abs_shap(ctx, features, shap_on)
    options = [(len(features), ctx.score(features), list(features))]
    if mode == "one_shot":
        gi = _group_importance(psi0, groups).sort_values()
        order = [g.split(",") for g in gi.index]               # least important first
        keep = list(features)
        for g in order[:-1]:
            keep = [f for f in keep if f not in g]
            if keep:
                options.append((len(keep), ctx.score(keep), list(keep)))
    elif mode == "iterative":
        cur_groups, keep = [list(g) for g in groups], list(features)
        while len(cur_groups) > 1:
            psi = mean_abs_shap(ctx, keep, shap_on)
            gi = _group_importance(psi, cur_groups).sort_values()
            drop = [g.split(",") for g in gi.index[:max(1, step)]][: len(cur_groups) - 1]
            drop_f = {f for g in drop for f in g}
            cur_groups = [g for g in cur_groups if not (set(g) & drop_f)]
            keep = [f for f in keep if f not in drop_f]
            if not keep:
                break
            options.append((len(keep), ctx.score(keep), list(keep)))
    else:
        raise ValueError(mode)
    size, f1, sel = smallest_within(options, ctx.eps)
    return dict(features=sel, f1=f1, psi=psi0.sort_values(ascending=False), path=[(o[0], o[1]) for o in options])


def shadow_diagnosis(ctx: Ctx, features: list[str], giwrf_rank: list[str], C: pd.DataFrame,
                     top_k: int = 10, thr: float = 0.9) -> dict:
    """How many of the GIWRF top-k features are 'shadowed' in the deployed tree: their mean |SHAP| is ~0 although a
    strongly correlated partner (|rho| >= thr) carries non-zero attribution (the dttl/sttl situation)."""
    psi = mean_abs_shap(ctx, features, "train")
    top = [f for f in giwrf_rank if f in features][:top_k]
    shadowed = []
    for f in top:
        if psi[f] <= 1e-9:
            partners = [g for g in features if g != f and C.loc[f, g] >= thr and psi[g] > 1e-9] if f in C.index else []
            if partners:
                shadowed.append(f)
    return dict(top_k=len(top), n_zero_shap=int(sum(psi[f] <= 1e-9 for f in top)), n_shadowed=len(shadowed),
                shadowed=shadowed)
