"""Stage 1.5: redundancy clustering with a deployed-model-aware representative rule (new in corrected Paper 1)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_regression
from .common import Ctx, smallest_within


def _dcor(a: np.ndarray, b: np.ndarray) -> float:
    A = np.abs(a[:, None] - a[None, :]); B = np.abs(b[:, None] - b[None, :])
    A = A - A.mean(0) - A.mean(1)[:, None] + A.mean()
    B = B - B.mean(0) - B.mean(1)[:, None] + B.mean()
    dcov = (A * B).mean(); va = (A * A).mean(); vb = (B * B).mean()
    return float(np.sqrt(dcov / np.sqrt(va * vb))) if va > 0 and vb > 0 and dcov > 0 else 0.0


def abs_corr_matrix(X: pd.DataFrame, measure: str = "spearman", max_rows: int = 2000, seed: int = 0) -> pd.DataFrame:
    """|association| between feature pairs, in [0, 1]. measure: spearman | pearson | mutual_information | distance_correlation"""
    cols = list(X.columns)
    if measure in ("spearman", "pearson"):
        M = X.corr(method=measure).abs().fillna(0.0).to_numpy().copy()
        np.fill_diagonal(M, 1.0)
        return pd.DataFrame(M, index=cols, columns=cols)
    rng = np.random.default_rng(seed)
    S = X.iloc[np.sort(rng.choice(len(X), min(len(X), max_rows), replace=False))] if len(X) > max_rows else X
    M = np.eye(len(cols))
    for i in range(len(cols)):
        if measure == "mutual_information":
            mi = mutual_info_regression(S.drop(columns=cols[i]).to_numpy(), S[cols[i]].to_numpy(), random_state=seed)
            others = [j for j in range(len(cols)) if j != i]
            for j, v in zip(others, mi):                       # normalised MI proxy: 1 - exp(-2 MI)
                M[i, j] = max(M[i, j], 1 - np.exp(-2 * v))
        elif measure == "distance_correlation":
            for j in range(i + 1, len(cols)):
                M[i, j] = M[j, i] = _dcor(S[cols[i]].to_numpy(), S[cols[j]].to_numpy())
        else:
            raise ValueError(measure)
    M = np.maximum(M, M.T)
    return pd.DataFrame(M, index=cols, columns=cols)


def cluster_features(C: pd.DataFrame, threshold: float) -> list[list[str]]:
    """Average-linkage clustering on distance 1-|corr|; features with |corr| >= threshold (on average) share a cluster."""
    cols = list(C.columns)
    if len(cols) == 1:
        return [cols]
    D = 1.0 - C.to_numpy()
    D = (D + D.T) / 2; np.fill_diagonal(D, 0.0); D = np.clip(D, 0.0, None)
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for c, l in zip(cols, lab):
        groups.setdefault(int(l), []).append(c)
    return list(groups.values())


def choose_representatives(ctx: Ctx, clusters, rank: list[str], rule: str, seed: int = 0) -> list[str]:
    """One feature per cluster. Rules:
       deployed_tree : the member giving the best VALIDATION F1 of the deployed Decision Tree (ties -> higher GIWRF rank)
       giwrf_rank    : member with the highest GIWRF rank (baseline)
       random        : random member (control)"""
    pos = {f: i for i, f in enumerate(rank)}
    rng = np.random.default_rng(seed)
    reps = {}
    for cl in clusters:                                           # start from the GIWRF-best member everywhere
        reps[tuple(cl)] = min(cl, key=lambda f: pos.get(f, 1e9))
    if rule == "giwrf_rank":
        return list(reps.values())
    if rule == "random":
        return [cl[int(rng.integers(len(cl)))] for cl in clusters]
    if rule != "deployed_tree":
        raise ValueError(rule)
    for cl in sorted(clusters, key=lambda c: -len(c)):            # greedy, largest clusters first
        if len(cl) == 1:
            continue
        others = [reps[tuple(o)] for o in clusters if o is not cl]
        best = max(cl, key=lambda f: (round(ctx.score(others + [f]), 12), -pos.get(f, 1e9)))
        reps[tuple(cl)] = best
    return [reps[tuple(cl)] for cl in clusters]


def run_redundancy(ctx: Ctx, features: list[str], rank: list[str]) -> dict:
    """Choose the correlation threshold on VALIDATION data (smallest set within eps of the best), then return
    the reduced feature list. cfg.redundancy.mode: 'hard' keeps one representative per cluster;
    'grouped' keeps all features but returns the cluster partition so SHAP can be summed per cluster."""
    r = ctx.cfg.get("redundancy", {})
    measure = r.get("measure", "spearman")
    key = ("corr", measure, tuple(features))
    if key not in ctx.cache:
        ctx.cache[key] = abs_corr_matrix(ctx.Xtr[features], measure, r.get("max_rows", 2000), ctx.seed)
    C = ctx.cache[key]
    opts = []
    for t in r.get("threshold_grid", [0.80, 0.85, 0.90, 0.95]):
        clusters = cluster_features(C, t)
        reps = choose_representatives(ctx, clusters, rank, r.get("rule", "deployed_tree"), ctx.seed)
        opts.append((len(reps), ctx.score(reps), (t, clusters, reps)))
    size, f1, (t, clusters, reps) = smallest_within(opts, ctx.eps)
    multi = [c for c in clusters if len(c) > 1]
    out = dict(threshold=t, clusters=clusters, n_multi_clusters=len(multi), f1=f1,
               features=reps if r.get("mode", "hard") == "hard" else list(features),
               groups=[[f] for f in reps] if r.get("mode", "hard") == "hard" else clusters)
    return out
