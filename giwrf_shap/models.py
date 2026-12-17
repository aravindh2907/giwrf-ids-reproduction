"""Classifiers. The Decision Tree follows paper Sec. III-E (entropy, class weights, Eq. 24 stopping rules)."""
from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def class_weights(y) -> dict:
    """Paper Eqs. 9-10: w_p = n_n / N, w_n = n_p / N (attack = positive class 1)."""
    y = np.asarray(y).astype(int)
    n_p = int((y == 1).sum()); n_n = int((y == 0).sum()); N = n_p + n_n
    return {1: n_n / N, 0: n_p / N}


def make_dt(y, dt_cfg: dict, seed: int = 0) -> DecisionTreeClassifier:
    """Eq. 24: depth < 11 -> max_depth=10; N_L, N_R >= 20 -> min_samples_leaf=20;
    IG >= 0.00006 -> min_impurity_decrease; leaves < 162 -> max_leaf_nodes=161.
    NOTE: scikit-learn's min_impurity_decrease is weighted by the fraction of samples reaching the node,
    which is close to, but not identical with, a raw information-gain threshold."""
    return DecisionTreeClassifier(
        criterion="entropy", class_weight=class_weights(y), random_state=seed,
        max_depth=dt_cfg.get("max_depth", 10), min_samples_leaf=dt_cfg.get("min_samples_leaf", 20),
        min_impurity_decrease=dt_cfg.get("min_impurity_decrease", 6e-5),
        max_leaf_nodes=dt_cfg.get("max_leaf_nodes", 161))


def make_model(name: str, y, cfg: dict, seed: int = 0):
    name = name.lower()
    if name == "dt":
        return make_dt(y, cfg.get("dt", {}), seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=cfg.get("rf", {}).get("n_estimators", 200),
                                      class_weight=class_weights(y), n_jobs=cfg.get("n_jobs", -1), random_state=seed)
    if name == "xgb":
        from xgboost import XGBClassifier
        y = np.asarray(y).astype(int)
        spw = float((y == 0).sum() / max(1, (y == 1).sum()))
        return XGBClassifier(n_estimators=cfg.get("xgb", {}).get("n_estimators", 300), max_depth=6, learning_rate=0.1,
                             scale_pos_weight=spw, tree_method="hist", n_jobs=cfg.get("n_jobs", -1),
                             random_state=seed, eval_metric="logloss", verbosity=0)
    raise ValueError(f"unknown model {name}")
