"""Shared helpers: fold context, cached validation scoring, and the validation-only size rule."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from ..metrics import binary_metrics
from ..models import make_dt


def criterion(cfg: dict) -> str:
    return cfg.get("selection", {}).get("criterion", "f1")


def fpr_margin(cfg: dict) -> float:
    return float(cfg.get("selection", {}).get("fpr_margin", 0.02))


def penalised(f1: float, fpr: float, ref_fpr: float, cfg: dict) -> float:
    """Selection score used by the size rule. With criterion 'f1' it is the F1 itself (as pre-specified).
    With 'f1_fpr' a set whose validation FPR is more than `fpr_margin` above the all-features FPR is pushed
    out of the eps window (F1 - 1.0), so the size rule can only pick sets that keep false alarms in check."""
    if criterion(cfg) != "f1_fpr":
        return f1
    return f1 if fpr <= ref_fpr + fpr_margin(cfg) else f1 - 1.0


@dataclass
class Ctx:
    """Everything a selection method may touch: the TRAINING part and the VALIDATION part of one fold.
    The sealed test set is deliberately not reachable from here."""
    Xtr: pd.DataFrame
    ytr: np.ndarray
    Xva: pd.DataFrame
    yva: np.ndarray
    cfg: dict
    seed: int
    cache: dict = field(default_factory=dict)

    @property
    def eps(self) -> float:
        return float(self.cfg.get("selection", {}).get("eps", 0.01))      # paper Eq. 18: one percentage point

    def ref_fpr(self) -> float:
        """Validation FPR of the same Decision Tree trained on ALL columns of this fold (reference for the FPR cap)."""
        if "ref_fpr" not in self.cache:
            cols = list(self.Xtr.columns)
            m = make_dt(self.ytr, self.cfg.get("dt", {}), self.seed).fit(self.Xtr[cols].to_numpy(), self.ytr)
            self.cache["ref_fpr"] = binary_metrics(self.yva, m.predict(self.Xva[cols].to_numpy()))["fpr"]
        return self.cache["ref_fpr"]

    def score(self, cols) -> float:
        """Validation score of the paper's Decision Tree trained on the training part restricted to `cols`.
        criterion 'f1' (pre-specified): the validation F1.
        criterion 'f1_fpr' (amendment): the validation F1, minus 1.0 when the validation FPR exceeds the
        all-features FPR of this fold by more than `fpr_margin`, so such sets never pass the size rule."""
        key = ("dt_score", tuple(sorted(cols)))
        if key not in self.cache:
            cols = list(cols)
            m = make_dt(self.ytr, self.cfg.get("dt", {}), self.seed).fit(self.Xtr[cols].to_numpy(), self.ytr)
            met = binary_metrics(self.yva, m.predict(self.Xva[cols].to_numpy()))
            ref = self.ref_fpr() if criterion(self.cfg) == "f1_fpr" else 0.0
            self.cache[key] = penalised(met["f1"], met["fpr"], ref, self.cfg)
        return self.cache[key]

    def sample_rows(self, X: pd.DataFrame, n: int) -> pd.DataFrame:
        if len(X) <= n:
            return X
        rng = np.random.default_rng(self.seed)
        return X.iloc[np.sort(rng.choice(len(X), n, replace=False))]


def smallest_within(options: list[tuple[int, float, object]], eps: float):
    """options: (size, validation_f1, payload). Returns the option with the smallest size whose F1 is within
    `eps` of the best F1 (paper Eq. 18, but on VALIDATION data). Ties on size go to the higher F1."""
    best = max(o[1] for o in options)
    ok = [o for o in options if o[1] >= best - eps]
    return sorted(ok, key=lambda o: (o[0], -o[1]))[0]


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
