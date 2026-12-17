"""Preprocessing fitted on a training part only (paper Eqs. 1-5).

- Categorical features: response coding phi_v = C+_v / C_v (Eqs. 1-3); unseen values fall back to the
  training attack prior pi (Eq. 4). For the rows the coder was fitted on, out-of-fold coding is used so a
  row's own label never contributes to its own encoding (avoids target leakage).
- Numeric features: inf -> NaN, median imputation, then min-max scaling (Eq. 5), all fitted on the training part.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


class ResponseCoder:
    def __init__(self, cat_cols, n_oof: int = 5, seed: int = 0):
        self.cat_cols, self.n_oof, self.seed = list(cat_cols), n_oof, seed
        self.maps: dict[str, pd.Series] = {}
        self.prior = 0.5

    @staticmethod
    def _fit_map(col: pd.Series, y: np.ndarray) -> pd.Series:
        return pd.Series(y, index=col.astype(str).to_numpy()).groupby(level=0).mean()   # C+_v / C_v

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.prior = float(np.mean(y))
        self.maps = {c: self._fit_map(X[c], y) for c in self.cat_cols}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in self.cat_cols:
            out[c] = X[c].astype(str).map(self.maps[c]).fillna(self.prior).astype(float)
        return out

    def fit_transform_oof(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.fit(X, y)                                   # full-train maps are kept for later transform()
        out = pd.DataFrame(index=X.index, columns=self.cat_cols, dtype=float)
        kf = KFold(self.n_oof, shuffle=True, random_state=self.seed)
        for fit_idx, app_idx in kf.split(X):
            sub = ResponseCoder(self.cat_cols).fit(X.iloc[fit_idx], y[fit_idx])
            out.iloc[app_idx] = sub.transform(X.iloc[app_idx]).to_numpy()
        return out


class Preprocessor:
    def __init__(self, cat_cols, num_cols, n_oof: int = 5, seed: int = 0, clip: bool = False):
        self.cat_cols, self.num_cols = list(cat_cols), list(num_cols)
        self.n_oof, self.seed, self.clip = n_oof, seed, clip
        self.coder = ResponseCoder(self.cat_cols, n_oof, seed)
        self.median = None; self.min = None; self.span = None
        self.columns = self.num_cols + self.cat_cols

    def _numeric(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    def _assemble(self, Xnum: pd.DataFrame, Xcat: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([Xnum, Xcat], axis=1)[self.columns]

    def _scale(self, Z: pd.DataFrame) -> pd.DataFrame:
        S = (Z - self.min) / self.span
        S = S.fillna(0.0)
        return S.clip(0.0, 1.0) if self.clip else S

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        Xn = self._numeric(X)
        self.median = Xn.median().fillna(0.0)
        Xn = Xn.fillna(self.median)
        Xc = self.coder.fit_transform_oof(X, y) if self.cat_cols else pd.DataFrame(index=X.index)
        Z = self._assemble(Xn, Xc)
        self.min = Z.min()
        self.span = (Z.max() - Z.min()).replace(0.0, np.nan)
        return self._scale(Z)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xn = self._numeric(X).fillna(self.median)
        Xc = self.coder.transform(X) if self.cat_cols else pd.DataFrame(index=X.index)
        return self._scale(self._assemble(Xn, Xc))
