"""Dataset loaders, a synthetic generator for tests, and a sealed test container.

Every loader returns a `Dataset` with raw (un-preprocessed) frames. Preprocessing is fitted later,
inside each CV fold, so no statistic is ever computed on held-out rows.
"""
from __future__ import annotations
import glob
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class LeakageError(RuntimeError):
    pass


class SealedTest:
    """Holds the official test set. Any access before `unseal()` raises LeakageError.
    `unseal()` may be called once; the access is logged so the paper can state the test set was used once."""

    def __init__(self, X: pd.DataFrame, y: np.ndarray, categories: np.ndarray | None):
        self._X, self._y, self._cat = X, y, categories
        self._opened = False
        self.log: list[str] = []

    def unseal(self, reason: str):
        if self._opened:
            raise LeakageError("test set already unsealed once; it must be used a single time")
        self._opened = True
        self.log.append(f"unsealed: {reason}")
        return self

    def _guard(self):
        if not self._opened:
            raise LeakageError("test set accessed before the final evaluation step")

    @property
    def X(self):
        self._guard(); return self._X

    @property
    def y(self):
        self._guard(); return self._y

    @property
    def categories(self):
        self._guard(); return self._cat


@dataclass
class Dataset:
    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    cat_train: np.ndarray | None
    test: SealedTest
    cat_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)


def _split_cols(X: pd.DataFrame):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    return cat, num


def load_unsw_nb15(path: str) -> Dataset:
    """Expects UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv (official split) in `path`."""
    tr = pd.read_csv(os.path.join(path, "UNSW_NB15_training-set.csv"))
    te = pd.read_csv(os.path.join(path, "UNSW_NB15_testing-set.csv"))
    if len(tr) < len(te):
        # The public CSVs are named the other way round: "training-set" holds 82,332 rows and
        # "testing-set" holds 175,341. The paper's official split trains on 175,341 and tests on 82,332.
        print(f"[unsw_nb15] file named training-set has {len(tr)} rows < testing-set {len(te)}: "
              f"swapping so the larger file is the training split (official 175,341 / 82,332)")
        tr, te = te, tr
    drop = [c for c in ("id", "attack_cat", "label") if c in tr.columns]
    ytr, yte = tr["label"].to_numpy().astype(int), te["label"].to_numpy().astype(int)
    ctr = tr["attack_cat"].astype(str).to_numpy() if "attack_cat" in tr else None
    cte = te["attack_cat"].astype(str).to_numpy() if "attack_cat" in te else None
    Xtr, Xte = tr.drop(columns=drop), te.drop(columns=drop)
    cat, num = _split_cols(Xtr)
    return Dataset("unsw_nb15", Xtr, ytr, ctr, SealedTest(Xte[Xtr.columns], yte, cte), cat, num)


def _stratified_split(X, y, cats, seed, test_size):
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    pick = (lambda a, i: None if a is None else a[i])
    return X.iloc[tr].reset_index(drop=True), y[tr], pick(cats, tr), X.iloc[te].reset_index(drop=True), y[te], pick(cats, te)


def load_cicids2017(path: str, seed: int = 42, test_size: float = 0.3, max_rows: int | None = None) -> Dataset:
    """Concatenates all *.csv in `path`. No official split exists: a fixed stratified split is made here."""
    files = sorted(glob.glob(os.path.join(path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no CSV files in {path}")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.replace([np.inf, -np.inf], np.nan).drop_duplicates().reset_index(drop=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    label = df["Label"].astype(str).str.strip()
    y = (label.str.upper() != "BENIGN").to_numpy().astype(int)
    X = df.drop(columns=["Label"])
    X = X.loc[:, X.nunique(dropna=True) > 1]          # constant columns carry no information
    cat, num = _split_cols(X)
    Xtr, ytr, ctr, Xte, yte, cte = _stratified_split(X, y, label.to_numpy(), seed, test_size)
    return Dataset("cicids2017", Xtr, ytr, ctr, SealedTest(Xte, yte, cte), cat, num)


def load_ton_iot(path: str, seed: int = 42, test_size: float = 0.3) -> Dataset:
    """Network TON_IoT 'Train_Test_Network.csv' (columns: label, type, ...). Fixed stratified split."""
    f = os.path.join(path, "Train_Test_Network.csv")
    df = pd.read_csv(f, low_memory=False).replace([np.inf, -np.inf], np.nan)
    y = df["label"].to_numpy().astype(int)
    cats = df["type"].astype(str).to_numpy() if "type" in df else None
    X = df.drop(columns=[c for c in ("label", "type") if c in df.columns])
    id_like = [c for c in X.columns if c.lower() in ("ts", "date", "time", "src_ip", "dst_ip")]
    X = X.drop(columns=id_like)                        # identifiers would leak the label by memorisation
    cat, num = _split_cols(X)
    Xtr, ytr, ctr, Xte, yte, cte = _stratified_split(X, y, cats, seed, test_size)
    return Dataset("ton_iot", Xtr, ytr, ctr, SealedTest(Xte, yte, cte), cat, num)


def make_synthetic(n: int = 6000, seed: int = 0, test_size: float = 0.3) -> Dataset:
    """Imbalanced toy data with built-in redundancy: several features are noisy copies of 'driver'
    features, which reproduces the 'shadowed feature' situation (GIWRF over-ranks the copies)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.65).astype(int)             # attacks are the majority, as in UNSW-NB15
    d1 = y * 1.5 + rng.normal(0, 1, n)
    d2 = y * 1.0 + rng.normal(0, 1, n)
    d3 = rng.normal(0, 1, n) + 0.8 * y * rng.normal(1, 0.5, n)
    cols = {"d1": d1, "d2": d2, "d3": d3}
    for i in range(3):                                  # noisy copies of d1 (shadowed / redundant)
        cols[f"d1_copy{i}"] = d1 + rng.normal(0, 0.15, n)
    for i in range(2):
        cols[f"d2_copy{i}"] = d2 + rng.normal(0, 0.15, n)
    for i in range(8):                                  # pure noise
        cols[f"noise{i}"] = rng.normal(0, 1, n)
    X = pd.DataFrame(cols)
    X["proto"] = np.where(rng.random(n) < 0.2 + 0.4 * y, "tcp", np.where(rng.random(n) < 0.5, "udp", "icmp"))
    X["state"] = np.where(y == 1, rng.choice(["FIN", "CON", "INT"], n, p=[.5, .3, .2]), rng.choice(["FIN", "CON", "INT"], n, p=[.2, .3, .5]))
    cats = np.where(y == 1, rng.choice(["DoS", "Exploits", "Generic"], n), "Normal")
    cat, num = _split_cols(X)
    Xtr, ytr, ctr, Xte, yte, cte = _stratified_split(X, y, cats, seed, test_size)
    return Dataset("synthetic", Xtr, ytr, ctr, SealedTest(Xte, yte, cte), cat, num)


def load_dataset(name: str, cfg: dict) -> Dataset:
    d = cfg["datasets"][name]
    if name == "synthetic":
        return make_synthetic(**{k: v for k, v in d.items() if k in ("n", "seed")})
    if name == "unsw_nb15":
        return load_unsw_nb15(d["path"])
    if name == "cicids2017":
        return load_cicids2017(d["path"], d.get("seed", 42), d.get("test_size", 0.3), d.get("max_rows"))
    if name == "ton_iot":
        return load_ton_iot(d["path"], d.get("seed", 42), d.get("test_size", 0.3))
    raise ValueError(name)