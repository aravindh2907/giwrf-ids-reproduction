"""
time_complexity.py
--------------------
Measures the time complexity the original paper's own Conclusion names
as unaddressed future work: "this work did not perform ... time
complexity analysis." Covers every stage of this study's pipeline:

  1. GIWRF Random Forest importance computation (Eq. 3-6) - one-time cost
  2. SHAP TreeExplainer computation - the proposed method's own overhead
  3. Decision Tree training time, at each feature count tested
  4. Decision Tree inference latency (single-sample and batch), at
     each feature count tested

Reported across four configurations for direct comparison:
  - 42 features (full baseline)
  - 26 features (paper-method threshold, theta=0.01)
  - 20 features (empirical top-N optimum)
  - 17 features (SHAP-refined best configuration)

IMPORTANT: feature-list files in this repo may lack a trailing newline
on the last entry. load_feature_list() below handles this correctly by
splitting on any whitespace/newline and filtering empty strings, rather
than relying on a naive line count - this avoids the "25 instead of 26
features" bug from an earlier buggy version of this script.

Run with:  python src/time_complexity.py
(after preprocessing.py, giwrf.py, feature_reduction_tradeoff.py,
shap_pruned_dt.py, and shap_prune_from_optimal20.py have all been run,
so the required feature-list files and giwrf_importances.csv exist)
"""

import time
import os
import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def load_data():
    X_train = pd.read_csv("data/processed/X_train_scaled.csv")
    X_test = pd.read_csv("data/processed/X_test_scaled.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def load_feature_list(path):
    """Robust to missing trailing newline on the last line."""
    with open(path) as f:
        content = f.read()
    features = [line.strip() for line in content.splitlines() if line.strip()]
    return features


def load_top20():
    importances = pd.read_csv("results/tables/giwrf_importances.csv", index_col=0)
    ranked = importances.sort_values("importance", ascending=False).index.tolist()
    return ranked[:20]


def make_dt():
    return DecisionTreeClassifier(
        criterion="entropy", class_weight="balanced", random_state=10,
        max_depth=11, max_leaf_nodes=162, min_samples_leaf=20,
        min_impurity_decrease=0.00006,
    )


def time_it(fn, n_reps=1, *args, **kwargs):
    times = []
    result = None
    for _ in range(n_reps):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - start)
    return result, float(np.mean(times))


def measure_giwrf_time(X_train, y_train, n_reps=3):
    n_p, n_n, N = (y_train == 1).sum(), (y_train == 0).sum(), len(y_train)
    class_weights = {1: n_n / N, 0: n_p / N}

    def fit():
        rf = RandomForestClassifier(
            criterion="gini", n_estimators=500, class_weight=class_weights,
            random_state=42, n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        return rf

    _, mean_sec = time_it(fit, n_reps=n_reps)
    return mean_sec


def measure_dt_train_time(X_train, y_train, features, n_reps=5):
    def fit():
        dt = make_dt()
        dt.fit(X_train[features], y_train)
        return dt

    dt, mean_sec = time_it(fit, n_reps=n_reps)
    return dt, mean_sec


def measure_dt_inference(dt, X_test, features, n_single_reps=1000, batch_size=1000):
    X_sub = X_test[features]

    sample = X_sub.iloc[[0]]
    for _ in range(10):
        dt.predict(sample)
    start = time.perf_counter()
    for _ in range(n_single_reps):
        dt.predict(sample)
    per_sample_ms = (time.perf_counter() - start) / n_single_reps * 1000

    bs = min(batch_size, len(X_sub))
    batch = X_sub.iloc[:bs]
    for _ in range(3):
        dt.predict(batch)
    n_reps = 20
    start = time.perf_counter()
    for _ in range(n_reps):
        dt.predict(batch)
    batch_per_sample_ms = (time.perf_counter() - start) / n_reps / bs * 1000

    return per_sample_ms, batch_per_sample_ms


def measure_shap_time(dt, X_test, features, n_samples=2000, seed=42):
    X_sample = X_test[features].sample(n=min(n_samples, len(X_test)), random_state=seed)

    def compute():
        explainer = shap.TreeExplainer(dt)
        return explainer.shap_values(X_sample)

    _, mean_sec = time_it(compute, n_reps=1)
    return mean_sec


def main():
    X_train, X_test, y_train, y_test = load_data()
    all_features = list(X_train.columns)

    # Load REAL feature lists from disk, robust to trailing-newline issues
    papermethod_26 = load_feature_list("results/tables/selected_features_unsw_papermethod.txt")
    topN_20 = load_top20()
    shap_17 = load_feature_list("results/tables/selected_features_shap_pruned17.txt")

    FEATURE_SETS = {
        "42_full": all_features,
        "26_papermethod": papermethod_26,
        "20_topN_optimum": topN_20,
        "17_shap_refined": shap_17,
    }

    # Sanity-check feature counts before running anything expensive
    expected_counts = {"42_full": 42, "26_papermethod": 26, "20_topN_optimum": 20, "17_shap_refined": 17}
    print("Feature count sanity check:")
    for label, feats in FEATURE_SETS.items():
        status = "OK" if len(feats) == expected_counts[label] else "MISMATCH"
        print(f"  {label}: {len(feats)} features (expected {expected_counts[label]}) -> {status}")
        if status == "MISMATCH":
            raise ValueError(f"{label} has {len(feats)} features, expected {expected_counts[label]}. "
                              f"Check the source file before proceeding.")

    print("\n" + "=" * 70)
    print("STAGE: GIWRF Random Forest importance computation")
    print("=" * 70)
    giwrf_sec = measure_giwrf_time(X_train, y_train)
    print(f"GIWRF (500-tree RF, all 42 features): {giwrf_sec:.4f} s  "
          f"(one-time cost, independent of downstream feature count)")

    results = []
    for label, feats in FEATURE_SETS.items():
        print(f"\n{'='*70}\nCONFIGURATION: {label} ({len(feats)} features)\n{'='*70}")

        dt, train_sec = measure_dt_train_time(X_train, y_train, feats)
        print(f"DT training time:        {train_sec*1000:.3f} ms")

        per_sample_ms, batch_ms = measure_dt_inference(dt, X_test, feats)
        print(f"DT inference (1 sample): {per_sample_ms:.5f} ms")
        print(f"DT inference (batch amortized): {batch_ms:.5f} ms/sample")

        shap_sec = measure_shap_time(dt, X_test, feats)
        print(f"SHAP TreeExplainer (n=2000 sample): {shap_sec:.4f} s")

        results.append({
            "configuration": label,
            "n_features": len(feats),
            "giwrf_time_s": giwrf_sec,
            "dt_train_time_ms": train_sec * 1000,
            "dt_inference_1sample_ms": per_sample_ms,
            "dt_inference_batch_ms_per_sample": batch_ms,
            "shap_time_s": shap_sec,
        })

    df = pd.DataFrame(results)
    os.makedirs("results/tables", exist_ok=True)
    df.to_csv("results/tables/time_complexity.csv", index=False)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(df.to_string(index=False))
    print("\nSaved to results/tables/time_complexity.csv")


if __name__ == "__main__":
    main()