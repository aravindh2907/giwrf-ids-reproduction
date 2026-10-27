"""Train the demo models and save their artifacts under demo/artifacts/."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = DEMO_DIR / "artifacts"
sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocessing, train_models  # noqa: E402


ARTIFACT_NAMES = (
    "decision_tree.joblib",
    "response_coder.joblib",
    "min_max_scaler.joblib",
    "feature_names.joblib",
    "feature_columns.joblib",
    "sample_test.csv",
    "results_table.csv",
    "giwrf_importances.csv",
    "global_shap_importances.csv",
)


def load_feature_list(path: Path) -> list[str]:
    """Read a newline-separated feature list and reject empty files."""
    features = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    features = [feature for feature in features if feature]
    if not features:
        raise ValueError(f"No features were found in {path}.")
    return features


def attack_shap_values(
    shap_values: Any,
    sample_count: int,
    feature_count: int,
    attack_class_index: int,
    class_count: int,
) -> np.ndarray:
    """Normalize supported TreeExplainer output shapes to (samples, features)."""
    if isinstance(shap_values, list):
        if attack_class_index >= len(shap_values):
            raise ValueError("SHAP returned no explanation for the Attack class.")
        values = np.asarray(shap_values[attack_class_index])
    else:
        values = np.asarray(shap_values)

    if values.ndim == 1 and sample_count == 1 and values.size == feature_count:
        values = values.reshape(1, feature_count)
    elif values.ndim == 2 and values.shape == (feature_count, sample_count):
        values = values.T
    elif values.ndim == 3:
        if values.shape == (sample_count, feature_count, class_count):
            values = values[:, :, attack_class_index]
        elif values.shape == (class_count, sample_count, feature_count):
            values = values[attack_class_index, :, :]
        elif values.shape == (sample_count, class_count, feature_count):
            values = values[:, attack_class_index, :]
        else:
            raise ValueError(
                "Unsupported 3D SHAP output shape "
                f"{values.shape}; expected sample/feature/class dimensions."
            )

    if values.ndim != 2 or values.shape != (sample_count, feature_count):
        raise ValueError(
            f"Unexpected Attack-class SHAP shape {values.shape}; expected "
            f"({sample_count}, {feature_count})."
        )
    return values


def train(force: bool) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_paths = [ARTIFACTS_DIR / name for name in ARTIFACT_NAMES]
    if not force and all(path.is_file() for path in artifact_paths):
        print("Demo artifacts already exist; skipping training.")
        for path in artifact_paths:
            print(path)
        return

    preprocessing.TRAIN_PATH = str(PROJECT_ROOT / preprocessing.TRAIN_PATH)
    preprocessing.TEST_PATH = str(PROJECT_ROOT / preprocessing.TEST_PATH)
    train_df, test_df = preprocessing.load_data()
    X_train, y_train = preprocessing.split_X_y(train_df)
    X_test, y_test = preprocessing.split_X_y(test_df)

    X_train_encoded, X_test_encoded, response_coder = preprocessing.encode_categoricals(
        X_train, y_train, X_test
    )
    X_train_scaled, X_test_scaled, scaler = preprocessing.scale_features(
        X_train_encoded, X_test_encoded
    )

    if list(X_train_scaled.columns) != list(X_test_scaled.columns):
        raise AssertionError("Train and test feature columns differ after preprocessing.")
    stored_columns = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "X_train_scaled.csv", nrows=0
    ).columns.tolist()
    if list(X_train_scaled.columns) != stored_columns:
        raise AssertionError(
            "The feature order from preprocessing.py differs from "
            "data/processed/X_train_scaled.csv."
        )

    giwrf = pd.read_csv(
        PROJECT_ROOT / "results" / "tables" / "giwrf_importances.csv",
        index_col=0,
    )
    ranked_features = giwrf.sort_values("importance", ascending=False).index.tolist()
    if set(ranked_features) != set(X_train_scaled.columns):
        raise AssertionError(
            "GIWRF importance features do not match the preprocessed feature columns."
        )

    features_26 = load_feature_list(
        PROJECT_ROOT / "results" / "tables" / "selected_features_unsw_papermethod.txt"
    )
    features_17 = load_feature_list(
        PROJECT_ROOT / "results" / "tables" / "selected_features_shap_pruned17.txt"
    )
    shap_ranking = pd.read_csv(
        PROJECT_ROOT / "results" / "tables" / "shap_vs_giwrf_ranking.csv",
        index_col=0,
    )
    features_21_base = shap_ranking.index.tolist()
    lowest_shap_features = (
        shap_ranking.sort_values("shap_rank", ascending=False).head(5).index.tolist()
    )
    features_21 = [
        feature for feature in features_21_base if feature not in lowest_shap_features
    ]
    expected_17_order = [
        feature for feature in ranked_features[:20] if feature in set(features_17)
    ]
    if features_17 != expected_17_order:
        raise AssertionError(
            "The saved final 17-feature order differs from the GIWRF top-20 "
            "ranking order. Check selected_features_shap_pruned17.txt."
        )

    feature_sets = [
        ("Baseline (42)", list(X_train_scaled.columns)),
        ("GIWRF (26)", features_26),
        ("SHAP-pruned (21)", features_21),
        ("GIWRF top 20", ranked_features[:20]),
        ("Final SHAP-pruned (17)", features_17),
    ]
    expected_counts = [42, 26, 21, 20, 17]
    for (name, features), expected_count in zip(feature_sets, expected_counts):
        if len(features) != expected_count:
            raise AssertionError(
                f"{name} has {len(features)} features; expected {expected_count}."
            )
        unknown = set(features) - set(X_train_scaled.columns)
        if unknown:
            raise AssertionError(f"{name} contains unknown features: {sorted(unknown)}.")

    X_test_sample = X_test_scaled[features_17].sample(n=200, random_state=42)
    sample = X_test_sample.copy()
    sample.insert(0, "test_row", X_test_sample.index)
    sample["label"] = y_test.loc[X_test_sample.index].astype(int)
    sample.to_csv(ARTIFACTS_DIR / "sample_test.csv", index=False)

    records: list[dict[str, float | int | str]] = []
    baseline_model = None
    final_model = None
    for name, features in feature_sets:
        model = train_models.make_decision_tree()
        started_at = time.perf_counter()
        model.fit(X_train_scaled[features], y_train)
        training_time = time.perf_counter() - started_at
        predictions = model.predict(X_test_scaled[features])
        metrics = train_models.evaluate(y_test, predictions)
        records.append(
            {
                "feature_set": name,
                "n_features": len(features),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "fpr": metrics["fpr_standard"],
                "training_time_seconds": training_time,
            }
        )
        if len(features) == 42:
            baseline_model = model
        if features == features_17:
            final_model = model

    if baseline_model is None or final_model is None:
        raise RuntimeError("Could not identify the baseline and final trained models.")

    pd.DataFrame(records).to_csv(ARTIFACTS_DIR / "results_table.csv", index=False)
    joblib.dump(final_model, ARTIFACTS_DIR / "decision_tree.joblib")
    joblib.dump(response_coder, ARTIFACTS_DIR / "response_coder.joblib")
    joblib.dump(scaler, ARTIFACTS_DIR / "min_max_scaler.joblib")
    joblib.dump(features_17, ARTIFACTS_DIR / "feature_names.joblib")
    joblib.dump(list(X_train_scaled.columns), ARTIFACTS_DIR / "feature_columns.joblib")
    giwrf.to_csv(ARTIFACTS_DIR / "giwrf_importances.csv")

    import shap

    baseline_sample = X_test_scaled.loc[X_test_sample.index, list(X_train_scaled.columns)]
    baseline_explainer = shap.TreeExplainer(baseline_model)
    baseline_values = attack_shap_values(
        baseline_explainer.shap_values(baseline_sample),
        len(baseline_sample),
        baseline_sample.shape[1],
        list(baseline_model.classes_).index(1),
        len(baseline_model.classes_),
    )
    global_shap = pd.DataFrame(
        {
            "feature": baseline_sample.columns,
            "mean_abs_shap": np.abs(baseline_values).mean(axis=0),
        }
    )
    global_shap["pruned_from_final_17"] = ~global_shap["feature"].isin(features_17)
    global_shap.sort_values("mean_abs_shap", ascending=False).to_csv(
        ARTIFACTS_DIR / "global_shap_importances.csv", index=False
    )

    print("Saved demo artifacts:")
    for path in artifact_paths:
        print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain and overwrite the existing demo artifacts.",
    )
    args = parser.parse_args()
    train(force=args.force)


if __name__ == "__main__":
    main()
