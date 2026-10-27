"""Interactive Streamlit demo for the GIWRF + SHAP-pruned Decision Tree."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_COLUMN = "label"
sys.path.insert(0, str(PROJECT_ROOT))

from src import preprocessing as _preprocessing  # noqa: E402,F401


@st.cache_resource
def load_artifacts() -> dict[str, Any]:
    """Load the trained model and saved demo data once per Streamlit process."""
    required_files = {
        "model": "decision_tree.joblib",
        "response_coder": "response_coder.joblib",
        "scaler": "min_max_scaler.joblib",
        "features": "feature_names.joblib",
        "feature_columns": "feature_columns.joblib",
    }
    missing = [name for name in required_files.values() if not (ARTIFACTS_DIR / name).is_file()]
    missing.extend(
        name
        for name in (
            "sample_test.csv",
            "results_table.csv",
            "giwrf_importances.csv",
            "global_shap_importances.csv",
        )
        if not (ARTIFACTS_DIR / name).is_file()
    )
    if missing:
        raise FileNotFoundError(
            "Demo artifacts are missing: "
            + ", ".join(missing)
            + ". Run `python demo/train_and_save.py` from the repository root."
        )

    artifacts: dict[str, Any] = {
        key: joblib.load(ARTIFACTS_DIR / filename)
        for key, filename in required_files.items()
    }
    artifacts.update(
        {
            "sample": pd.read_csv(ARTIFACTS_DIR / "sample_test.csv"),
            "results": pd.read_csv(ARTIFACTS_DIR / "results_table.csv"),
            "giwrf": pd.read_csv(ARTIFACTS_DIR / "giwrf_importances.csv", index_col=0),
            "global_shap": pd.read_csv(
                ARTIFACTS_DIR / "global_shap_importances.csv"
            ),
        }
    )

    features = artifacts["features"]
    columns = artifacts["feature_columns"]
    if len(features) != 17 or not set(features).issubset(columns):
        raise AssertionError(
            "Saved feature names must contain the final 17 features in the "
            "preprocessing column order."
        )
    sample_features = [column for column in artifacts["sample"].columns if column not in ("test_row", LABEL_COLUMN)]
    if sample_features != features:
        raise AssertionError(
            "Feature order in sample_test.csv differs from the saved final feature list."
        )
    model_features = list(artifacts["model"].feature_names_in_)
    if model_features != features:
        raise AssertionError(
            "Saved model feature order differs from feature_names.joblib."
        )
    return artifacts


def predict(model: Any, features: list[str], values: pd.Series | dict[str, float]) -> tuple[int, float]:
    """Return the binary prediction and class-1 probability for one record."""
    record = pd.DataFrame([[values[feature] for feature in features]], columns=features)
    probabilities = model.predict_proba(record)[0]
    attack_index = list(model.classes_).index(1)
    return int(model.predict(record)[0]), float(probabilities[attack_index])


def attack_class_shap_values(
    shap_values: Any, sample_count: int, feature_count: int, attack_index: int, class_count: int
) -> np.ndarray:
    """Normalize SHAP's list, 2D, and supported 3D classifier outputs."""
    if isinstance(shap_values, list):
        if attack_index >= len(shap_values):
            raise ValueError("SHAP returned no explanation for the Attack class.")
        values = np.asarray(shap_values[attack_index])
    else:
        values = np.asarray(shap_values)

    if values.ndim == 1 and sample_count == 1 and values.size == feature_count:
        values = values.reshape(1, feature_count)
    elif values.ndim == 2 and values.shape == (feature_count, sample_count):
        values = values.T
    elif values.ndim == 3:
        if values.shape == (sample_count, feature_count, class_count):
            values = values[:, :, attack_index]
        elif values.shape == (class_count, sample_count, feature_count):
            values = values[attack_index]
        elif values.shape == (sample_count, class_count, feature_count):
            values = values[:, attack_index]
        else:
            raise ValueError(f"Unsupported 3D SHAP output shape: {values.shape}.")

    if values.ndim != 2 or values.shape != (sample_count, feature_count):
        raise ValueError(
            f"Unexpected Attack-class SHAP shape {values.shape}; expected "
            f"({sample_count}, {feature_count})."
        )
    return values


def get_explanation_values(
    model: Any, record: pd.DataFrame, features: list[str]
) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(record)
    attack_index = list(model.classes_).index(1)
    return attack_class_shap_values(
        raw_values, len(record), len(features), attack_index, len(model.classes_)
    )[0]


def set_random_sample() -> None:
    st.session_state["sample_index"] = random.randrange(st.session_state["sample_count"])


def show_prediction(
    model: Any, features: list[str], values: pd.Series | dict[str, float], true_label: int | None
) -> tuple[int, float]:
    prediction, attack_probability = predict(model, features, values)
    if prediction == 0:
        st.success(f"NORMAL — predicted probability of ATTACK: {attack_probability:.1%}")
    else:
        st.error(f"ATTACK — predicted probability of ATTACK: {attack_probability:.1%}")

    if true_label is not None:
        actual = "NORMAL" if true_label == 0 else "ATTACK"
        st.write(f"True label: **{actual}** — {'correct' if prediction == true_label else 'incorrect'}")
    return prediction, attack_probability


def plot_record_shap(
    values: np.ndarray, features: list[str], predicted_class: int
) -> None:
    order = np.argsort(np.abs(values))
    colors = ["#c0392b" if values[index] >= 0 else "#218c55" for index in order]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [features[index] for index in order],
        [values[index] for index in order],
        color=colors,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to Attack-class output")
    ax.set_title("This record: red pushes toward ATTACK; green toward NORMAL")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    direction = values if predicted_class == 1 else -values
    ranked_indices = np.argsort(direction)[::-1]
    top_indices = ranked_indices[:3]
    names = ", ".join(features[index] for index in top_indices)
    target = "ATTACK" if predicted_class == 1 else "NORMAL"
    if np.count_nonzero(direction > 0) >= 3:
        st.write(
            f"For this record, the top 3 features pushing toward {target} are: "
            f"**{names}**."
        )
    else:
        st.write(
            f"The three strongest feature contributions for this {target} prediction "
            f"are **{names}**; positive SHAP values push toward ATTACK and negative "
            "values push toward NORMAL."
        )


def scale_edited_values(
    raw_values: dict[str, float],
    features: list[str],
    columns: list[str],
    scaler: Any,
) -> dict[str, float]:
    """Scale edited pre-scaler values with the saved full-column MinMaxScaler."""
    indices = [columns.index(feature) for feature in features]
    transformed = np.asarray(
        [
            raw_values[feature] * scaler.scale_[index] + scaler.min_[index]
            for feature, index in zip(features, indices)
        ],
        dtype=float,
    )
    return dict(zip(features, transformed))


def main() -> None:
    st.set_page_config(page_title="GIWRF + SHAP Intrusion Demo", layout="wide")
    st.title("GIWRF + SHAP Intrusion Detection")
    st.caption("Binary UNSW-NB15 prediction: 0 = Normal, 1 = Attack.")
    artifacts = load_artifacts()
    model = artifacts["model"]
    features = artifacts["features"]
    sample = artifacts["sample"]

    st.sidebar.header("Sample record")
    st.session_state["sample_count"] = len(sample)
    st.session_state.setdefault("sample_index", 0)
    st.sidebar.button("Random record", on_click=set_random_sample)
    row_index = st.sidebar.selectbox(
        "Pick a sample record",
        options=list(range(len(sample))),
        format_func=lambda index: (
            f"Sample {index} (test row {int(sample.iloc[index]['test_row'])}, "
            f"true {'ATTACK' if int(sample.iloc[index][LABEL_COLUMN]) else 'NORMAL'})"
        ),
        key="sample_index",
    )
    selected = sample.iloc[row_index]
    record = selected[features]
    true_label = int(selected[LABEL_COLUMN])

    prediction_tab, shap_tab, results_tab = st.tabs(
        ["Live prediction", "Why? (SHAP)", "Pipeline results"]
    )
    with prediction_tab:
        st.subheader("Selected record's 17 model-ready feature values")
        st.dataframe(record.rename("Scaled value").to_frame(), use_container_width=True)
        show_prediction(model, features, record, true_label)

        with st.expander("Edit feature values"):
            st.caption(
                "Values are pre-scaler numeric values (categoricals are response-coded). "
                "The saved Min-Max scaler is applied before prediction."
            )
            scaler = artifacts["scaler"]
            indices = [artifacts["feature_columns"].index(feature) for feature in features]
            raw_defaults = {
                feature: float(
                    (record[feature] - scaler.min_[index]) / scaler.scale_[index]
                )
                for feature, index in zip(features, indices)
            }
            with st.form("edit_record"):
                columns = st.columns(2)
                edited: dict[str, float] = {}
                for index, feature in enumerate(features):
                    with columns[index % 2]:
                        edited[feature] = st.number_input(
                            feature,
                            value=raw_defaults[feature],
                            format="%.6f",
                            key=f"edited_{feature}",
                        )
                submitted = st.form_submit_button("Predict edited record")
            if submitted:
                st.session_state["edited_record_scaled"] = scale_edited_values(
                    edited, features, artifacts["feature_columns"], scaler
                )
        if "edited_record_scaled" in st.session_state:
            st.markdown("**Edited record prediction**")
            show_prediction(
                model, features, st.session_state["edited_record_scaled"], None
            )

    with shap_tab:
        st.subheader("Why this record received its prediction")
        contributions = get_explanation_values(
            model,
            pd.DataFrame([record.to_dict()], columns=features),
            features,
        )
        shap_prediction, _ = predict(model, features, record)
        plot_record_shap(contributions, features, shap_prediction)

    with results_tab:
        st.subheader("Measured test-set results")
        st.dataframe(
            artifacts["results"].style.format(
                {
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1": "{:.4f}",
                    "fpr": "{:.4f}",
                    "training_time_seconds": "{:.4f}",
                }
            ),
            use_container_width=True,
        )

        st.subheader("GIWRF feature importance")
        giwrf = artifacts["giwrf"].sort_values("importance", ascending=True)
        giwrf_fig, giwrf_ax = plt.subplots(figsize=(9, 11))
        giwrf_colors = [
            "#218c55" if feature in features else "#aab2bd"
            for feature in giwrf.index
        ]
        giwrf_ax.barh(giwrf.index, giwrf["importance"], color=giwrf_colors)
        giwrf_ax.set_xlabel("GIWRF importance")
        giwrf_ax.set_title("Green: retained in the final 17; gray: pruned")
        giwrf_fig.tight_layout()
        st.pyplot(giwrf_fig)
        plt.close(giwrf_fig)

        st.subheader("Global mean |SHAP| (42-feature baseline)")
        global_shap = artifacts["global_shap"].sort_values(
            "mean_abs_shap", ascending=True
        )
        shap_fig, shap_ax = plt.subplots(figsize=(9, 11))
        shap_colors = [
            "#aab2bd" if pruned else "#218c55"
            for pruned in global_shap["pruned_from_final_17"]
        ]
        shap_ax.barh(
            global_shap["feature"],
            global_shap["mean_abs_shap"],
            color=shap_colors,
        )
        shap_ax.set_xlabel("Mean absolute SHAP value (Attack class)")
        shap_ax.set_title("Gray: pruned from final 17; green: retained")
        shap_fig.tight_layout()
        st.pyplot(shap_fig)
        plt.close(shap_fig)


if __name__ == "__main__":
    main()
