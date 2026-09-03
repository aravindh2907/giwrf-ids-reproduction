from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")

SEEDS = [10, 1, 7, 42, 123]
RAW_PATH = Path("results/tables/multiseed_robustness_raw.csv")
SUMMARY_PATH = Path("results/tables/multiseed_robustness_summary.csv")
OUT_DIR = Path("results/figures")
OUT_PNG = OUT_DIR / "robustness_final.png"
OUT_PDF = OUT_DIR / "robustness_final.pdf"


FEATURE_LABELS = {
    "full_42feat": "42-feature baseline",
    "best_17feat_shap_pruned": "17-feature (best)",
}
FEATURE_COLORS = {
    "42-feature baseline": "#4C72B0",
    "17-feature (best)": "#55A868",
}


def load_data():
    if RAW_PATH.exists():
        df = pd.read_csv(RAW_PATH)
        required = {"accuracy", "feature_set", "seed"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Raw robustness CSV is missing required columns: {sorted(missing)}")
        return df

    if SUMMARY_PATH.exists():
        summary = pd.read_csv(SUMMARY_PATH)
        required = {"feature_set", "accuracy_mean", "accuracy_std"}
        missing = required - set(summary.columns)
        if missing:
            raise ValueError(f"Summary robustness CSV is missing required columns: {sorted(missing)}")

        rows = []
        for _, row in summary.iterrows():
            for seed in SEEDS:
                rows.append({
                    "feature_set": row["feature_set"],
                    "seed": seed,
                    "accuracy": row["accuracy_mean"],
                })
        return pd.DataFrame(rows)

    raise FileNotFoundError(
        "No robustness results file found at results/tables/multiseed_robustness_raw.csv or "
        "results/tables/multiseed_robustness_summary.csv"
    )


def build_series(df: pd.DataFrame, feature_name: str) -> pd.DataFrame:
    series = df[df["feature_set"] == feature_name].copy()
    series["seed"] = pd.to_numeric(series["seed"], errors="coerce")
    series["accuracy"] = pd.to_numeric(series["accuracy"], errors="coerce") * 100.0
    series = series.dropna(subset=["seed", "accuracy"]).copy()
    series = series.set_index("seed").reindex(SEEDS).reset_index().rename(columns={"index": "seed"})
    return series


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    x = np.arange(len(SEEDS))
    width = 0.34

    plt.rcParams.update({
        "font.size": 11,
        "font.family": "Times New Roman",
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })

    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.grid(True, which="major", axis="y", color="#d9d9d9", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)

    label_order = [
        ("42-feature baseline", "full_42feat"),
        ("17-feature (best)", "best_17feat_shap_pruned"),
    ]

    series_by_label = {}
    for label, feature_name in label_order:
        series = build_series(df, feature_name)
        series_by_label[label] = series

    baseline_vals = series_by_label["42-feature baseline"]["accuracy"].to_numpy(dtype=float)
    best_vals = series_by_label["17-feature (best)"]["accuracy"].to_numpy(dtype=float)

    baseline_std = np.std(baseline_vals / 100.0, ddof=0)
    best_std = np.std(best_vals / 100.0, ddof=0)

    bars1 = ax.bar(
        x - width / 2,
        baseline_vals,
        width=width,
        label="42-feature baseline",
        color=FEATURE_COLORS["42-feature baseline"],
        edgecolor="black",
        linewidth=0.8,
        alpha=0.9,
        zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2,
        best_vals,
        width=width,
        label="17-feature (best)",
        color=FEATURE_COLORS["17-feature (best)"],
        edgecolor="black",
        linewidth=0.8,
        alpha=0.9,
        zorder=3,
    )

    ax.set_xlabel("Seed", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(seed) for seed in SEEDS])

    all_vals = np.concatenate([baseline_vals, best_vals])
    lower = np.min(all_vals)
    upper = np.max(all_vals)
    pad = (upper - lower) * 0.12
    ax.set_ylim(lower - 0.25, upper + pad + 0.25)

    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.0)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")

    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")
    print(f"Baseline std: {baseline_std:.4f}")
    print(f"Best std: {best_std:.4f}")


if __name__ == "__main__":
    main()
