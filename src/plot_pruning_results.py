import argparse
import os
from typing import Iterable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

import plot_style


DATA = [
    {
        "label": "26-feature",
        "config": "26-feature (unpruned)",
        "features": 26,
        "accuracy": 92.09,
        "precision": 90.79,
        "recall": 95.30,
        "f1": 92.99,
        "fpr": 11.85,
    },
    {
        "label": "Pruned A\n21",
        "config": "Pruned (Branch A)",
        "features": 21,
        "accuracy": 92.25,
        "precision": 91.01,
        "recall": 95.35,
        "f1": 93.13,
        "fpr": 11.54,
    },
    {
        "label": "20-feature",
        "config": "20-feature (unpruned)",
        "features": 20,
        "accuracy": 92.48,
        "precision": 91.96,
        "recall": 94.62,
        "f1": 93.27,
        "fpr": 10.14,
    },
    {
        "label": "Pruned B\n17",
        "config": "Pruned (Branch B)",
        "features": 17,
        "accuracy": 92.57,
        "precision": 91.84,
        "recall": 94.94,
        "f1": 93.36,
        "fpr": 10.34,
    },
]

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score"]
METRIC_KEYS = ["accuracy", "precision", "recall", "f1"]

UNPRUNED_COLORS = ["#4C72B0", "#5C8CC4", "#7BA6D9", "#A9C7E7"]
PRUNED_COLORS = ["#4F8F6D", "#6CA77C", "#8DBA8F", "#B7D2A6"]


def compute_branch_deltas() -> dict:
    branch_a = {
        "baseline": DATA[0],
        "pruned": DATA[1],
    }
    branch_b = {
        "baseline": DATA[2],
        "pruned": DATA[3],
    }

    summary = {}
    for branch_name, pairs in {"Branch A": branch_a, "Branch B": branch_b}.items():
        deltas = {}
        for key in ["accuracy", "precision", "recall", "f1", "fpr"]:
            deltas[key] = pairs["pruned"][key] - pairs["baseline"][key]
        summary[branch_name] = deltas
    return summary


def configure_axes(ax, single_column: bool = False):
    plot_style.apply_style()
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="y", color="#d9d9d9", linewidth=1.0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.8)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", labelsize=12)
    if single_column:
        ax.margins(x=0.04)


def build_figure(single_column: bool = False):
    categories = [entry["label"] for entry in DATA]
    x = np.arange(len(categories))
    width = 0.18

    fig, ax1 = plt.subplots(figsize=(7.0, 4.8), dpi=300)
    configure_axes(ax1, single_column=single_column)
    ax1.set_ylim(88, 97)
    ax1.set_xlabel("Feature configuration", fontsize=12, fontweight="bold", fontfamily="Times New Roman")
    ax1.set_ylabel("Performance (%)", fontsize=12, fontweight="bold", fontfamily="Times New Roman")
    ax1.set_title("", fontsize=12, pad=12, fontfamily="Times New Roman")

    bar_offsets = np.linspace(-1.5 * width, 1.5 * width, 4)
    for idx, (name, key) in enumerate(zip(METRIC_NAMES, METRIC_KEYS)):
        values = [entry[key] for entry in DATA]
        colors = [
            UNPRUNED_COLORS[idx] if i in (0, 2) else PRUNED_COLORS[idx]
            for i in range(len(values))
        ]
        ax1.bar(
            x + bar_offsets[idx],
            values,
            width=width,
            label=name,
            color=colors,
            edgecolor="black",
            linewidth=1.2,
            zorder=3,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=12, fontfamily="Times New Roman")
    ax1.set_xlim(-0.6, len(categories) - 0.4)

    legend = ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        fontsize=12,
        handlelength=1.6,
        borderpad=0.4,
        columnspacing=1.2,
        handletextpad=0.5,
        prop={"family": "Times New Roman", "size": 12},
    )
    legend.get_frame().set_linewidth(1.0)
    legend.get_frame().set_edgecolor("black")

    fig.tight_layout()
    return fig


def build_fpr_figure(single_column: bool = False):
    categories = [entry["label"] for entry in DATA]
    x = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=300)
    configure_axes(ax, single_column=single_column)
    ax.set_ylim(0, 14)
    ax.set_xlabel("Feature configuration", fontsize=12, fontweight="bold", fontfamily="Times New Roman")
    ax.set_ylabel("FPR (%)", fontsize=12, fontweight="bold", fontfamily="Times New Roman")
    ax.set_title("", fontsize=12, pad=12, fontfamily="Times New Roman")

    fpr_values = [entry["fpr"] for entry in DATA]
    colors = ["#4C72B0", "#4F8F6D", "#5C8CC4", "#6CA77C"]
    fpr_bars = ax.bar(x, fpr_values, width=0.52, color=colors, edgecolor="black", linewidth=1.2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12, fontfamily="Times New Roman")
    ax.set_xlim(-0.6, len(categories) - 0.4)

    for patch in fpr_bars:
        patch.set_linewidth(1.0)

    fig.tight_layout()
    return fig


def save_figure(fig, filename_prefix: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{filename_prefix}.png")
    pdf_path = os.path.join(output_dir, f"{filename_prefix}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def print_summary():
    deltas = compute_branch_deltas()
    print("\nPruning delta summary (pruned minus unpruned):")
    for branch_name, values in deltas.items():
        print(f"{branch_name}:")
        for metric in ["accuracy", "precision", "recall", "f1", "fpr"]:
            value = values[metric]
            if metric in {"accuracy", "precision", "recall", "f1"}:
                print(f"  {metric.title():>9}: {value:+.2f} percentage points")
            else:
                print(f"  {'FPR':>9}: {value:+.2f} percentage points")


def main():
    parser = argparse.ArgumentParser(description="Create the pruning results figure.")
    parser.add_argument(
        "--single-column",
        action="store_true",
        help="Render a vertically stacked version sized for a single-column IEEE figure.",
    )
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    output_dir = os.path.join(repo_root, "results", "figures")

    fig_a = build_figure(single_column=args.single_column)
    save_figure(fig_a, "fig_pruning_results_accuracy", output_dir)
    plt.close(fig_a)

    fig_b = build_fpr_figure(single_column=args.single_column)
    save_figure(fig_b, "fig_pruning_results_fpr", output_dir)
    plt.close(fig_b)

    print_summary()


if __name__ == "__main__":
    main()
