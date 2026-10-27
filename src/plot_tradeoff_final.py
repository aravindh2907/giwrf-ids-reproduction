import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def ensure_percent(series: pd.Series) -> pd.Series:
    # If values look like fractions (max <= 1.1), convert to percentages
    if series.max() <= 1.1:
        return series * 100.0
    return series


def main():
    csv_path = os.path.join("results", "tables", "feature_reduction_tradeoff.csv")
    out_dir = os.path.join("results", "figures")
    out_png = os.path.join(out_dir, "feature_tradeoff_final.png")
    out_pdf = os.path.join(out_dir, "feature_tradeoff_final.pdf")

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Desired ascending order for the x-axis
    desired_order = [1, 3, 5, 10, 15, 20, 25, 30, 42]

    # Ensure numeric
    df["n_features"] = pd.to_numeric(df["n_features"], errors="coerce")

    # Keep only rows in desired_order and order accordingly
    df = df[df["n_features"].isin(desired_order)].copy()
    df["n_features"] = pd.Categorical(df["n_features"], categories=desired_order, ordered=True)
    df = df.sort_values("n_features")

    x = [int(v) for v in df["n_features"].astype(int).tolist()]

    # Handle percentages vs fractions
    acc = ensure_percent(pd.to_numeric(df["accuracy"]))
    f1 = ensure_percent(pd.to_numeric(df["f1"]))
    fpr = ensure_percent(pd.to_numeric(df["fpr"]))

    # Plotting
    import plot_style
    plot_style.apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.2))

    # Apply centralized emphasis for feature-tradeoff look
    plot_style.emphasize_axes(ax)

    # White background and light gray gridlines
    ax.set_facecolor("white")
    ax.grid(color="#dcdcdc", linestyle="--", linewidth=0.6)

    # Lines: Accuracy (circle), F1 (square), FPR (triangle dashed)
    ax.plot(
        x,
        acc,
        label="Accuracy",
        marker="o",
        linestyle="-",
        color="#1f77b4",
        markersize=7,
        markeredgecolor="black",
        markeredgewidth=0.8,
        linewidth=2,
        zorder=4,
    )
    ax.plot(
        x,
        f1,
        label="F1",
        marker="s",
        linestyle="-",
        color="#2ca02c",
        markersize=7,
        markeredgecolor="black",
        markeredgewidth=0.8,
        linewidth=2,
        zorder=4,
    )
    ax.plot(
        x,
        fpr,
        label="FPR",
        marker="^",
        linestyle="--",
        color="#d62728",
        markersize=7,
        markeredgecolor="black",
        markeredgewidth=0.8,
        linewidth=2,
        zorder=4,
    )

    # Vertical dotted reference line at K*=20
    k_star = 20
    ax.axvline(k_star, color="#222222", linestyle=":", linewidth=2.0, zorder=5)
    # Annotate the vertical line with an arrow to avoid overlapping points
    if len(x) > 0 and k_star in x:
        try:
            idx = x.index(k_star)
            y_at_k = acc.iloc[idx]
        except Exception:
            y_at_k = acc.max()
    else:
        y_at_k = acc.max()
    ax.annotate(
        "K* = 20 (empirical optimum)",
        xy=(k_star, y_at_k),
        xytext=(k_star + 3, min(96, y_at_k + 6)),
        fontsize=10,
        fontweight="bold",
        color="#222222",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        zorder=6,
        clip_on=False,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9),
    )

    # Shade collapse point region between 5 and 10 (light) and place label above it
    ax.axvspan(5, 10, color="#ff7f0e", alpha=0.12, zorder=0)
    ax.text(
        7.5,
        60,
        "Collapse point",
        ha="center",
        va="center",
        color="#b22222",
        fontsize=10,
        weight="semibold",
        zorder=4,
        clip_on=False,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8),
    )

    ax.set_xlabel("Number of Features (K)", fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontweight="bold")
    # ax.set_title("Feature-Count Trade-off Curve")

    ax.set_ylim(0, 100)

    # Ensure x ticks show the feature counts in order
    ax.set_xticks(desired_order)
    ax.set_xticklabels([str(k) for k in desired_order])

    # Legend outside plot on the right to avoid overlapping markers; give room on the right
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)

    # Adjust layout to ensure nothing is clipped: leave space on right for legend and on top for annotations
    fig.subplots_adjust(right=0.76, top=0.88)

    plt.tight_layout()

    # Save high-res PNG and vector PDF
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")

    print(f"Saved: {out_png}")
    print(f"Saved: {out_pdf}")


if __name__ == "__main__":
    main()
