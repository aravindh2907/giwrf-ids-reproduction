import os
import pandas as pd
import matplotlib.pyplot as plt
import plot_style


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(repo_root, "results", "tables", "time_complexity.csv")
    out_dir = os.path.join(repo_root, "results", "figures")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Desired configurations in order
    configs = [
        "42_full",
        "26_papermethod",
        "20_topN_optimum",
        "17_shap_refined",
    ]

    label_map = {
        "42_full": "42 (full)",
        "26_papermethod": "26",
        "20_topN_optimum": "20",
        "17_shap_refined": "17 (best)",
    }

    # Select rows and keep order
    df_sel = df.set_index("configuration").loc[configs].reset_index()

    train_times = df_sel["dt_train_time_ms"].astype(float).values
    infer_times = df_sel["dt_inference_1sample_ms"].astype(float).values
    labels = [label_map[c] for c in df_sel["configuration"].values]

    plot_style.apply_style()

    x = range(len(labels))
    highlight_idx = labels.index("17 (best)")

    neutral_color = plot_style.neutral_bar_color()
    highlight_color = plot_style.highlight_color()
    colors_train = [highlight_color if i == highlight_idx else neutral_color for i in x]
    colors_infer = [highlight_color if i == highlight_idx else neutral_color for i in x]

    # --- Training time figure ---
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, train_times, color=colors_train, edgecolor="black", linewidth=1.2)
    plot_style.emphasize_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Number of Features", fontsize=12, fontweight="bold")
    ax.set_ylabel("Training Time (ms)", fontsize=12, fontweight="bold")
    ax.yaxis.grid(True, color="#f0f0f0")
    ax.set_axisbelow(True)

    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + max(train_times) * 0.02,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    # Add a bit of headroom so labels are not clipped
    y_max_train = max(train_times) * 1.12
    ax.set_ylim(0, y_max_train)
    plt.tight_layout()
    png_train = os.path.join(out_dir, "time_complexity_training_final.png")
    pdf_train = os.path.join(out_dir, "time_complexity_training_final.pdf")
    fig.savefig(png_train, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_train, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_train}")
    print(f"Saved: {pdf_train}")

    # --- Inference time figure ---
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, infer_times, color=colors_infer, edgecolor="black", linewidth=1.2)
    plot_style.emphasize_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Number of Features", fontsize=12, fontweight="bold")
    ax.set_ylabel("Inference Time (ms/sample)", fontsize=12, fontweight="bold")
    ax.yaxis.grid(True, color="#f0f0f0")
    ax.set_axisbelow(True)

    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + max(infer_times) * 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=12,
        )

    # Add a bit of headroom so labels are not clipped
    y_max_inf = max(infer_times) * 1.12
    ax.set_ylim(0, y_max_inf)
    plt.tight_layout()
    png_inf = os.path.join(out_dir, "time_complexity_inference_final.png")
    pdf_inf = os.path.join(out_dir, "time_complexity_inference_final.pdf")
    fig.savefig(png_inf, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_inf, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_inf}")
    print(f"Saved: {pdf_inf}")


if __name__ == "__main__":
    main()
