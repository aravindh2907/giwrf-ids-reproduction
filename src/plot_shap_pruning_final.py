import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_data():
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "tables")
    a_path = os.path.join(base, "shap_pruned_comparison.csv")
    b_path = os.path.join(base, "shap_prune_from_optimal20.csv")

    df_a = pd.read_csv(a_path)
    df_b = pd.read_csv(b_path)

    # Select rows in the exact requested order
    rows = []
    rows.append(df_a[df_a['n_features'] == 26].iloc[0])  # Branch A unpruned (26 features)
    rows.append(df_a[df_a['n_features'] == 21].iloc[0])  # Branch A pruned (21 features)
    rows.append(df_b[df_b['n_features'] == 20].iloc[0])  # Branch B unpruned (20 features)
    rows.append(df_b[df_b['n_features'] == 17].iloc[0])  # Branch B pruned (17 features)

    # Build a DataFrame in that order
    out = pd.DataFrame(rows).reset_index(drop=True)
    return out


def plot(df):
    # Metrics to plot (as percentages)
    metrics = ['accuracy', 'f1', 'fpr']
    metric_names = ['Accuracy', 'F1', 'FPR']
    colors = ['#2b83ba', '#7fbf7b', '#fdae61']  # blue, green, orange

    data = (df[metrics] * 100).values.astype(float)

    n_groups = data.shape[0]
    n_metrics = data.shape[1]

    ind = np.arange(n_groups)
    width = 0.22

    fig, ax = plt.subplots(figsize=(8, 5))

    # Publication style
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'axes.facecolor': 'white'
    })
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='lightgray', linewidth=0.8)

    # Plot bars for each metric
    bars = []
    offsets = np.linspace(-width, width, n_metrics)
    for i, (m, off, c) in enumerate(zip(metrics, offsets, colors)):
        b = ax.bar(ind + off, data[:, i], width=width, label=metric_names[i], color=c, edgecolor='none')
        bars.append(b)

        # Add data labels
        for rect in b:
            h = rect.get_height()
            ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=9)

    # X-axis labels with requested line breaks
    xticks_labels = ["26-feat\n(unpruned)", "21-feat\n(pruned)", "20-feat\n(unpruned)", "17-feat\n(pruned, best)"]
    ax.set_xticks(ind)
    ax.set_xticklabels(xticks_labels, fontsize=10)

    # Separator between Branch A (first two) and Branch B (last two)
    sep_x = (ind[1] + ind[2]) / 2.0
    ax.axvline(x=sep_x, color='gray', linestyle='--', linewidth=1)

    # Highlight the 4th group (index 3)
    ax.axvspan(ind[3] - 0.5, ind[3] + 0.5, color='#fff3b0', alpha=0.35)

    # Star marker above the 4th group
    group4_max = data[3].max()
    ax.text(ind[3], group4_max + 4, '★', ha='center', va='bottom', fontsize=18, color='black')

    # Bold the 4th x-label
    labels = ax.get_xticklabels()
    labels[3].set_fontweight('bold')

    ax.set_ylim(0, 100)
    ax.set_ylabel('Percentage (%)', fontsize=10)
    ax.set_title('SHAP-Informed Pruning: Before vs. After Comparison', fontsize=12)

    # Legend
    ax.legend(title='Metric')

    plt.tight_layout()
    return fig


def main():
    df = load_data()
    fig = plot(df)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results', 'figures')
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, 'shap_pruning_final.png')
    pdf_path = os.path.join(out_dir, 'shap_pruning_final.pdf')

    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    print(f'Saved: {png_path}\nSaved: {pdf_path}')


if __name__ == '__main__':
    main()
