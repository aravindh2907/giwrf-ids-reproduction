"""Summary tables: mean +/- std over CV folds, Wilcoxon signed-rank vs a reference method, stability, test results."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def summarise(outdir: str, reference: str) -> str:
    m = pd.read_csv(os.path.join(outdir, "metrics.csv"))
    rows = []
    ref = m[m.method == reference].sort_values(["repeat", "fold"])
    for meth, g in m.groupby("method", sort=False):
        g = g.sort_values(["repeat", "fold"])
        p = np.nan
        if meth != reference and len(g) == len(ref) and len(g) >= 5:
            d = g.val_f1.to_numpy() - ref.val_f1.to_numpy()
            if np.any(d != 0):
                try:
                    p = float(wilcoxon(g.val_f1.to_numpy(), ref.val_f1.to_numpy()).pvalue)
                except ValueError:
                    p = np.nan
        rows.append(dict(method=meth, n_features=f"{g.n_features.mean():.1f} ± {g.n_features.std():.1f}",
                         val_f1=f"{100 * g.val_f1.mean():.2f} ± {100 * g.val_f1.std():.2f}",
                         val_fpr=f"{100 * g.val_fpr.mean():.2f} ± {100 * g.val_fpr.std():.2f}",
                         select_s=f"{g.select_s.mean():.1f}", train_ms=f"{g.train_ms.mean():.1f}",
                         infer_ms=f"{g.infer_ms.mean():.5f}", p_vs_ref=("-" if np.isnan(p) else f"{p:.4f}")))
    t = pd.DataFrame(rows)
    parts = [f"## Validation results over CV folds (reference: {reference})\n", t.to_markdown(index=False)]
    for fn, title in (("stability.csv", "Selection stability (Jaccard across folds)"), ("test_final.csv", "Final test results (sealed set, used once)")):
        f = os.path.join(outdir, fn)
        if os.path.exists(f):
            parts += [f"\n## {title}\n", pd.read_csv(f).round(4).to_markdown(index=False)]
    text = "\n".join(parts)
    with open(os.path.join(outdir, "summary.md"), "w") as fh:
        fh.write(text)
    return text
