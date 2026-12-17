"""Run on the edge device (e.g. Raspberry Pi) to time a saved Decision Tree.

    python edge_benchmark.py --model results/unsw_nb15/models/giwrf_A_B.joblib \
                             --sample results/unsw_nb15/test_sample_preprocessed.csv

Reports model size, single-row latency (median / p95), batch throughput and peak RSS. Rows come from the preprocessed
test sample saved by the final phase, so tree paths are realistic.
"""
import argparse, os, pickle, resource, time
import joblib
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    obj = joblib.load(a.model); model, cols = obj["model"], obj["features"]
    X = pd.read_csv(a.sample)[cols].to_numpy()[: a.n]
    size_kb = len(pickle.dumps(model)) / 1024
    lat = []
    for row in X:
        t0 = time.perf_counter(); model.predict(row.reshape(1, -1)); lat.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); model.predict(X); batch = (time.perf_counter() - t0)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"features={len(cols)} model_kb={size_kb:.1f} single_ms_median={np.median(lat):.4f} p95={np.percentile(lat, 95):.4f} "
          f"batch_rows_per_s={len(X) / batch:.0f} peak_rss_mb={rss:.1f}")


if __name__ == "__main__":
    main()
