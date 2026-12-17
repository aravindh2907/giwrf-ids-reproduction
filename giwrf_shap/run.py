"""CLI:  python -m giwrf_shap.run --config configs/default.yaml --dataset unsw_nb15 [--methods a,b] [--out results]"""
from __future__ import annotations
import argparse, json, os, platform, sys
import yaml
from .data import load_dataset
from .experiment import run_dataset
from .report import summarise


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset", required=True, help="unsw_nb15 | cicids2017 | ton_iot | synthetic")
    ap.add_argument("--methods", default=None, help="comma-separated subset of methods")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    methods = a.methods.split(",") if a.methods else cfg["methods"]
    ds = load_dataset(a.dataset, cfg)
    print(f"dataset={ds.name} train={len(ds.X_train)} features={ds.X_train.shape[1]} "
          f"(cat={len(ds.cat_cols)}, num={len(ds.num_cols)}) methods={methods}")
    res = run_dataset(ds, cfg, methods, a.out)
    out = os.path.join(a.out, ds.name)
    import sklearn, shap, numpy, pandas
    with open(os.path.join(out, "environment.json"), "w") as f:
        json.dump(dict(python=sys.version, platform=platform.platform(), sklearn=sklearn.__version__,
                       shap=shap.__version__, numpy=numpy.__version__, pandas=pandas.__version__, config=cfg), f, indent=2, default=str)
    print(summarise(out, cfg.get("reference_method", "giwrf_shap")))


if __name__ == "__main__":
    main()
