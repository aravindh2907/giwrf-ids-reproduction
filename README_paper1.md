# giwrf_shap_p1: corrected Paper 1 pipeline

Leakage-free implementation of the two-stage **GIWRF + SHAP** refinement with two additions:

| Stage | Status | Code |
|---|---|---|
| Preprocessing (response coding, min-max), fitted inside each fold | existing | `giwrf_shap/preprocess.py` |
| Stage 1: GIWRF ranking and candidate set (Eqs. 6-18) | existing, size chosen on validation | `selection/giwrf.py` |
| Stage 1.5: redundancy clustering, representative chosen by the deployed tree | **new** | `selection/redundancy.py` |
| Stage 2 (original): one-shot tree-SHAP pruning (Eqs. 19-20) | existing | `selection/shap_prune.py` |
| Stage 2+: validation-fold SHAP, cluster-level aggregation, iterative option, validation stopping | **extended** | `selection/shap_prune.py` |
| Stability selection over folds, then one test evaluation | **new** | `experiment.py` |

Workflow diagram: `docs/workflow.png`.

## Install and test
```bash
pip install -r requirements.txt
python -m pytest -q tests                       # 20 tests, about 10 s
python -m giwrf_shap.run --config configs/smoke.yaml --dataset synthetic --out results_smoke   # about 20 s
```
The smoke run uses synthetic data and is only a plumbing check. Its numbers mean nothing.

## Data (download yourself)
| Dataset | Put in | Files | Split |
|---|---|---|---|
| UNSW-NB15 | `data/unsw_nb15/` | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | official 175,341 / 82,332 |
| CIC-IDS2017 | `data/cicids2017/` | all daily `*.csv` files | fixed stratified 70/30 (seed in config) |
| ToN-IoT | `data/ton_iot/` | `Train_Test_Network.csv` | fixed stratified 70/30 (seed in config) |

## Run
```bash
python -m giwrf_shap.run --config configs/default.yaml --dataset unsw_nb15
python -m giwrf_shap.run --config configs/default.yaml --dataset unsw_nb15 --methods all,giwrf,giwrf_shap,giwrf_A_B   # subset
```
Start with a subset on UNSW-NB15 and check timing before running all 13 methods on the large datasets.
Use `cicids2017.max_rows` to subsample for a first pass. `fair_timing: true` gives each method a cold cache.

## Protocol (what keeps it leakage-free)
1. The official test set sits in a `SealedTest` object. Any access before `unseal()` raises `LeakageError`; `unseal()` works once. Tests enforce this.
2. 5-fold x 2-repeat stratified CV on the training split. In every fold, preprocessing (out-of-fold response coding, imputation, min-max), GIWRF, clustering and SHAP are fitted on the training part only. Thresholds, K, correlation threshold, representative, pruning depth and stopping point are chosen on the validation part.
3. Size rule (paper Eq. 18, on validation): the smallest set within `selection.eps` (0.01) of the best validation F1.
4. Stability selection: features kept in at least tau of the folds; tau chosen on validation folds.
5. Final: retrain on the full training split with the consensus set, evaluate on the sealed test set once (`test_final.csv`).

## Methods (for the ablation table)
`all`, `giwrf`, `shap_only`, `giwrf_shap` (current method, selection moved off the test set), `giwrf_A`, `giwrf_A_shap`, `giwrf_B`, `giwrf_A_B`, `giwrf_A_B_grouped`, baselines `mi`, `rfe`, `perm`, `shap_rfe`. Reference for Wilcoxon tests: `giwrf_shap`.

## Outputs per dataset (`results/<dataset>/`)
| File | Content |
|---|---|
| `metrics.csv` | per fold and method: validation accuracy, precision, recall, F1, FPR, n_features, train/inference time, selection time |
| `summary.md` | mean ± std tables, Wilcoxon p-values vs reference, stability, test results |
| `stability.csv` | Jaccard of selected sets and of top-k rankings across folds |
| `diagnostics.csv` | shadowing diagnosis (GIWRF top-k features with zero SHAP and a correlated partner), clusters, chosen thresholds |
| `test_final.csv` | sealed test results per method and model (dt, rf, xgb), model size, timing |
| `per_class.csv` | detection rate per attack category (specificity for normal) |
| `selected_features.csv` | survival frequency per feature and final membership |
| `models/*.joblib`, `test_sample_preprocessed.csv` | for `edge_benchmark.py` on a Raspberry Pi |
| `run_meta.json`, `environment.json` | seeds, config, final sets, test-set log, library versions |

## Assumptions to confirm against your original code
1. **GIWRF importance (Eq. 11).** Implemented with scikit-learn's Random Forest, Gini impurity, class weights w_p = n_n/N, w_n = n_p/N as sample weights, and `feature_importances_` (weighted impurity decrease, normalised). The paper does not define the node weight w_{y_tau} for mixed nodes, so exact values may differ from yours. Compare rankings with your code on UNSW-NB15 before trusting absolute thresholds.
2. **Decision Tree (Eq. 24).** `max_depth=10`, `min_samples_leaf=20`, `max_leaf_nodes=161`, `min_impurity_decrease=6e-5`. scikit-learn weights the impurity threshold by the fraction of samples reaching the node, so it is close to, not identical with, a raw gain threshold.
3. **GIWRF trees.** 500 trees, `max_features="sqrt"`, otherwise unrestricted growth (the paper does not state this).
4. **Original SHAP sample.** The paper computed SHAP on test instances. Here the original-method rows (`giwrf_shap`, `shap_only`) use a training sample, and Stage 2+ uses a validation sample.
5. **Consensus step.** tau is chosen on validation folds that also produced the per-fold sets, so those scores are mildly optimistic. The test set is untouched. For a stricter version, nest the consensus selection inside an outer loop.
6. **Representative rule `deployed_tree`.** Greedy, largest clusters first; ties go to the higher GIWRF rank.
7. **Not tested on real data.** Everything here was tested on synthetic data only; the three datasets were not available in the build environment.
8. **Preprocessing details not in the paper** (median imputation, constant-column removal, dropped identifier columns in ToN-IoT) are my choices. Edit `data.py` if you prefer others.

## Extending to Papers 2-4
Models are created in `models.py::make_model`. Add a CNN, autoencoder or TCN there and keep the fold, selection and final-test code unchanged. SHAP for non-tree models needs `shap.DeepExplainer` or `GradientExplainer`; `selection/shap_prune.py::shap_class1` is the single place to extend.
