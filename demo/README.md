# GIWRF + SHAP Streamlit Demo

## Setup

From the repository root, install the demo's pinned dependencies:

```powershell
python -m pip install -r demo/requirements.txt
```

## Run order

```powershell
python demo/train_and_save.py
streamlit run demo/app.py
```

The training command reuses the repository's response-coding and Min-Max
preprocessing helpers and its Decision Tree factory. It saves artifacts to
`demo/artifacts/`; subsequent runs skip training when all required artifacts
exist. Pass `--force` to rebuild them.

## Method summary

The demo processes UNSW-NB15 with the project's training-fitted response coding
for `proto`, `service`, and `state`, followed by training-fitted Min-Max scaling.
GIWRF ranks the 42 features, and the project's Decision Tree is evaluated on
the 42-, 26-, 21-, 20-, and 17-feature configurations. The final binary
Decision Tree uses the saved 17-feature SHAP-pruned list and the exact
hyperparameters in `src/train_models.py`. The app displays test-set metrics,
GIWRF importance, global Attack-class mean absolute SHAP values, and a
record-specific SHAP explanation.

## Five-step demo script

1. Run `python demo/train_and_save.py`, then launch `streamlit run demo/app.py`.
2. In **Live prediction**, choose a sample whose true label is **NORMAL** and
   show its prediction and probability.
3. Choose a sample whose true label is **ATTACK** and show its prediction and
   probability.
4. Open **Why? (SHAP)** and explain the features pushing the selected record
   toward its predicted class.
5. Open **Pipeline results** and show the measured results table and feature
   importance charts.
