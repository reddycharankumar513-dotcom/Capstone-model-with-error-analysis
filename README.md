# Tuned Churn Model and Error Analysis

This repository adds hyperparameter tuning, held-out evaluation, grouped error analysis, a deployment verdict, and an interactive Vercel-ready web dashboard + Python serverless API to the leak-free pipeline.

## Files
- `tuned_model_error_analysis.ipynb`: reproducible ML experiment.
- `customer_churn.csv`: synthetic binary classification dataset (600 rows).
- `tuned_churn_model.joblib`: fitted scikit-learn pipeline.
- `test_predictions_and_errors.csv`: held-out predictions and FP/FN labels (120 rows).
- `grouped_error_analysis.csv`: error counts/rates by contract, plan, gender, and support-call count.
- `experiment_results.json`: metric summary.
- `public/`: interactive web dashboard (`index.html`, `styles.css`, `app.js`, `data/dashboard_data.json`).
- `api/`: Vercel Python serverless functions (`predict.py`, `health.py`, `_predictor.py`, `_data/model_params.json`).
- `vercel.json`: Vercel deployment configuration (`framework: null`, `public/` static output, `api/*.py` serverless endpoints).
- `scripts/dev_server.py`: local development server mirroring Vercel routing.
- `scripts/export_artifacts.py`: exports fitted pipeline weights and evaluation JSONs for the web app.
- `tests/verify_parity.py`: verifies machine-precision parity between `tuned_churn_model.joblib` and `api/_predictor.py`.
- `requirements-ml.txt`: ML & Jupyter dependencies for running the notebook and verification scripts locally.
- `requirements.txt`: kept minimal (pure-stdlib serverless API) for Vercel's 250 MB function limit.

## Results from this fixed split

| Metric | Baseline | Tuned |
|---|---:|---:|
| Mean CV ROC-AUC (3-fold) | 0.6487 | 0.6501 |
| Test accuracy | 0.6333 | 0.6417 |
| Test ROC-AUC | 0.6840 | 0.6843 |
| Test F1 | 0.7179 | 0.6950 |

Tuning slightly increases test accuracy and ROC-AUC on this split, while F1 falls. This is a trade-off, not an unqualified win. The selected model is chosen using training-only CV ROC-AUC.

## Error analysis

The notebook and dashboard group false positives and false negatives by `contract`, `plan`, `gender`, and `support_calls`. False positives may cause unnecessary retention activity; false negatives miss churn-risk customers. Group error rates on this small sample are descriptive and noisy, not causal.

## Verdict

**Do not deploy to real customers yet.** The dataset is synthetic and the measured improvement is small. Before production, evaluate on representative real data with a temporal holdout, choose the decision threshold using business costs, assess calibration and subgroup errors with adequate sample sizes, and monitor drift in a controlled pilot.

## Run locally (Web App & API)

Python 3.10+ (no external packages required to run `scripts/dev_server.py`):

```bash
python scripts/dev_server.py --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Run the ML notebook & verification tests

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Then:
```bash
pip install -r requirements-ml.txt
python scripts/export_artifacts.py
python tests/verify_parity.py
jupyter notebook
```

Open `tuned_model_error_analysis.ipynb` and run all cells. The dataset is local, so no download is required.

## Deploy to Vercel

The project is pre-configured for Vercel (`vercel.json` + `public/` static dashboard + `api/*.py` zero-dependency Python serverless endpoints).

1. Import this GitHub repository in the [Vercel Dashboard](https://vercel.com/new) (Framework Preset: **Other**, Root Directory: `.`), and click **Deploy**.
2. Or deploy via CLI:
   ```bash
   vercel login
   vercel --prod
   ```

## Leakage controls

The split happens before tuning. Imputation, scaling, and one-hot encoding are in the pipeline. `GridSearchCV` fits the full pipeline independently on each CV training fold. The test split is not used to select hyperparameters.
