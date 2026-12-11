# Challenge 3 — Recommender System, Item Rating Prediction

**Course** CAI 4105 — Introduction to Machine Learning
**Team members** Patricia, Mario, Ronald

## Overview

This project develops, validates, and compares collaborative filtering and matrix factorization models to predict user-item ratings on a [1, 5] scale across 200 users and 200 items. The supplied data contain 7,500 labeled training interactions and 2,500 unlabeled test interactions. Root Mean Squared Error (RMSE) is the primary metric.

## Repository Contents

- `Untitled.ipynb` — Jupyter notebook covering data exploration, preprocessing, five-fold cross-validation, baseline and tuned models, hybrid blending, and instructions for final prediction generation.
- `challenge3_train.csv` — 7,500 training interactions with the target `rating`.
- `challenge3_test.csv` — 2,500 test interactions with no target ratings.
- `predictions.csv` — Submitted continuous rating predictions with 2,500 rows and columns `ID,rating`.
- `requirements.txt` — Pinned versions of the notebook's direct dependencies and Jupyter tools.
- `README.md` — Methodology, saved validation results, model selection, and environment setup.

## Approach and Validation Strategy

- **Exploratory analysis and preprocessing.** The notebook checks missing values, duplicate user-item pairs, rating distributions, user and item activity, cold-start users/items, and training matrix sparsity (81.25%). User and item IDs are mapped to contiguous indices, and `ID` is excluded from predictors.
- **Five-fold cross-validation.** `KFold(n_splits=5, shuffle=True, random_state=42)` splits the 7,500 training ratings into 6,000 training and 1,500 validation interactions per fold. Rating matrices, biases, similarity matrices, and latent factors for each evaluated model are fitted using that fold's training ratings.
- **Model improvement.** Experiments vary neighborhood sizes, similarity measures, shrinkage, regularization, latent-factor counts, Soft-Impute thresholds, and blend weights using the same validation folds.

## Model Comparison

The values below summarize the completed five-fold notebook run. Hyperparameters and blend weights were selected using these folds, so the reported RMSE is a model-selection estimate.

| Model | Configuration | Train RMSE | Validation RMSE, mean ± standard deviation |
| --- | --- | ---: | ---: |
| Global Mean Baseline | Global training mean | 0.9987 | 0.9985 ± 0.0311 |
| User Mean Baseline | User training mean | 0.9271 | 0.9607 ± 0.0203 |
| Item Mean Baseline | Item training mean | 0.9185 | 0.9466 ± 0.0291 |
| User-Based CF (KNN) | Mean-centered cosine, `k=25` | 0.6229 | 0.9128 ± 0.0219 |
| Item-Based CF (KNN) | Adjusted cosine, `k=25` | 0.5792 | 0.9099 ± 0.0192 |
| Regularized Bias Baseline | Global mean plus user/item biases, `reg_u=reg_i=5.0` | 0.8480 | 0.8963 ± 0.0215 |
| Tuned Biased Matrix Factorization | SGD, `n_factors=3`, `reg_factors=0.12`, `n_epochs=35` | 0.8430 | 0.8981 ± 0.0197 |
| Soft-Impute SVD | `tau=6.5`, `n_iters=15` | 0.6705 | 0.8904 ± 0.0202 |
| **Selected Hybrid Ensemble** | **`0.85 * Soft-Impute SVD + 0.15 * Biased MF`** | — | **0.8902 ± 0.0203** |

## Final Model

The selected hybrid combines Soft-Impute SVD with `tau=6.5` and 15 imputation iterations (85% weight) with biased matrix factorization (15% weight). The matrix-factorization component uses four latent factors, factor regularization 0.10, bias regularization 0.05, learning rate 0.012, learning-rate decay 0.96, and 35 epochs. This component differs from the three-factor configuration reported in the standalone tuning row.

The blend achieved the lowest mean validation RMSE, improving on Soft-Impute alone by about 0.0002. It combines low-rank structure with regularized user/item factors, while requiring two fitted components. The notebook uses `RANDOM_STATE=42`.

## Environment Setup

The full notebook was executed from a fresh kernel using Python 3.12.12 and the pinned versions in `requirements.txt`.

Verification covered every notebook code cell, all five validation folds, tuning, the full-data fit, and CSV export. The exported ratings were checked against the final hybrid's predictions.

Run these commands from the repository root, with Python 3.12 installed.

### Windows PowerShell

```powershell
Set-Location challenge_3
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name challenge3 --display-name "Python (Challenge 3)"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m jupyterlab
```

### macOS or Linux

```bash
cd challenge_3
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name challenge3 --display-name "Python (Challenge 3)"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m jupyterlab
```

Open `Untitled.ipynb`, select the `Python (Challenge 3)` kernel, restart the kernel, and run all cells. Keep both CSV datasets beside the notebook. Model tuning can take time.

Step 6 fits both hybrid components on all 7,500 training ratings and writes `predictions.csv` with 2,500 rows and the columns `ID,rating`. It checks that test IDs and row order are preserved, every rating is finite and between 1 and 5, and saved CSV values match the fitted model's continuous predictions.
