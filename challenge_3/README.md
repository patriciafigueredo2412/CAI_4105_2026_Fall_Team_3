# Challenge 3: Recommender System — Item Rating Prediction

**Course:** CAI 4105 — Introduction to Machine Learning  
**Team Members:** Patricia , Mario, Ronald  

## Overview
This project develops, validates, and compares collaborative filtering and matrix factorization models to predict user-item ratings on a $[1, 5]$ scale across **200 users** and **200 items** (`7,500` labeled training interactions; `2,500` unlabeled test interactions), evaluated by **Root Mean Squared Error (RMSE)**.

## Repository Contents
- `challenge_3.ipynb` — Complete end-to-end Jupyter notebook covering EDA, leakage-free preprocessing, 5-fold cross-validation, baseline and tuned models, hybrid blending, and test inference.
- `predictions.csv` — Final continuous rating predictions (`2,500` rows, columns `ID,rating`).
- `requirements.txt` — Python dependencies required to reproduce the environment (`numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`).
- `README.md` — Summary of methodology, validation results, and final model selection.

## Approach & Validation Strategy
- **Exploratory Analysis & Preprocessing:** Verified zero missing values, zero duplicate `(user_id, item_id)` pairs, and zero cold-start users/items between train and test splits (`81.25%` training matrix sparsity). Mapped user and item IDs to contiguous 0-based indices while keeping `ID` isolated from predictors.
- **5-Fold Cross-Validation:** Used `KFold(n_splits=5, shuffle=True, random_state=42)` across the 7,500 training ratings (`6,000` train / `1,500` validation per fold). Inside every fold, interaction matrices, user/item biases, similarity matrices, and latent factors were fit **strictly on the training split** to prevent data leakage.

## Model Comparison (5-Fold CV RMSE)
| Model | Configuration | Train RMSE | Val RMSE (Mean ± Std) |
| :--- | :--- | :---: | :---: |
| Global Mean Baseline | $\mu$ | 0.9987 | 0.9985 ± 0.0311 |
| User Mean Baseline | $\bar{r}_u$ | 0.9271 | 0.9607 ± 0.0203 |
| Item Mean Baseline | $\bar{r}_i$ | 0.9185 | 0.9466 ± 0.0291 |
| User-Based CF (KNN) | Mean-centered Cosine ($k=25$) | 0.6229 | 0.9128 ± 0.0219 |
| Item-Based CF (KNN) | Adjusted Cosine ($k=25$) | 0.5792 | 0.9099 ± 0.0192 |
| Regularized Bias Baseline | $\mu + b_u + b_i$ ($\lambda_u=\lambda_i=5.0$) | 0.8480 | 0.8963 ± 0.0215 |
| Tuned Biased Matrix Factorization | SGD ($f=4, \lambda_f=0.10, \text{epochs}=35$) | — | 0.8981 ± 0.0197 |
| Soft-Impute SVD | Nuclear-norm thresholding ($\tau \approx 6.0$) | 0.6347 | 0.8904 ± 0.0202 |
| **Final Hybrid Ensemble** | **`0.85 * Soft-Impute SVD + 0.15 * Biased MF`** | — | **`0.8902 ± 0.0203`** |

## Final Model & Reproduction
The final model blends **Soft-Impute SVD** (`85%` weight) with **L2-Regularized Biased Matrix Factorization** (`15%` weight), trained on all 7,500 training ratings with `RANDOM_STATE = 42`. To reproduce `predictions.csv`, install the packages in `requirements.txt`, place `challenge3_train.csv` and `challenge3_test.csv` in the working directory, and run all cells in `challenge_3.ipynb`.