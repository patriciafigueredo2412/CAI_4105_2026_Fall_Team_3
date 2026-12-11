# CAI 4105: Applied Machine Learning Challenges

End-to-end machine learning pipelines developed for **CAI 4105** at **Florida International University (Fall 2026)** by **Team 3** (Patricia Figueredo Ventura, Mario, Ronald, and Bianca). This repository covers supervised regression, imbalanced binary classification, and recommendation systems.

---

## Repository Structure

```text
challenge_1/
    final_challenge1_corrected.ipynb
    challenge1_train.csv
    challenge1_test.csv
    predictions.csv
    README.md
    requirements.txt
challenge_2/
    Challenge2.ipynb
    challenge2_train.csv
    challenge2_test.csv
    predictions.csv
    README.md
challenge_3/
    Untitled.ipynb
    challenge3_train.csv
    challenge3_test.csv
    predictions.csv
    README.md
    requirements.txt
README.md
requirements.txt
```

---

## Challenges Overview

### 1. Challenge 1 — Apartment Rental Price Prediction (Regression)

* **Objective:** Predict monthly apartment rental prices from property attributes, spatial features, and listing metadata across 7,398 training listings.
* **Methodology & Feature Engineering:**
* Built a leak-free `scikit-learn` `Pipeline` and `ColumnTransformer` evaluated via **5-Fold Cross-Validation** optimizing **RMSE**.
* Engineered custom domain features (`RealEstateFeatureEngineer`), including `sqft_per_room` and `bed_bath_ratio`, alongside missing-value imputation, scaling, and categorical encoding.


* **Models Evaluated:** Linear Regression (baseline), Ridge/Lasso, Decision Tree (Val RMSE: 562.27), Random Forest (best baseline Val RMSE: 426.51), and Gradient Boosting, followed by `GridSearchCV` hyperparameter tuning.

### 2. Challenge 2 — Online Purchase Prediction (Imbalanced Classification)

* **Objective:** Predict whether an online shopping session ends in a completed transaction (`Revenue`) across 9,247 training sessions and 3,083 test sessions, addressing severe class imbalance (~84.5% negative vs. ~15.5% positive) and zero-inflated `PageValues`.
* **Methodology & Feature Engineering:**
* Evaluated 7 baseline classifiers using **5-Fold Stratified Cross-Validation** (`random_state=42`) optimizing positive-class **F1-score**.
* Developed a custom `ECommerceFeatureEngineer` transformer to capture session engagement ratios, bounce/exit behavior, and page-value interactions.


* **Champion Model:** Tuned `RandomForestClassifier` (`n_estimators=300`, `max_depth=15`, `min_samples_leaf=3`, `min_samples_split=4`, `max_features=0.5`, `class_weight='balanced_subsample'`) with an optimized decision threshold ($p \ge 0.510$), achieving a **0.6999 validation F1-score**.

### 3. Challenge 3 — Item Rating Prediction

* **Objective.** Predict ratings from 1 to 5 for user-item interactions using 7,500 training ratings across 200 users and 200 items.
* **Models evaluated.** Mean-based baselines, user-based KNN, item-based KNN, matrix factorization, and Soft-Impute SVD, compared using five-fold validation RMSE.
* **Selected model.** An 85% Soft-Impute SVD and 15% biased matrix-factorization blend with a mean validation RMSE of 0.8902.
* **Submission.** [Challenge 3 notebook](challenge_3/Untitled.ipynb), [predictions](challenge_3/predictions.csv), and [setup and model details](challenge_3/README.md). The notebook fits the selected hybrid on all labeled ratings and exports 2,500 predictions.


---

## Setup & Reproducibility

Clone the repository and follow the setup instructions for the challenge you want to run.

```bash
git clone https://github.com/patriciafigueredo2412/CAI_4105_2026_Fall_Team_3.git
cd CAI_4105_2026_Fall_Team_3
```

- [Challenge 1 setup](challenge_1/README.md)
- [Challenge 2 setup](challenge_2/README.md)
- [Challenge 3 setup](challenge_3/README.md)

For Challenge 3, the verified environment uses Python 3.12.12 and `challenge_3/requirements.txt`. Launch JupyterLab from `challenge_3` and run `Untitled.ipynb` with the `Python (Challenge 3)` kernel.


---

## Tech Stack

* **Language:** Python 3
* **Data & ML:** `pandas`, `numpy`, `scikit-learn` (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`)
* **Visualization & Environment:** `matplotlib`, `seaborn`, JupyterLab, Anaconda, Git/GitHub
