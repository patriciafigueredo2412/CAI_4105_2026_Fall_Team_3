```markdown
# CAI 4105: Applied Machine Learning Challenges

End-to-end machine learning pipelines developed for **CAI 4105** at **Florida International University (Fall 2026)** by **Team 3** (Patricia Figueredo Ventura, Mario, Ronald, and Bianca). This repository covers supervised regression, imbalanced binary classification, and recommendation systems.

---

## Repository Structure

```text
├── challenge_1/                # Apartment Rental Price Prediction (Regression)
│   ├── data/                   # Raw train/test datasets (excluded from Git if >100MB)
│   ├── notebooks/              # EDA, feature engineering, CV tuning & error analysis
│   └── submissions/            # Final test predictions
├── challenge_2/                # E-Commerce Purchase Intent Prediction (Classification)
│   ├── data/                   # Online shopper session data
│   ├── notebooks/              # Imbalance handling, feature engineering & F1 threshold tuning
│   └── submissions/            # Final test predictions (predictions.csv)
├── challenge_3/                # Recommendation System (In Progress)
│   ├── data/
│   └── notebooks/
├── environment.yml             # Conda environment specification
└── README.md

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

### 3. Challenge 3 — Recommendation System *(Upcoming)*

* **Objective:** Build and evaluate a personalized recommendation engine using user-item interaction data and item metadata.
* **Planned Approach:**
* Baseline popularity and similarity heuristics.
* Collaborative filtering (matrix factorization / nearest-neighbor user-item modeling) and hybrid content-based features.
* Ranking evaluation using precision/recall@K, MAP@K, or NDCG.



---

## Setup & Reproducibility

1. **Clone the repository:**
```bash
git clone [https://github.com/patriciafigueredo/CAI_4105_2026_Fall_Team_3.git](https://github.com/patriciafigueredo/CAI_4105_2026_Fall_Team_3.git)
cd CAI_4105_2026_Fall_Team_3

```


2. **Create and activate the Conda environment:**
```bash
conda env create -f environment.yml
conda activate cai4105

```


*(Alternatively, install core dependencies directly: `pip install numpy pandas scikit-learn matplotlib seaborn jupyterlab`.)*
3. **Run the notebooks:**
Launch JupyterLab from the repository root and execute the notebooks in each `challenge_*/notebooks/` directory top-to-bottom.

---

## Tech Stack

* **Language:** Python 3
* **Data & ML:** `pandas`, `numpy`, `scikit-learn` (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`)
* **Visualization & Environment:** `matplotlib`, `seaborn`, JupyterLab, Anaconda, Git/GitHub

```

```