# Loan Approval Prediction — End-to-End ML Pipeline & FastAPI Service

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.12-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Test F1](https://img.shields.io/badge/Held--Out%20Test%20F1-0.9849-2ea44f)](model/metrics.json)
[![Test ROC-AUC](https://img.shields.io/badge/Held--Out%20ROC--AUC-0.9987-0969da)](model/metrics.json)

An end-to-end supervised credit-underwriting project covering data engineering, exploratory data analysis, leak-free cross-validation, two-stage hyperparameter tuning and stacking, and a stateless **FastAPI + Uvicorn + systemd** inference service engineered to run within a **1 GiB RAM AWS EC2 Free Tier** footprint.

---

## Table of Contents

- [Project Overview and Key Results](#project-overview-and-key-results)
- [End-to-End Architecture](#end-to-end-architecture)
- [Dataset and Exploratory Data Analysis](#dataset-and-exploratory-data-analysis)
- [Modeling, Evaluation, and Interpretability](#modeling-evaluation-and-interpretability)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Testing and Postman Suite](#testing-and-postman-suite)
- [Deployment](#deployment)
- [Environment Variables Reference](#environment-variables-reference)

---

## Project Overview and Key Results

Retail lenders face **asymmetric underwriting risk**:

- **False Positives (FP)** — approving an unqualified applicant — lead directly to credit default losses.
- **False Negatives (FN)** — rejecting a creditworthy applicant — forfeit interest revenue and customer lifetime value.

This project formulates loan underwriting as binary classification (`Approved = 1`, `Rejected = 0`) using 11 borrower financial, credit-bureau, and collateral features. A leak-free preprocessing and training-only 50/50 undersampling workflow feeds a **Stacking Meta-Classifier** combining tuned **Decision Tree**, **Gradient Boosting**, and **Random Forest** pipelines via a **Logistic Regression** meta-learner, serialized as a single self-contained [`model/loan_pipeline.joblib`](model/loan_pipeline.joblib) artifact and served over HTTP by [`deploy/app.py`](deploy/app.py).

> **Academic Context:** Developed by **Visal Pov** at the **American University of Phnom Penh** for **CLD 375 – Cloud Machine Learning Foundation and Data Engineering** (Prof. Chandan Mukherjee, Fall 2026). Full academic write-up: [`DE-ML_Final_Project_Document_Loan_Approval.docx`](DE-ML_Final_Project_Document_Loan_Approval.docx).

### Headline Held-Out Test Metrics (`n = 854`, Untouched 62.2% / 37.8% Split)

Source: [`model/metrics.json`](model/metrics.json) (`threshold = 0.50`, `training_strategy = random_undersampling_50_50`):

| Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Confusion Matrix (`TN / FP / FN / TP`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **98.13%** (`0.9813`) | **98.68%** (`0.9868`) | **98.31%** (`0.9831`) | **0.9849** | **0.9987** | **0.9992** | `316 / 7 / 9 / 522` (`838 / 854` correct) |

---

## End-to-End Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Engineering"]
        A["loan_approval_dataset.csv (4,269 × 13 raw)"] --> B["Deterministic Cleaning (strip whitespace, clip assets >= 0, drop loan_id)"]
    end

    subgraph Train["2. Leak-Free Training & Ensembling"]
        B --> C["Stratified 80/20 Split (3,415 Train | 854 Held-Out Test)"]
        C --> D["5-Fold BalancedStratifiedKFold CV (50/50 train fold, real-prior val fold)"]
        D --> E["Stage 1: GridSearchCV Tuning (Decision Tree, Gradient Boosting, Random Forest)"]
        E --> F["Stage 2: StackingClassifier (5-fold OOF probs -> LogReg on 2,580 50/50 rows)"]
        F --> G["Held-Out Evaluation & Reload Parity Check (max diff < 1e-12)"]
    end

    subgraph Artifacts["3. Versioned Artifacts (model/)"]
        G --> H["loan_pipeline.joblib (1.9 MB) + feature_order.json + metrics.json"]
    end

    subgraph Serve["4. Stateless Serving (EC2 Free Tier)"]
        H --> I["FastAPI 0.115.12 (deploy/app.py v1.3.0: Web UI, 4-model committee, unified errors)"]
        I --> J["Uvicorn (--workers 1, ~260 MB RAM) managed by systemd (loan-api.service)"]
        J --> K["Web UI: / | API: /health, /model-info, /api/config, /predict, /predict/committee, /predict/batch, /docs"]
    end
```

---

## Dataset and Exploratory Data Analysis

- **Source:** Kaggle [`architsharma01/loan-approval-prediction-dataset`](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset), bundled at [`loan_approval_dataset.csv`](loan_approval_dataset.csv) (the training script checks `LOAN_CSV`, then `./loan_approval_dataset.csv`, then `kagglehub` as fallback).
- **Shape & Integrity:** **4,269 rows × 13 raw columns** (`loan_id` dropped → **11 predictive features** + `loan_status` target), **0 missing values**, and **0 duplicate applicant profiles** (excluding `loan_id`).
- **Raw Target Distribution:** `2,656` **Approved (62.22%)** vs. `1,613` **Rejected (37.78%)**.

### Deterministic Pre-Split Cleaning

1. **Whitespace normalization:** 12 of 13 raw column headers (every column except `loan_id`) and all categorical string values contain leading spaces (e.g., `' cibil_score'`, `' Graduate'`, `' Approved'`); all headers and string fields are stripped.
2. **Negative asset correction:** `28` rows (`0.66%`) contain negative `residential_assets_value` down to `-100,000`; all four asset columns are clipped at a lower bound of `0`.
3. **Outlier audit (Tukey 1.5×IQR):** Flagged only in three right-skewed asset columns — `residential_assets_value` (`52` rows, `1.22%`), `commercial_assets_value` (`37`, `0.87%`), and `bank_asset_value` (`5`, `0.12%`). All are retained as valid high-net-worth borrowers.
4. **Target encoding & ID removal:** `Approved -> 1`, `Rejected -> 0`; `loan_id` is removed prior to modeling.

### Canonical 11-Feature Schema

Defined in [`model/feature_order.json`](model/feature_order.json) and enforced at inference time by `LoanApplication` in [`deploy/app.py`](deploy/app.py):

| # | Feature | Dataset Type & Range (Cleaned) | API Type & Validation Rule | Nullable in API? |
| :-: | :--- | :--- | :--- | :---: |
| 1 | `no_of_dependents` | `int`, `0` – `5` (6 unique) | `int`, `0 <= x <= 20` | No |
| 2 | `education` | `Graduate` (2,144) / `Not Graduate` (2,125) | `"Graduate"` \| `"Not Graduate"` (trimmed) | No |
| 3 | `self_employed` | `Yes` (2,150) / `No` (2,119) | `"Yes"` \| `"No"` (trimmed) | No |
| 4 | `income_annum` | `float`, `200,000` – `9,900,000` | `float`, `> 0` | No |
| 5 | `loan_amount` | `float`, `300,000` – `39,500,000` | `float`, `> 0` | No |
| 6 | `loan_term` | `int`, `2` – `20` (even 2-yr steps) | `int`, `1 <= x <= 40` (years) | No |
| 7 | `cibil_score` | `int`, `300` – `900` (601 unique) | `int`, `300 <= x <= 900` | No |
| 8 | `residential_assets_value` | `float`, `0` – `29,100,000` (raw min `-100,000`) | `float \| None`, `>= 0` | Yes (median-imputed) |
| 9 | `commercial_assets_value` | `float`, `0` – `19,400,000` | `float \| None`, `>= 0` | Yes (median-imputed) |
| 10 | `luxury_assets_value` | `float`, `300,000` – `39,200,000` | `float \| None`, `>= 0` | Yes (median-imputed) |
| 11 | `bank_asset_value` | `float`, `0` – `14,700,000` | `float \| None`, `>= 0` | Yes (median-imputed) |

### Key EDA Insights

- **CIBIL Score Regime Cutoff (`~550`):** `cibil_score` is by far the dominant predictor (Pearson `r = +0.7705`, Mutual Information `0.5042` nats). Applicants with `cibil_score >= 550` see a **99.5%** approval rate, compared to **10.4%** below `550`.
- **Short-Term Loan Premium:** 2-year (`78.0%`) and 4-year (`81.9%`) loans approve well above the `62.2%` baseline, whereas 6–20 year terms range from `52.5%` to `60.9%`.
- **Demographic Parity:** `education` (`62.45%` Graduate vs. `61.98%` Not Graduate) and `self_employed` (`62.23%` Yes vs. `62.20%` No) exhibit near-zero marginal separation.
- **Wealth Collinearity:** `income_annum` correlates strongly with `loan_amount` (`r = 0.93`), `luxury_assets_value` (`r = 0.93`), and `bank_asset_value` (`r = 0.85`), favoring tree ensembles over linear distance models.

| Target Balance & CIBIL Regime Cutoff | Approval Rate by Loan Term |
| :---: | :---: |
| ![Class Balance and CIBIL Score Distribution](images/02_class_balance_cibil.png) | ![Loan Approval Rate by Loan Term](images/04_loan_term_approval_rate.png) |

---

## Modeling, Evaluation, and Interpretability

### Leak-Free Split, Balanced CV, and Preprocessing

All modeling code lives in [`loan_approval_model.ipynb`](loan_approval_model.ipynb) (48 cells) paired via Jupytext with [`loan_approval_model.py`](loan_approval_model.py) (`RANDOM_STATE = 42`, executed on Python `3.13.14` / `scikit-learn 1.6.1`):

1. **Stratified 80/20 Split:** `3,415` full training rows (`2,125` Approved / `1,290` Rejected, `62.23%`) and `854` untouched held-out test rows (`531` Approved / `323` Rejected, `62.18%`).
2. **Training-Only 50/50 Random Undersampling:** The final training set (`X_train_bal`) drops `835` majority-class rows to produce `2,580` real rows (`1,290` Approved / `1,290` Rejected, `50.00%`). The test set is never resampled.
3. **Custom `BalancedStratifiedKFold` (5 Folds):** During cross-validation, only each fold's training partition is undersampled to 50/50 (`2,064` rows: `1,032` / `1,032`, `~668` Approved dropped) while every validation fold (`683` rows) retains the real 62/38 class prior — preventing leakage and optimistic validation bias.
4. **In-Pipeline `ColumnTransformer`:**
   - Categorical (`education`, `self_employed`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", drop="if_binary")`
   - Numeric (9 features): `SimpleImputer(strategy="median")` → `StandardScaler()`

### 5-Fold Balanced CV Benchmark (Default Hyperparameters)

Exact values from [`model/cv_results.csv`](model/cv_results.csv):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train F1 | F1 Gap (Train − CV) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `0.9719 ± 0.0055` | `0.9843 ± 0.0056` | `0.9704 ± 0.0095` | **0.9772 ± 0.0045** | `0.9724 ± 0.0051` | `1.0000` | `+0.0228` | `0.1` |
| **Gradient Boosting** | `0.9710 ± 0.0074` | `0.9876 ± 0.0064` | `0.9656 ± 0.0164` | `0.9764 ± 0.0062` | **0.9972 ± 0.0011** | `0.9958` | `+0.0194` | `0.4` |
| **Random Forest** (`n_estimators=200`) | `0.9707 ± 0.0062` | **0.9904 ± 0.0059** | `0.9624 ± 0.0140` | `0.9761 ± 0.0052` | `0.9969 ± 0.0016` | `1.0000` | `+0.0239` | `0.5` |
| SVM (RBF) | `0.9291 ± 0.0144` | `0.9758 ± 0.0080` | `0.9087 ± 0.0205` | `0.9409 ± 0.0126` | `0.9791 ± 0.0054` | `0.9515` | `+0.0105` | `1.1` |
| Logistic Regression | `0.9192 ± 0.0131` | `0.9589 ± 0.0112` | `0.9092 ± 0.0142` | `0.9333 ± 0.0110` | `0.9658 ± 0.0083` | `0.9245` | `-0.0088` | `1.0` |
| KNN (`k=11`) | `0.8996 ± 0.0208` | `0.9709 ± 0.0118` | `0.8645 ± 0.0282` | `0.9144 ± 0.0188` | `0.9663 ± 0.0071` | `0.9273` | `+0.0129` | `1.0` |
| Baseline (Stratified 50/50) | `0.4922 ± 0.0203` | `0.6153 ± 0.0205` | `0.4908 ± 0.0163` | `0.5461 ± 0.0182` | `0.4927 ± 0.0216` | `0.4986` | `-0.0475` | `1.7` |

### Stage 1 (`GridSearchCV`) & Stage 2 (Stacking Meta-Classifier)

The top three tree families were tuned with `GridSearchCV(scoring="f1", refit=False)` over `BalancedStratifiedKFold`, refitted on the 50/50 `X_train_bal` split, and combined in a `StackingClassifier` generating 5-fold `StratifiedKFold` out-of-fold probabilities for a `LogisticRegression(max_iter=2000, random_state=42)` meta-learner:

| Base Model | Search Grid | Best Parameters | CV F1 Before | CV F1 After | Δ CV F1 | Meta-Learner Weight |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | `n_estimators: [100, 200]`, `learning_rate: [0.05, 0.1]`, `max_depth: [2, 3, 4]` | `learning_rate=0.05, max_depth=4, n_estimators=200` | `0.9764` | `0.9815` | `+0.0051` | `+3.091` |
| **Decision Tree** | `max_depth: [None, 6, 10, 14]`, `min_samples_leaf: [1, 3, 5]` | `max_depth=None, min_samples_leaf=5` | `0.9772` | `0.9809` | `+0.0037` | `+2.044` |
| **Random Forest** | `n_estimators: [100, 200, 300]`, `max_depth: [None, 6, 10]`, `min_samples_leaf: [1, 3]` | `max_depth=None, min_samples_leaf=1, n_estimators=100` | `0.9761` | `0.9763` | `+0.0002` | `+4.699` |

*(Meta-learner intercept: `-4.763`.)*

Exact CV and held-out test comparison from [`model/model_comparison.csv`](model/model_comparison.csv):

| Model | CV Acc | CV Prec | CV Rec | CV F1 | CV ROC-AUC | Train F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Meta-Classifier (Stacking)** *(Selected)* | **0.9789** | `0.9887` | **0.9774** | **0.9829** | **0.9975** | `1.0000` | `0.9813` | `0.9868` | `0.9831` | `0.9849` | **0.9987** | **0.9992** |
| Gradient Boosting (tuned) | `0.9772` | `0.9877` | `0.9755` | `0.9815` | `0.9968` | `0.9999` | **0.9824** | **0.9886** | `0.9831` | **0.9858** | `0.9985` | `0.9990` |
| Decision Tree (tuned) | `0.9763` | `0.9845` | **0.9774** | `0.9809` | `0.9867` | `0.9900` | `0.9813` | `0.9849` | **0.9849** | `0.9849` | `0.9913` | `0.9906` |
| Random Forest (tuned) | `0.9710` | **0.9914** | `0.9619` | `0.9763` | `0.9970` | `1.0000` | `0.9789` | `0.9867` | `0.9793` | `0.9830` | `0.9984` | `0.9989` |

**Why the Stacking Meta-Classifier was selected:** It ranks **#1 on CV F1 (`0.9829`, lowest variance `± 0.0035`)**, **#1 on CV ROC-AUC (`0.9975`)**, and **#1 on both Held-Out Test ROC-AUC (`0.9987`) and PR-AUC (`0.9992`)**, while staying within `0.0009` F1 (a single row out of `854`) of standalone tuned Gradient Boosting on the held-out set. Reload parity for [`model/loan_pipeline.joblib`](model/loan_pipeline.joblib) is verified within `1e-12`.

### Held-Out Diagnostics, Error Analysis & Feature Importance

- **Error Rates (`n = 854`):** `TN = 316`, `FP = 7` (`FPR = 2.17%`), `FN = 9` (`FNR = 1.69%`), `TP = 522`; Rejected F1 = `0.9753`, Approved F1 = `0.9849`, Macro F1 = `0.9801`.
- **False Positive Audit (7 cases):** Split into two clear edge regimes — 3 high-CIBIL (`587–674`), high-leverage (`3.50×–3.78×` annual income) applications, and 4 sub-550 CIBIL (`346–507`) short-term (`2–4` yr) loans where the short-term approval premium crosses the decision boundary.
- **Permutation Importance (Test F1 drop, 10 repeats):** `cibil_score` (`0.3398 ± 0.0091`), `loan_term` (`0.0317 ± 0.0043`), `loan_amount` (`0.0165 ± 0.0040`), `income_annum` (`0.0100 ± 0.0022`), `luxury_assets_value` (`0.0026 ± 0.0013`), with all remaining predictors `<= 0.0000`.

![Two-Stage Tuning and Stacking Process](images/09_tuning_and_stacking_process.png)

| Held-Out Confusion Matrix | Held-Out ROC & Precision-Recall Curves |
| :---: | :---: |
| ![Held-Out Confusion Matrix](images/11_confusion_matrix.png) | ![Held-Out ROC and PR Curves](images/12_roc_pr_curves.png) |

| 2D Decision Boundary (`cibil_score` × `loan_term`) | Permutation Feature Importance (Test F1 Drop) |
| :---: | :---: |
| ![2D Decision Boundary](images/13_decision_boundary_2d.png) | ![Permutation Feature Importance](images/14_feature_importance.png) |

<details>
<summary><strong>View Full Figure Index (All 14 Generated Plots in <code>images/</code>)</strong></summary>

| # | Figure | Description |
| :-: | :--- | :--- |
| 1 | [`01_outlier_boxplots.png`](images/01_outlier_boxplots.png) | 3×3 Tukey IQR boxplots across all 9 numeric features (post-clipping, with outlier counts) |
| 2 | [`02_class_balance_cibil.png`](images/02_class_balance_cibil.png) | Raw class donut (`62.2%` / `37.8%`) and CIBIL histogram/KDE highlighting the `~550` cutoff |
| 3 | [`03_correlation_heatmap.png`](images/03_correlation_heatmap.png) | Lower-triangle Pearson correlation heatmap (wealth collinearity block & `cibil_score` `r = +0.77`) |
| 4 | [`04_loan_term_approval_rate.png`](images/04_loan_term_approval_rate.png) | Approval rate by loan term (2–20 yrs) vs. `62.2%` baseline (2–4 yr short-term premium) |
| 5 | [`05_feature_relevance.png`](images/05_feature_relevance.png) | Side-by-side Mutual Information (nats) and Pearson `r` with `loan_status` across all 11 predictors |
| 6 | [`06_undersampling_split_process.png`](images/06_undersampling_split_process.png) | 80/20 stratified split and training-only 50/50 random undersampling (`-835` Approved rows dropped) |
| 7 | [`07_balanced_cv_folds_process.png`](images/07_balanced_cv_folds_process.png) | Leak-free 5-fold `BalancedStratifiedKFold` schematic (`~2,064` 50/50 train / `683` real-prior val) |
| 8 | [`08_model_comparison_3d.png`](images/08_model_comparison_3d.png) | 3D grouped bar chart comparing all 6 ML families across 5 CV metrics |
| 9 | [`09_tuning_and_stacking_process.png`](images/09_tuning_and_stacking_process.png) | Stage 1 `GridSearchCV` F1 lift and Stage 2 learned `LogisticRegression` meta-learner weights |
| 10 | [`10_meta_comparison_2d.png`](images/10_meta_comparison_2d.png) | Relative performance heatmap of the 3 tuned base models vs. Stacking across 6 held-out metrics |
| 11 | [`11_confusion_matrix.png`](images/11_confusion_matrix.png) | Held-out test confusion matrix (`n = 854`: `TN=316`, `FP=7`, `FN=9`, `TP=522`) |
| 12 | [`12_roc_pr_curves.png`](images/12_roc_pr_curves.png) | Held-out ROC curve (`AUC = 0.9987`) and Precision-Recall curve (`PR-AUC = 0.9992`) |
| 13 | [`13_decision_boundary_2d.png`](images/13_decision_boundary_2d.png) | 2D `P(Approved)` contour over `(cibil_score, loan_term)` with `P = 0.50` line and `7` FPs / `9` FNs |
| 14 | [`14_feature_importance.png`](images/14_feature_importance.png) | Held-out test permutation feature importance (mean F1 drop ± 1 std across 10 repeats) |

</details>

---

## Repository Structure

```text
predict-loan-approval/
├── DE-ML_Final_Project_Document_Loan_Approval.docx  # Full academic project report
├── README.md
├── loan_approval_dataset.csv                        # Raw Kaggle dataset (4,269 × 13)
├── loan_approval_model.ipynb                        # End-to-end EDA, training & evaluation notebook (48 cells)
├── loan_approval_model.py                           # Jupytext-paired percent script (1,624 lines)
├── setup.sh                                         # Idempotent 7-step Linux VM bootstrap script
├── deploy/
│   ├── API_TEST.md                                  # Manual Postman / curl / PowerShell testing guide
│   ├── DEPLOY_GUIDE.md                              # Step-by-step AWS EC2 Free Tier deployment guide
│   ├── app.py                                       # FastAPI 1.3.0 web app, 4-model committee & unified error envelope
│   ├── deploy.sh                                    # 6-step swap, venv, pip, systemd & healthcheck script
│   ├── requirements.txt                             # Pinned production runtime dependencies
│   ├── requirements-dev.txt                         # Production + pytest / httpx test dependencies
│   ├── test_api_errors.py                           # Automated pytest error & contract test suite (22 cases)
│   ├── test_webapp.py                               # Automated pytest web app, committee & rate-limit suite
│   ├── static/                                      # Warm Magazine Cream editorial web UI (HTML, CSS, JS)
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── app.js
│   └── postman/
│       ├── loan_approval_fastapi.postman_collection.json  # 42-request Postman v2.1 test suite
│       ├── local.postman_environment.json                 # Localhost environment (127.0.0.1:8000)
│       └── ec2.postman_environment.json                   # EC2 environment template
├── images/                                          # 14 publication-quality 150 DPI figures (01..14)
└── model/
    ├── cv_results.csv                               # 5-fold BalancedStratifiedKFold benchmark (7 models)
    ├── decision_tree_pipeline.joblib                # Tuned Decision Tree base pipeline (10.7 KB)
    ├── feature_order.json                           # Canonical 11-feature input ordering
    ├── gradient_boosting_pipeline.joblib            # Tuned Gradient Boosting base pipeline (460.1 KB)
    ├── loan_pipeline.joblib                         # Production Stacking Meta-Classifier (1,916.2 KB)
    ├── metrics.json                                 # Held-out test metrics & strategy metadata
    ├── model_comparison.csv                         # Tuned base models vs. Stacking CV & test metrics
    └── random_forest_pipeline.joblib                # Tuned Random Forest base pipeline (1,449.9 KB)
```

---

## Quick Start

### Python Version Requirement (`3.11` – `3.13`)

**Python 3.11, 3.12, or 3.13** is required:

- Pinned `numpy==2.4.6` and `scipy==1.16.3` require Python `>= 3.11`.
- Pinned `pandas==2.2.3` and `scikit-learn==1.6.1` (matching the serialized `.joblib` pipelines) do not have prebuilt wheels for Python `3.14+`.

### 1. Run the FastAPI Service Locally

```bash
git clone https://github.com/poVvisal/predict-loan-approval.git
cd predict-loan-approval/deploy

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

On startup, `deploy/app.py` automatically resolves `../model/loan_pipeline.joblib` (plus the 3 base tree pipelines for live committee scoring, unless `MODEL_DIR` is explicitly set) and executes a warmup `predict_proba` call.

- **Interactive Web App UI:** `http://127.0.0.1:8000/` (editorial live predictor with INR/USD toggle, 8 presets, 4-model committee breakdown, and live API inspector)
- **Interactive Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

### 2. Reproduce Model Training & Artifacts

Running the training workflow regenerates all 14 figures in `images/` and all 8 files in `model/`:

```bash
# Option A — Jupyter Notebook (interactive)
jupyter notebook loan_approval_model.ipynb    # or: jupyter lab loan_approval_model.ipynb

# Option B — Headless notebook execution
jupyter nbconvert --to notebook --execute --inplace loan_approval_model.ipynb

# Option C — Jupytext percent script (requires ipython & matplotlib)
MPLBACKEND=Agg ipython loan_approval_model.py
```

To train against a dataset at a custom path instead of `./loan_approval_dataset.csv`:

```bash
LOAN_CSV=/path/to/loan_approval_dataset.csv MPLBACKEND=Agg ipython loan_approval_model.py
```

*(To keep the notebook and script synced after edits: `jupytext --sync loan_approval_model.ipynb`.)*

---

## API Reference

The service (`Loan Approval Prediction API`, version `1.3.0` in [`deploy/app.py`](deploy/app.py)) serves both the interactive web app UI and a stateless REST API requiring no authentication, running synchronous scoring endpoints in Starlette's threadpool. See [`deploy/API_TEST.md`](deploy/API_TEST.md) for a full set of manual `curl`, PowerShell, and Postman test cases.

### Endpoints

| Method | Path | Tag | Purpose | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | Web UI | Warm Magazine Cream editorial web app (`deploy/static/index.html`, falls back to `/docs`) | `200`, `307` |
| `GET` | `/health` | `System` | Liveness & model-readiness check (reports all loaded pipelines) | `200`, `503` |
| `GET` | `/model-info` | `System` | Model name, `0.5` threshold, 11-feature order, held-out metrics | `200`, `503` |
| `GET` | `/api/config` | `Web App` | INR/USD rate, dataset stats, realistic feature ranges, and 8 verified scenario presets | `200`, `503` |
| `POST` | `/predict` | `Inference` | Score a single `LoanApplication` with the Stacking Meta-Classifier | `200`, `413`, `415`, `422`, `429`, `500`, `503` |
| `POST` | `/predict/committee` | `Inference` | Score across Stacking + all 3 base tree models with consensus tally and feature drivers | `200`, `413`, `415`, `422`, `429`, `500`, `503` |
| `POST` | `/predict/batch` | `Inference` | Score `1` to `200` applications in a single vectorized call | `200`, `413`, `415`, `422`, `429`, `500`, `503` |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Docs | Built-in Swagger UI, ReDoc, and OpenAPI schema | `200` |

### Input Validation & Confidence Bands

- **Strict Pydantic v2 Contract (`LoanApplication` / `BatchLoanRequest`):** `extra="forbid"` rejects unknown or misspelled keys (`422`); `allow_inf_nan=False` rejects `NaN` / `Infinity` (`422`); leading/trailing whitespace is trimmed on `education` and `self_employed`; optional asset fields accept `null` and are median-imputed inside the pipeline.
- **Decision Rule & Confidence Bands (`DECISION_THRESHOLD = 0.50`, `margin = |prob - 0.50|`):**
  - `prediction`: `"Approved"` if `approval_probability >= 0.50`, else `"Rejected"`.
  - `confidence_band`: `"High Confidence"` (`margin >= 0.35`, i.e., `>= 0.85` or `<= 0.15`), `"Moderate Confidence"` (`margin >= 0.15`), or `"Borderline"` (`margin < 0.15`).
- **Degraded Startup Mode:** If model artifacts fail to load at startup, the server stays online and returns `503 model_unavailable` on `/health`, `/model-info`, `/predict`, and `/predict/batch`.

### Example Requests & Responses

#### `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "Meta-Classifier (Stacking: Decision Tree + Gradient Boosting + Random Forest -> LogReg)",
  "training_strategy": "random_undersampling_50_50"
}
```

#### `POST /predict`

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000
  }'
```

```json
{
  "prediction": "Approved",
  "approval_probability": 0.9928,
  "confidence_band": "High Confidence",
  "threshold": 0.5,
  "model_name": "Meta-Classifier (Stacking: Decision Tree + Gradient Boosting + Random Forest -> LogReg)",
  "inference_ms": 12.4
}
```

#### `POST /predict/batch`

```bash
curl -s -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "applications": [
      {
        "no_of_dependents": 2, "education": "Graduate", "self_employed": "No",
        "income_annum": 9600000, "loan_amount": 29900000, "loan_term": 12,
        "cibil_score": 778, "residential_assets_value": 2400000,
        "commercial_assets_value": 17600000, "luxury_assets_value": 22700000,
        "bank_asset_value": 8000000
      },
      {
        "no_of_dependents": 3, "education": "Not Graduate", "self_employed": "Yes",
        "income_annum": 4100000, "loan_amount": 16200000, "loan_term": 14,
        "cibil_score": 420, "residential_assets_value": 1200000,
        "commercial_assets_value": 500000, "luxury_assets_value": 4500000,
        "bank_asset_value": 900000
      }
    ]
  }'
```

Returns `{ "count": 2, "approved_count": 1, "rejected_count": 1, "threshold": 0.5, "model_name": "...", "inference_ms": ..., "results": [...] }`.

### Unified Error Envelope (`ErrorResponse`)

Every non-2xx response uses a single JSON envelope and echoes/assigns an `X-Request-ID` header (up to 64 chars, default 12-char UUID hex) for log correlation:

```json
{
  "error": "validation_error",
  "message": "Invalid input in 1 field(s): cibil_score",
  "status_code": 422,
  "path": "/predict",
  "request_id": "3f9c1a2b7d4e",
  "detail": [
    {
      "loc": ["body", "cibil_score"],
      "msg": "Input should be less than or equal to 900",
      "type": "less_than_equal",
      "input": 950
    }
  ]
}
```

| HTTP Status | `error` Code | Trigger |
| :---: | :--- | :--- |
| `404` | `not_found` | Unknown route |
| `405` | `method_not_allowed` | Disallowed HTTP method (includes `Allow` header) |
| `413` | `payload_too_large` | `Content-Length` exceeds `MAX_BODY_BYTES` (default `1048576` / 1 MiB) |
| `415` | `unsupported_media_type` | `POST /predict*` with non-`application/json` (or `*+json`) `Content-Type` |
| `422` | `malformed_json` | Request body is not valid JSON |
| `422` | `validation_error` | Missing/unknown fields, wrong types, out-of-range values, `NaN`/`Infinity`, or batch size outside `1–200` |
| `429` | `rate_limit_exceeded` | Per-IP sliding-window limit exceeded on `POST /predict*` (includes `Retry-After` header) |
| `500` | `inference_failed` | Pipeline raised during scoring or returned non-finite probabilities |
| `500` | `internal_error` | Unexpected server error (stack trace never leaked to clients) |
| `503` | `model_unavailable` | Model artifacts failed to load at startup (degraded mode) |

---

## Testing and Postman Suite

### Automated `pytest` Suite

[`deploy/test_api_errors.py`](deploy/test_api_errors.py) runs **19 test functions (22 parametrized cases)** covering happy paths, `422` validation/malformed JSON/`NaN`/`Infinity`/unknown-field/batch-limit cases, `404`/`405`/`413`/`415` guards, `X-Request-ID` propagation, and monkeypatched `500`/`503` failures. [`deploy/test_webapp.py`](deploy/test_webapp.py) verifies the editorial web UI (`GET /`, `/static/*`), `/api/config`, 4-model `/predict/committee` voting (including split votes and null-asset imputation), and `429` rate-limiting in the unified error envelope:

```bash
cd deploy
pip install -r requirements-dev.txt
pytest -v test_api_errors.py test_webapp.py
```

### Postman v2.1 Collection (42 Automated Requests)

Import the files under [`deploy/postman/`](deploy/postman/) directly into Postman:

- [`deploy/postman/loan_approval_fastapi.postman_collection.json`](deploy/postman/loan_approval_fastapi.postman_collection.json) — **42 requests** with `pm.test` assertions and a collection-level error-envelope check across 5 folders:
  1. System, Metadata & Docs (6 requests)
  2. Single Prediction Outcomes & Confidence Bands (6 requests)
  3. Edge Cases & Boundaries / Null Imputation (5 requests)
  4. Batch Scoring `1–200` (4 requests)
  5. Validation & Error Scenarios `413`/`415`/`422`/`404`/`405` (21 requests)
- [`deploy/postman/local.postman_environment.json`](deploy/postman/local.postman_environment.json) — `base_url = http://127.0.0.1:8000`
- [`deploy/postman/ec2.postman_environment.json`](deploy/postman/ec2.postman_environment.json) — `base_url = http://CHANGE_ME_EC2_PUBLIC_IP:8000`

---

## Deployment

The service is designed for a lightweight **AWS EC2 Free Tier** Ubuntu/Debian VM (`t2.micro` or `t3.micro` with Credit Specification set to `Standard`, 1 GiB RAM, 8–12 GiB `gp3` EBS, Security Group inbound TCP `22` and `8000`), running **FastAPI + Uvicorn (`--workers 1`, ~250 MB RAM) + systemd (`loan-api.service`)** directly on the host — completely stateless with no external runtime dependencies.

See [`deploy/DEPLOY_GUIDE.md`](deploy/DEPLOY_GUIDE.md) for the full EC2 launch checklist and troubleshooting notes.

### Option A — One-Liner Bootstrap on a Fresh Ubuntu/Debian VM

Run as your normal user (**not** with `sudo`; [`setup.sh`](setup.sh) calls `sudo` internally):

```bash
curl -fsSL https://raw.githubusercontent.com/poVvisal/predict-loan-approval/main/setup.sh | bash
```

### Option B — From an Existing Clone

```bash
git clone https://github.com/poVvisal/predict-loan-approval.git
cd predict-loan-approval
bash setup.sh
```

### What `setup.sh` and `deploy/deploy.sh` Automate

- **[`setup.sh`](setup.sh) (7 idempotent steps):** Verifies `apt-get`, `systemd`, and `sudo`; installs `git`/`curl`/`python3-venv`; clones or fast-forward pulls the repo; verifies system Python is `3.11–3.13` (auto-provisioning Python `3.12` via `uv` if incompatible); opens `${PORT}/tcp` in `ufw` when active; and delegates service setup to `deploy/deploy.sh`.
- **[`deploy/deploy.sh`](deploy/deploy.sh) (6 idempotent steps):** Resolves `loan_pipeline.joblib`; creates a persistent 1 GB `/swapfile` on instances with `< 1500 MB` RAM to prevent `pip` OOM; installs pinned packages from `deploy/requirements.txt` into `deploy/.venv` (`--no-cache-dir`); writes and enables `/etc/systemd/system/loan-api.service` (`--workers 1`); verifies `http://127.0.0.1:${PORT}/health`; and prints the public URL via AWS IMDSv2.

### Service Operations (`systemd`)

```bash
sudo systemctl status loan-api --no-pager   # Check service state
sudo journalctl -u loan-api -f              # Stream live application logs
sudo systemctl restart loan-api             # Restart after config or model updates
bash ~/predict-loan-approval/setup.sh       # Pull latest main & redeploy cleanly
```

---

## Environment Variables Reference

| Variable | Used By | Default | Description |
| :--- | :--- | :--- | :--- |
| `MODEL_DIR` | `deploy/app.py`, `loan-api.service` | Auto-resolved (`./model` → `../model`) | Explicit directory containing `loan_pipeline.joblib`, `feature_order.json`, and `metrics.json` (honored strictly with no fallback when set) |
| `MAX_BODY_BYTES` | `deploy/app.py` | `1048576` (1 MiB) | Maximum allowed `Content-Length` for `POST /predict*` before returning `413 payload_too_large` |
| `RATE_LIMIT_MAX_REQUESTS` | `deploy/app.py` | `60` | Maximum `POST /predict*` requests per IP within `RATE_LIMIT_WINDOW_SECONDS` before returning `429` |
| `RATE_LIMIT_WINDOW_SECONDS` | `deploy/app.py` | `60` | Sliding-window duration in seconds for per-IP rate limiting on `POST /predict*` |
| `LOAN_CSV` | `loan_approval_model.ipynb`, `loan_approval_model.py` | `./loan_approval_dataset.csv` | Optional override path to the training CSV (falls back to `kagglehub` if neither exists) |
| `REPO_URL` | `setup.sh` | `https://github.com/poVvisal/predict-loan-approval.git` | Git repository URL to clone during one-liner VM bootstrap |
| `BRANCH` | `setup.sh` | `main` | Git branch to clone and pull during bootstrap/redeploy |
| `INSTALL_DIR` | `setup.sh` | `$HOME/predict-loan-approval` | Target clone directory when invoked via `curl \| bash` |
| `PORT` | `setup.sh`, `deploy/deploy.sh` | `8000` | TCP port bound by Uvicorn (`0.0.0.0:${PORT}`) and opened in `ufw` if active |
