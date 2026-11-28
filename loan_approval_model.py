# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Loan Approval Prediction: Data Engineering, EDA & Machine Learning
#
# **CLD 375: Cloud Machine Learning Foundation and Data Engineering** · Fall 2026  
# **Author:** Visal · **Last updated:** November 28, 2026
#
# ---
#
# ## Table of Contents
#
# - [Executive Summary & Environment Setup](#executive-summary--environment-setup)
# - [Part 1: Dataset Selection, EDA & Data Preprocessing](#part-1-dataset-selection-eda--data-preprocessing)
#   - [1.1 Problem Statement & Dataset Selection Rationale](#11-problem-statement--dataset-selection-rationale)
#   - [1.2 Data Audit, Missing-Value Check & Deterministic Cleaning](#12-data-audit-missing-value-check--deterministic-cleaning)
#   - [1.3 Outlier Audit (Tukey IQR Rule)](#13-outlier-audit-tukey-iqr-rule)
#   - [1.4 Exploratory Data Analysis (EDA)](#14-exploratory-data-analysis-eda)
#   - [1.5 Stratified Split, 50/50 Random Undersampling & Preprocessing Pipeline](#15-stratified-split-5050-random-undersampling--preprocessing-pipeline)
# - [Part 2: Model Selection, Training & Evaluation](#part-2-model-selection-training--evaluation)
#   - [2.1 Model Selection & Leak-Free 5-Fold Balanced Cross-Validation](#21-model-selection--leak-free-5-fold-balanced-cross-validation)
#   - [2.2 Hyperparameter Tuning (`GridSearchCV`)](#22-hyperparameter-tuning-gridsearchcv)
#   - [2.3 Stacking Meta-Classifier & Inference Walkthrough](#23-stacking-meta-classifier--inference-walkthrough)
#   - [2.4 Tuned Base Models vs. Stacking Ensemble](#24-tuned-base-models-vs-stacking-ensemble)
#   - [2.5 Held-Out Test Evaluation (Confusion Matrix, ROC & PR Curves)](#25-held-out-test-evaluation-confusion-matrix-roc--pr-curves)
#   - [2.6 Error Analysis & 2D Decision Boundary](#26-error-analysis--2d-decision-boundary)
#   - [2.7 Permutation Feature Importance & Final Conclusions](#27-permutation-feature-importance--final-conclusions)
#   - [2.8 Export Trained Models & Evaluation Artifacts](#28-export-trained-models--evaluation-artifacts)
#
# ---
#
# ## Executive Summary & Environment Setup
#
# - **Dataset & Preprocessing (Part 1):** `loan_approval_dataset.csv` (`4,269` retail loan applications, `11` predictive features after dropping `loan_id`) undergoes whitespace normalization, completeness/duplicate auditing (`0` missing values, `0` duplicates), domain clipping (`28` negative residential asset records floored to `0`), IQR outlier verification, and EDA. After a stratified 80/20 split (`3,415` train / `854` untouched real-prior test), **50/50 random undersampling** is applied strictly to training data (`2,580` real training rows: `1,290` Approved / `1,290` Rejected), combined with a leak-free `ColumnTransformer` (defensive imputation, binary one-hot encoding, standard scaling).
# - **Modeling & Evaluation (Part 2):** Six diverse classifier families are benchmarked against a stratified 50/50 baseline under leak-free 5-fold `BalancedStratifiedKFold` cross-validation (50/50 training folds, untouched 62.2/37.8 validation folds). The top three tree-based models (`Decision Tree`, `Gradient Boosting`, `Random Forest`) are tuned via `GridSearchCV` targeting F1, refitted strictly on 50/50 data, and combined through a **Stacking Meta-Classifier** (`LogisticRegression` level-1 meta-learner).
# - **Headline Held-Out Performance (`n = 854`, untouched real prior):** The stacking ensemble wins 5-fold CV (`0.9829 ± 0.0035` F1, `0.9975 ± 0.0013` ROC-AUC) and achieves **98.13% accuracy**, **0.9868 precision**, **0.9831 recall**, **0.9849 F1**, **0.9987 ROC-AUC**, and **0.9992 PR-AUC** (`7` false positives, `9` false negatives; balanced `FPR = 2.17%` vs. `FNR = 1.69%`).
#
# ### Configuration & Environment Setup
# All constants, plotting theme settings, table styling helpers, and dataset resolution live in this cell for full reproducibility. The loader prefers the local `loan_approval_dataset.csv` alongside the notebook (or via `LOAN_CSV`) and falls back to `kagglehub` (`architsharma01/loan-approval-prediction-dataset`) when running in Google Colab.

# %%
from pathlib import Path
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import seaborn as sns
import sklearn

from IPython.display import display

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Suppress FutureWarning deprecation notices while keeping convergence and pipeline warnings visible
warnings.filterwarnings("ignore", category=FutureWarning)

# Visual theme and consistent color palette
PALETTE_PRIMARY  = "#2563eb"
PALETTE_APPROVED = "#10b981"
PALETTE_REJECTED = "#ef4444"
PALETTE_ACCENT   = "#7c3aed"
PALETTE_AMBER    = "#f59e0b"
PALETTE_TEAL     = "#06b6d4"
PALETTE_SLATE    = "#334155"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1",
    "axes.titlepad": 12,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "semibold",
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def style_table(
    frame: pd.DataFrame,
    caption: str | None = None,
    precision: int = 4,
    gradient_cols: list[str] | None = None,
    cmap: str = "Blues",
):
    """Format a DataFrame with consistent typography and optional column shading."""
    styler = frame.style.format(precision=precision, na_rep="-")
    if caption:
        styler = styler.set_caption(caption)
    styler = styler.set_table_styles([
        {"selector": "caption", "props": [
            ("font-size", "13px"), ("font-weight", "700"),
            ("text-align", "left"), ("padding", "6px 0 8px 0"),
            ("color", "#60a5fa"),
        ]},
        {"selector": "th.col_heading", "props": [
            ("background-color", "#1e293b"), ("color", "#f8fafc"),
            ("font-weight", "600"), ("padding", "8px 10px"),
            ("border-bottom", "2px solid #3b82f6"), ("text-align", "left"),
        ]},
        {"selector": "th.row_heading", "props": [
            ("font-weight", "600"), ("padding", "6px 10px"),
            ("border-bottom", "1px solid rgba(148, 163, 184, 0.25)"),
        ]},
        {"selector": "td", "props": [
            ("padding", "6px 10px"),
            ("border-bottom", "1px solid rgba(148, 163, 184, 0.20)"),
        ]},
        {"selector": "tbody tr:nth-child(even)", "props": [
            ("background-color", "rgba(148, 163, 184, 0.08)"),
        ]},
        {"selector": "tbody tr:hover", "props": [
            ("background-color", "rgba(59, 130, 246, 0.14)"),
        ]},
    ])
    if gradient_cols:
        valid_cols = [
            c for c in gradient_cols
            if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])
        ]
        if valid_cols:
            styler = styler.background_gradient(subset=valid_cols, cmap=cmap)
    return styler


def style_3d_axis(ax, elev: float = 22, azim: float = 132):
    """Apply consistent viewing angle, panes, and gridlines to 3D axes."""
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.96, 0.97, 0.99, 0.85))
        axis.pane.set_edgecolor("#cbd5e1")
        axis._axinfo["grid"]["color"] = (0.80, 0.84, 0.90, 0.65)
        axis._axinfo["grid"]["linestyle"] = "--"
    ax.tick_params(labelsize=8.5, pad=3)


# Experiment configuration
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5
CSV_NAME     = "loan_approval_dataset.csv"

DATA_DIR  = Path(".").resolve()
IMAGE_DIR = DATA_DIR / "images"
MODEL_DIR = DATA_DIR / "model"
IMAGE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


def resolve_dataset_path() -> Path:
    """Prefer local CSV alongside the notebook (or LOAN_CSV env var), else fetch via KaggleHub."""
    env_csv = os.environ.get("LOAN_CSV")
    for candidate in filter(None, [Path(env_csv) if env_csv else None, DATA_DIR / CSV_NAME, Path(CSV_NAME)]):
        if candidate.is_file():
            return candidate.resolve()
    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download("architsharma01/loan-approval-prediction-dataset"))
    return (
        dataset_dir / CSV_NAME
        if (dataset_dir / CSV_NAME).exists()
        else next(dataset_dir.glob("*.csv"))
    )


DATA_PATH = resolve_dataset_path()
print(f"Data path : {DATA_PATH}")
print(f"Image dir : {IMAGE_DIR}")
print(f"Model dir : {MODEL_DIR}")
print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

# %% [markdown]
# ---
#
# # Part 1: Dataset Selection, EDA & Data Preprocessing
#
# ## 1.1 Problem Statement & Dataset Selection Rationale
#
# ### Problem Statement
# Retail banks evaluate thousands of loan applications and require fast, consistent underwriting decisions. Classification errors carry asymmetric financial costs: a **false positive** (approving an applicant who should have been rejected) exposes the bank to direct credit default loss, whereas a **false negative** (rejecting a qualified applicant) causes lost interest revenue and customer attrition. This project develops a supervised binary classifier predicting **Approved (`1`) vs. Rejected (`0`)** from applicant demographics, annual income, loan terms, credit bureau score, and collateral assets.
#
# ### Dataset Selection Rationale
# `loan_approval_dataset.csv` (Kaggle, `4,269` applications, `12` columns + binary target) is well-suited for retail credit-risk modeling because it covers every core underwriting dimension: credit history (`cibil_score`), repayment capacity (`income_annum`, `loan_amount`, `loan_term`), household obligations (`no_of_dependents`), applicant profile (`education`, `self_employed`), and four collateral asset categories (`residential`, `commercial`, `luxury`, and `bank` assets). It also presents realistic data-engineering challenges: messy string whitespace, impossible negative asset valuations, six-order-of-magnitude feature scale disparities, multicollinearity among wealth indicators, and a `62.2% / 37.8%` class imbalance that must be addressed cleanly without data leakage.
#
# ## 1.2 Data Audit, Missing-Value Check & Deterministic Cleaning
#
# All raw-data inspection and deterministic cleaning operations execute *before* partitioning the dataset so every record conforms to a valid domain schema:
#
# 1. **Whitespace normalization:** Strip leading/trailing whitespace from column headers and categorical strings (e.g., `" Graduate"` → `"Graduate"`, `" Approved"` → `"Approved"`).
# 2. **Completeness and duplicate audit:** Verify missing values across all columns and confirm zero duplicate applicant profiles (excluding `loan_id`) that could leak across train/test splits.
# 3. **Domain range enforcement:** Collateral asset valuations cannot be negative; any entries `< 0` are floored at `0`.
# 4. **Identifier removal and binary target encoding:** Drop `loan_id` (a sequential index with no predictive meaning) and map `loan_status` (`Approved` → `1`, `Rejected` → `0`).

# %%
df = pd.read_csv(DATA_PATH)
print("Loaded:", DATA_PATH.name, "| raw shape:", df.shape)
display(style_table(df.head(), caption="Raw Dataset Preview (First 5 Applications)", precision=0))

# %%
# Strip whitespace from column names and categorical string columns
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

column_details = pd.DataFrame([
    ("loan_id",                  "Identifier",  "Unique application number (row index, dropped before modeling)"),
    ("no_of_dependents",         "Numeric",     "Number of people financially dependent on the applicant"),
    ("education",                "Categorical", "Applicant education: Graduate / Not Graduate"),
    ("self_employed",            "Categorical", "Is the applicant self-employed: Yes / No"),
    ("income_annum",             "Numeric",     "Applicant annual income"),
    ("loan_amount",              "Numeric",     "Loan amount requested"),
    ("loan_term",                "Numeric",     "Loan duration in years (2–20 in this dataset)"),
    ("cibil_score",              "Numeric",     "Credit score, valid range 300–900 (higher is better)"),
    ("residential_assets_value", "Numeric",     "Value of residential property owned"),
    ("commercial_assets_value",  "Numeric",     "Value of commercial property owned"),
    ("luxury_assets_value",      "Numeric",     "Value of luxury assets owned"),
    ("bank_asset_value",         "Numeric",     "Value of bank assets / savings"),
    ("loan_status",              "Target",      "Outcome: Approved / Rejected"),
], columns=["Column", "Type", "Meaning"]).set_index("Column")
column_details["Pandas dtype"]  = df.dtypes.astype(str)
column_details["Missing"]       = df.isna().sum()
column_details["Unique values"] = df.nunique()
column_details["Example"]       = df.iloc[0]
display(style_table(column_details, caption="Dataset Schema & Completeness Audit", precision=0))

# %%
# Audit missing values, duplicate profiles, category levels, and negative numeric values
print("Total missing values             :", int(df.isna().sum().sum()))
print("Duplicate rows (ignoring loan_id):", int(df.drop(columns="loan_id").duplicated().sum()))

print("\nCleaned category values:")
for c in ["education", "self_employed", "loan_status"]:
    print(f"  {c}: {df[c].unique().tolist()}")

num_cols_all = df.select_dtypes(include="number").columns.drop("loan_id")
neg = (df[num_cols_all] < 0).sum()
print("\nNegative values per numeric column:")
print(neg[neg > 0].to_string() if (neg > 0).any() else "  None")
print("Smallest residential_assets_value (before clipping):", df["residential_assets_value"].min())

# Deterministic cleaning: clip impossible negative assets, drop ID, encode target
asset_cols = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
df[asset_cols] = df[asset_cols].clip(lower=0)
df = df.drop(columns=["loan_id"])
df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
assert df["loan_status"].notna().all(), "Unexpected values found in loan_status"
print("\nCleaned shape:", df.shape)

# %%
display(style_table(
    df.describe().T.round(1),
    caption="Summary Statistics After Deterministic Cleaning",
    precision=1,
))

# %% [markdown]
# **Data Audit Findings:**
# - **Completeness & Uniqueness:** All **4,269 applications** are complete with **0 missing values** and **0 duplicate profiles**, eliminating any risk of identical applicants appearing in both training and test partitions.
# - **Domain Violation Repaired:** Exactly **28 records** (`0.66%`) contained impossible negative `residential_assets_value` values down to `-100,000`. Flooring all four collateral asset columns at `0` fixes these recording errors without discarding valid applicants.
# - **Scale Disparity:** Numeric predictors span six orders of magnitude—from `no_of_dependents` (`0–5`) and `loan_term` (`2–20` years) up to `loan_amount` (max `39.50M`) and `luxury_assets_value` (max `39.20M`)—directly motivating `StandardScaler` inside our preprocessing pipeline in Section 1.5.
#
# ## 1.3 Outlier Audit (Tukey IQR Rule)
#
# To audit numeric tails systematically, we apply the **Interquartile Range (IQR) rule** where $Q_1$ and $Q_3$ denote the 25th and 75th percentiles:
#
# $$\text{IQR} = Q_3 - Q_1, \qquad \text{Lower Fence} = Q_1 - 1.5 \times \text{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \times \text{IQR}$$
#
# Flagged observations are inspected statistically and visually to distinguish genuine affluent borrowers from corrupted records.

# %%
num_check = ["no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score"] + asset_cols

rows = []
for c in num_check:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    rows.append({
        "feature": c,
        "lower fence": lo,
        "upper fence": hi,
        "min": df[c].min(),
        "max": df[c].max(),
        "outliers": n_out,
        "% of rows": round(100 * n_out / len(df), 2),
    })
iqr_df = pd.DataFrame(rows).set_index("feature")
display(style_table(
    iqr_df,
    caption="IQR Outlier Audit Across Numeric Features",
    precision=2,
    gradient_cols=["% of rows"],
    cmap="Oranges",
))

print("CIBIL score range:", df["cibil_score"].min(), "-", df["cibil_score"].max(), "(valid range: 300–900)")
print("loan_term values :", sorted(int(v) for v in df["loan_term"].unique()))
print("dependents values:", sorted(int(v) for v in df["no_of_dependents"].unique()))

# %%
fig, axes = plt.subplots(3, 3, figsize=(15, 10))
box_colors = sns.color_palette("crest", n_colors=len(num_check))
for ax, c, col in zip(axes.ravel(), num_check, box_colors):
    sns.boxplot(
        y=df[c], ax=ax, color=col, width=0.45,
        flierprops=dict(marker="o", markerfacecolor=PALETTE_REJECTED, markeredgecolor="white", markersize=4.5, alpha=0.75),
        medianprops=dict(color="#0f172a", linewidth=2),
        boxprops=dict(alpha=0.85, edgecolor="#1e293b", linewidth=1.1),
    )
    n_out = int(iqr_df.loc[c, "outliers"])
    ax.set_title(f"{c} (outliers: {n_out})", fontsize=10)
    ax.set_ylabel("")
plt.suptitle("Numeric Feature Distributions and Outlier Audit", y=1.01, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "01_outlier_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Outlier Decision (Retain All Genuine Extremes):**
# - Only three right-skewed asset columns have upper-tail flags, each representing a small fraction of rows: `residential_assets_value` (**52 rows, 1.22%**), `commercial_assets_value` (**37 rows, 0.87%**), and `bank_asset_value` (**5 rows, 0.12%**).
# - Every bounded domain feature lies strictly inside expected bounds: `cibil_score` (`300–900`), `loan_term` (even 2-year steps from `2` to `20`), and `no_of_dependents` (`0–5`).
# - **Domain Rationale:** Right-skewed asset tails represent legitimate high-net-worth borrowers rather than sensor/entry corruption. Retaining them preserves underwriting fidelity for affluent applicants while tree ensembles naturally partition extreme values.
#
# ## 1.4 Exploratory Data Analysis (EDA)
#
# Four analytical questions guide our preprocessing and model-family choices:
# 1. How imbalanced is the raw target class (`Approved` vs. `Rejected`), and how sharply does `cibil_score` separate outcomes?
# 2. What correlation and multicollinearity structure exists among numeric predictors?
# 3. Do categorical features (`education`, `self_employed`) and `loan_term` meaningfully shift approval rates?
# 4. Which predictors carry linear vs. non-linear signal, and should all 11 features be retained?
#
# ### Class Imbalance & Credit Score Regime Shift

# %%
status_name = df["loan_status"].map({1: "Approved", 0: "Rejected"})
counts = status_name.value_counts().reindex(["Approved", "Rejected"])

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))

wedges, texts, autotexts = ax[0].pie(
    counts.values,
    labels=counts.index,
    colors=[PALETTE_APPROVED, PALETTE_REJECTED],
    startangle=90,
    explode=(0.04, 0),
    autopct=lambda p: f"{p:.1f}%\n({int(round(p * len(df) / 100)):,})",
    pctdistance=0.72,
    wedgeprops=dict(width=0.56, edgecolor="white", linewidth=2.2),
    textprops=dict(fontsize=10, fontweight="bold"),
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(9.5)
ax[0].axis("equal")
ax[0].set_title("Raw Target Class Distribution")

sns.histplot(
    data=df.assign(Status=status_name), x="cibil_score", hue="Status",
    bins=30, kde=True, alpha=0.55, edgecolor="white", linewidth=0.5,
    palette={"Approved": PALETTE_APPROVED, "Rejected": PALETTE_REJECTED},
    ax=ax[1],
)
ax[1].axvline(550, color=PALETTE_SLATE, linestyle="--", linewidth=1.4, label="Visual split (~550)")
ax[1].set_title("CIBIL Score Distribution by Loan Outcome")
ax[1].set_xlabel("CIBIL Score")
ax[1].set_ylabel("Applications")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "02_class_balance_cibil.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Findings (Class Imbalance & Credit Threshold):**
# - **Raw Class Imbalance (`62.2% / 37.8%`):** Of `4,269` applications, **2,656 (62.2%)** are `Approved` and **1,613 (37.8%)** are `Rejected`. Training directly on this skew biases classifiers toward over-approving borderline applicants; we therefore balance training folds to **50/50** in Section 1.5 while keeping validation and test evaluation at the true `62.2% / 37.8%` prior.
# - **Sharp Non-Linear Credit Cutoff (`cibil_score ≈ 550`):** Applicants with `cibil_score >= 550` ($n = 2,484$) achieve a **99.5% approval rate**, whereas applicants below `550` ($n = 1,785$) are approved only **10.4%** of the time. This step-function boundary strongly favors tree-based models over purely linear classifiers.
#
# ### Correlation & Multicollinearity Structure
#
# The **Pearson correlation coefficient** $r \in [-1, 1]$ measures linear association between pairs of numeric variables:
#
# $$r_{X, Y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}$$

# %%
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(9.5, 7.5))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 8.5, "weight": "semibold"},
    cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
    linewidths=0.8, linecolor="white", cbar_kws={"shrink": 0.82, "label": "Pearson r"},
)
plt.title("Numeric Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Findings (Correlation & Multicollinearity):**
# - **Linear Target Signal:** Only `cibil_score` ($r = +0.77$) and `loan_term` ($r = -0.11$) display notable univariate linear correlation with `loan_status`; income and asset variables show near-zero standalone linear correlation ($|r| \le 0.02$).
# - **Wealth Collinearity Block:** `income_annum` correlates tightly with `luxury_assets_value` ($r = 0.93$), `loan_amount` ($r = 0.93$), and `bank_asset_value` ($r = 0.85$), reflecting realistic lending economics where higher earners borrow more and hold proportionally larger assets. Tree ensembles and L2-regularized learners handle this collinearity robustly while extracting joint affordability ratios (`loan_amount / income_annum`).
#
# ### Categorical Parity & Loan Term Effect

# %%
term_rate    = df.groupby("loan_term")["loan_status"].mean()
overall_rate = df["loan_status"].mean()

cat_summary = pd.concat([
    df.groupby("education")["loan_status"].agg(Applications="count", Approval_Rate="mean")
      .assign(Feature="education").reset_index().rename(columns={"education": "Group"}),
    df.groupby("self_employed")["loan_status"].agg(Applications="count", Approval_Rate="mean")
      .assign(Feature="self_employed").reset_index().rename(columns={"self_employed": "Group"}),
], ignore_index=True)[["Feature", "Group", "Applications", "Approval_Rate"]].set_index(["Feature", "Group"])
display(style_table(
    cat_summary,
    caption="Approval Rate by Categorical Features",
    precision=4,
    gradient_cols=["Approval_Rate"],
    cmap="Greens",
))

# %%
x_pos = np.arange(len(term_rate))
bar_colors = [PALETTE_APPROVED if v >= overall_rate else PALETTE_PRIMARY for v in term_rate.values]

fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.bar(x_pos, term_rate.values, color=bar_colors, width=0.62, alpha=0.88, edgecolor="white", linewidth=1)
ax.plot(x_pos, term_rate.values, color=PALETTE_SLATE, marker="o", linewidth=1.6, markersize=5, zorder=4)
ax.fill_between(
    x_pos, overall_rate, term_rate.values,
    where=(term_rate.values >= overall_rate), interpolate=True,
    color=PALETTE_APPROVED, alpha=0.16, label="Above baseline",
)
ax.fill_between(
    x_pos, overall_rate, term_rate.values,
    where=(term_rate.values < overall_rate), interpolate=True,
    color=PALETTE_REJECTED, alpha=0.14, label="Below baseline",
)
ax.axhline(
    overall_rate, color=PALETTE_REJECTED, linestyle="--", linewidth=1.8,
    label=f"Overall baseline ({overall_rate:.1%})",
)
for xi, v in zip(x_pos, term_rate.values):
    ax.text(xi, v + 0.018, f"{v:.1%}", ha="center", va="bottom", fontsize=9, fontweight="semibold")
ax.set_xticks(x_pos)
ax.set_xticklabels(term_rate.index.astype(int))
ax.set_ylim(0, min(1.06, term_rate.max() + 0.14))
ax.set_title("Loan Approval Rate by Loan Term")
ax.set_xlabel("Loan Term (years)")
ax.set_ylabel("Approval Rate")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "04_loan_term_approval_rate.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Findings (Demographic Parity & Short-Term Premium):**
# - **Demographic Parity:** Both binary categoricals are nearly 50/50 balanced and exhibit virtually identical approval rates: `Graduate` (`62.45%`) vs. `Not Graduate` (`61.98%`), and `self_employed = Yes` (`62.23%`) vs. `No` (`62.20%`).
# - **Non-Linear Short-Term Premium:** Loans of **2 years (`78.0%`)** and **4 years (`81.9%`)** sit **15.8 to 19.7 percentage points above** the `62.2%` baseline, whereas every maturity from **6 to 20 years** clusters below baseline (`52.5%–60.9%`). Shorter repayment horizons reduce default exposure and allow borderline credit scores to qualify.
#
# ### Univariate Feature Relevance (Mutual Information vs. Pearson $r$)
#
# **Mutual Information** $I(X; Y) \ge 0$ captures *any* linear or non-linear dependency between predictor $X$ and target $Y$:
#
# $$I(X; Y) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \ln \left( \frac{p(x, y)}{p(x)\,p(y)} \right)$$

# %%
target   = "loan_status"
features = [c for c in df.columns if c != target]

enc = df[features].copy()
enc["education"]     = (enc["education"] == "Graduate").astype(int)
enc["self_employed"] = (enc["self_employed"] == "Yes").astype(int)

discrete_cols = ["education", "self_employed", "no_of_dependents", "loan_term"]
relevance = pd.DataFrame({
    "correlation with target": enc.corrwith(df[target]),
    "mutual information": mutual_info_classif(
        enc, df[target],
        discrete_features=enc.columns.isin(discrete_cols),
        random_state=RANDOM_STATE,
    ),
}, index=features).sort_values("mutual information", ascending=False).round(4)
display(style_table(
    relevance,
    caption="Feature Relevance: Pearson Correlation vs. Mutual Information",
    precision=4,
    gradient_cols=["mutual information"],
    cmap="Blues",
))

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

mi_sorted = relevance["mutual information"].sort_values()
mi_colors = sns.color_palette("Blues", n_colors=len(mi_sorted))
ax[0].barh(mi_sorted.index, mi_sorted.values, color=mi_colors, edgecolor="#1e293b", linewidth=0.4)
for idx, val in enumerate(mi_sorted.values):
    ax[0].text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=8.5)
ax[0].set_xlim(0, mi_sorted.max() * 1.18)
ax[0].set_title("Mutual Information with Loan Status")
ax[0].set_xlabel("Mutual Information (nats)")

corr_sorted = relevance["correlation with target"].sort_values()
corr_colors = [PALETTE_APPROVED if v >= 0 else PALETTE_REJECTED for v in corr_sorted.values]
ax[1].barh(corr_sorted.index, corr_sorted.values, color=corr_colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.4)
ax[1].axvline(0, color=PALETTE_SLATE, linewidth=1)
for idx, val in enumerate(corr_sorted.values):
    offset = 0.018 if val >= 0 else -0.018
    ax[1].text(val + offset, idx, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5)
ax[1].set_xlim(min(-0.25, corr_sorted.min() - 0.14), corr_sorted.max() + 0.16)
ax[1].set_title("Pearson Correlation with Loan Status")
ax[1].set_xlabel("Pearson r")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "05_feature_relevance.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Feature Selection Decision (Retain All 11 Predictors):**
# Both univariate metrics highlight `cibil_score` (`MI = 0.5042`, $r = +0.7705$) and `loan_term` (`MI = 0.0193`, $r = -0.1130$) as the dominant standalone signals, while income and asset columns register near-zero univariate relevance (`MI <= 0.0069`). We retain all 11 features because univariate tests miss multi-feature underwriting ratios (such as `loan_amount / income_annum`), which tree ensembles capture via nested splits (verified by permutation importance in Section 2.7, where `loan_amount` and `income_annum` rank #3 and #4).
#
# ## 1.5 Stratified Split, 50/50 Random Undersampling & Preprocessing Pipeline
#
# To train strictly on balanced classes **without data leakage or synthetic sampling artifacts**, we execute a two-step splitting and balancing design:
#
# 1. **Stratified 80 / 20 Train-Test Split:** Partition the `4,269` records into `3,415` training rows (`62.23%` approved) and `854` held-out test rows (`62.18%` approved). The test set is never resampled or inspected until final evaluation in Part 2.
# 2. **Training-Only 50 / 50 Random Undersampling:** Randomly downsample the majority (`Approved`) class exclusively inside training data using only real records:
#    - **Inside 5-Fold CV (`BalancedStratifiedKFold`):** Each fold undersamples *only* its training split to exact 50/50 (`1,032` Approved / `1,032` Rejected = `2,064` rows, dropping `~668` Approved training rows) while evaluating on the untouched real-prior validation fold (`683` rows, `62.2% / 37.8%`).
#    - **Final Model Fit (`X_train_bal`, `y_train_bal`):** All tuned models and the stacking meta-classifier are fitted on the exact 50/50 balanced training set (`1,290` Approved / `1,290` Rejected = `2,580` rows, dropping `835` Approved training rows).
# 3. **Leak-Free `ColumnTransformer`:** Encapsulates defensive imputation (`SimpleImputer` most-frequent / median), binary encoding (`OneHotEncoder(drop="if_binary", handle_unknown="ignore")`), and numeric standardization (`StandardScaler`: $z_{ij} = (x_{ij} - \mu_{\text{train}, j}) / \sigma_{\text{train}, j}$) fitted exclusively inside each training fold.

# %%
def undersample_indices(y_arr, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Return shuffled positional indices with the majority class randomly undersampled to 50/50."""
    y_np = np.asarray(y_arr)
    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y_np == 1)
    neg_idx = np.flatnonzero(y_np == 0)
    n_min = min(len(pos_idx), len(neg_idx))
    pos_keep = rng.choice(pos_idx, size=n_min, replace=False) if len(pos_idx) > n_min else pos_idx
    neg_keep = rng.choice(neg_idx, size=n_min, replace=False) if len(neg_idx) > n_min else neg_idx
    kept = np.concatenate([pos_keep, neg_keep])
    rng.shuffle(kept)
    return kept


def undersample_majority(X_in: pd.DataFrame, y_in: pd.Series, random_state: int = RANDOM_STATE):
    """Randomly undersample the majority class to an exact 50/50 split using only real rows."""
    idx = undersample_indices(y_in, random_state=random_state)
    return X_in.iloc[idx].copy(), y_in.iloc[idx].copy()


class BalancedStratifiedKFold:
    """Stratified K-Fold splitter that undersamples ONLY each training fold to 50/50
    while keeping every validation fold at the real-world class distribution."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y, groups=None):
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state
        )
        y_np = np.asarray(y)
        for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X, y_np)):
            bal_rel = undersample_indices(y_np[tr_idx], random_state=self.random_state + fold_i)
            yield tr_idx[bal_rel], val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
)
X_train_bal, y_train_bal = undersample_majority(X_train, y_train, random_state=RANDOM_STATE)

split_summary = pd.DataFrame([
    {
        "Partition": "Full Train (Before Balancing)",
        "Rows": len(y_train),
        "Approved (1)": int((y_train == 1).sum()),
        "Rejected (0)": int((y_train == 0).sum()),
        "Approval Rate": round(float(y_train.mean()), 4),
    },
    {
        "Partition": "Balanced Train (50/50 Undersampled)",
        "Rows": len(y_train_bal),
        "Approved (1)": int((y_train_bal == 1).sum()),
        "Rejected (0)": int((y_train_bal == 0).sum()),
        "Approval Rate": round(float(y_train_bal.mean()), 4),
    },
    {
        "Partition": "Held-Out Test (Untouched Real Prior)",
        "Rows": len(y_test),
        "Approved (1)": int((y_test == 1).sum()),
        "Rejected (0)": int((y_test == 0).sum()),
        "Approval Rate": round(float(y_test.mean()), 4),
    },
]).set_index("Partition")
display(style_table(split_summary, caption="Train / Balanced-Train / Held-Out Test Split Summary", precision=4))

# %%
# Figure 06: Data Split & 50/50 Random Undersampling Process
full_app, full_rej = int((y == 1).sum()), int((y == 0).sum())
tr_app, tr_rej     = int((y_train == 1).sum()), int((y_train == 0).sum())
bal_app, bal_rej   = int((y_train_bal == 1).sum()), int((y_train_bal == 0).sum())
te_app, te_rej     = int((y_test == 1).sum()), int((y_test == 0).sum())
dropped_app        = tr_app - bal_app

fig = plt.figure(figsize=(15.4, 5.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.85, 1.0, 1.0], wspace=0.22)
ax_bar = fig.add_subplot(gs[0, 0])
ax_d1  = fig.add_subplot(gs[0, 1])
ax_d2  = fig.add_subplot(gs[0, 2])

stages = [
    "1. Full Dataset\n(62.2 / 37.8)",
    "2. 80% Train\n(Before Balance)",
    "3. Balanced Train\n(50.0 / 50.0)",
    "4. 20% Held-Out\nTest (Untouched)",
]
x_st = np.arange(len(stages))
rej_vals  = np.array([full_rej, tr_rej, bal_rej, te_rej])
app_vals  = np.array([full_app, tr_app, bal_app, te_app])
drop_vals = np.array([0, 0, dropped_app, 0])

w = 0.56
ax_bar.bar(x_st, rej_vals, width=w, color=PALETTE_REJECTED, edgecolor="white", linewidth=1.2, label="Rejected (0)")
ax_bar.bar(x_st, app_vals, width=w, bottom=rej_vals, color=PALETTE_APPROVED, edgecolor="white", linewidth=1.2, label="Approved (1)")
ax_bar.bar(
    x_st, drop_vals, width=w, bottom=rej_vals + app_vals,
    color="#e2e8f0", edgecolor="#64748b", linewidth=1.1, hatch="///", alpha=0.85,
    label="Dropped Approved (train only)",
)

for xi, (rv, av, dv) in enumerate(zip(rej_vals, app_vals, drop_vals)):
    ax_bar.text(xi, rv / 2, f"{rv:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax_bar.text(xi, rv + av / 2, f"{av:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    if dv > 0:
        ax_bar.text(xi, rv + av + dv / 2, f"-{dv:,}", ha="center", va="center", color="#334155", fontsize=8.5, fontweight="bold")
        ax_bar.text(xi, rv + av + dv + 95, f"Kept: {rv + av:,}", ha="center", va="bottom", color="#0f172a", fontsize=9, fontweight="bold")
    else:
        ax_bar.text(xi, rv + av + 95, f"{rv + av:,}", ha="center", va="bottom", color="#0f172a", fontsize=9, fontweight="bold")

ax_bar.annotate(
    "80/20 stratified", xy=(0.76, 3860), xytext=(0.48, 4480),
    arrowprops=dict(arrowstyle="->", color=PALETTE_SLATE, lw=1.4, connectionstyle="arc3,rad=-0.18"),
    ha="center", va="center", fontsize=8.0, fontweight="semibold", color=PALETTE_SLATE,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
)
ax_bar.annotate(
    "Undersample majority", xy=(1.76, 3440), xytext=(1.46, 3980),
    arrowprops=dict(arrowstyle="->", color=PALETTE_PRIMARY, lw=1.4, connectionstyle="arc3,rad=-0.18"),
    ha="center", va="center", fontsize=8.0, fontweight="semibold", color=PALETTE_PRIMARY,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#bfdbfe", alpha=0.95),
)

ax_bar.set_xticks(x_st)
ax_bar.set_xticklabels(stages, fontsize=8.8)
ax_bar.set_ylim(0, 5050)
ax_bar.set_ylabel("Applications")
ax_bar.set_title("Step-by-Step Split & Random Undersampling Process", pad=12)
ax_bar.legend(loc="upper right", frameon=True, fontsize=8.2)


def draw_balance_donut(ax, counts_pair, title):
    total = sum(counts_pair)
    wedges, texts, autotexts = ax.pie(
        counts_pair,
        labels=["Approved", "Rejected"],
        colors=[PALETTE_APPROVED, PALETTE_REJECTED],
        startangle=90,
        explode=(0.03, 0),
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100)):,})",
        pctdistance=0.72,
        wedgeprops=dict(width=0.56, edgecolor="white", linewidth=2.2),
        textprops=dict(fontsize=9.2, fontweight="bold"),
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(8.8)
    ax.axis("equal")
    ax.set_title(title, pad=10)


draw_balance_donut(ax_d1, [bal_app, bal_rej], f"Balanced Train Set\n(50/50 · n={bal_app + bal_rej:,})")
draw_balance_donut(ax_d2, [te_app, te_rej], f"Held-Out Test Set\n(Real Prior · n={te_app + te_rej:,})")

fig.suptitle("Train / Test Stratification and 50/50 Training-Only Undersampling", y=1.05, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "06_undersampling_split_process.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Figure 07: Leak-Free 5-Fold BalancedStratifiedKFold CV Process Schematic
cv_preview = BalancedStratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_labels, tr_a_list, tr_r_list, dr_a_list, va_a_list, va_r_list = [], [], [], [], [], []
y_tr_np = np.asarray(y_train)
n_tr_total = len(y_tr_np)

for fi, (tr_idx, val_idx) in enumerate(cv_preview.split(X_train, y_train), start=1):
    tr_a = int((y_tr_np[tr_idx] == 1).sum())
    tr_r = int((y_tr_np[tr_idx] == 0).sum())
    va_a = int((y_tr_np[val_idx] == 1).sum())
    va_r = int((y_tr_np[val_idx] == 0).sum())
    dr_a = n_tr_total - (tr_a + tr_r + va_a + va_r)
    fold_labels.append(f"Fold {fi}")
    tr_a_list.append(tr_a)
    tr_r_list.append(tr_r)
    dr_a_list.append(dr_a)
    va_a_list.append(va_a)
    va_r_list.append(va_r)

y_pos = np.arange(CV_FOLDS)[::-1]
tr_a_arr = np.array(tr_a_list)
tr_r_arr = np.array(tr_r_list)
dr_a_arr = np.array(dr_a_list)
va_a_arr = np.array(va_a_list)
va_r_arr = np.array(va_r_list)

fig, ax = plt.subplots(figsize=(12.6, 4.9))
bh = 0.56
l0 = np.zeros(CV_FOLDS)
l1 = tr_a_arr
l2 = l1 + tr_r_arr
l3 = l2 + dr_a_arr
l4 = l3 + va_a_arr

ax.barh(y_pos, tr_a_arr, left=l0, height=bh, color=PALETTE_APPROVED, edgecolor="white", linewidth=1.2, label="Train Fold — Approved (50%)")
ax.barh(y_pos, tr_r_arr, left=l1, height=bh, color=PALETTE_REJECTED, edgecolor="white", linewidth=1.2, label="Train Fold — Rejected (50%)")
ax.barh(y_pos, dr_a_arr, left=l2, height=bh, color="#e2e8f0", edgecolor="#64748b", linewidth=1.0, hatch="///", alpha=0.85, label="Dropped Approved (train fold only)")
ax.barh(y_pos, va_a_arr, left=l3, height=bh, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.2, label="Val Fold — Approved (62.2%)")
ax.barh(y_pos, va_r_arr, left=l4, height=bh, color=PALETTE_AMBER, edgecolor="white", linewidth=1.2, label="Val Fold — Rejected (37.8%)")

for yi, ta, tr, da, va, vr in zip(y_pos, tr_a_arr, tr_r_arr, dr_a_arr, va_a_arr, va_r_arr):
    ax.text(ta / 2, yi, f"{ta:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax.text(ta + tr / 2, yi, f"{tr:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax.text(ta + tr + da / 2, yi, f"-{da:,}", ha="center", va="center", color="#334155", fontsize=8.4, fontweight="bold")
    ax.text(ta + tr + da + va / 2, yi, f"{va:,}", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
    ax.text(ta + tr + da + va + vr / 2, yi, f"{vr:,}", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")

ax.axvline(float(l2.mean()), color=PALETTE_SLATE, linestyle="--", linewidth=1.2, alpha=0.7)
ax.axvline(float(l3.mean()), color=PALETTE_PRIMARY, linestyle="--", linewidth=1.4, alpha=0.85)
ax.text(float(l2.mean()) / 2, CV_FOLDS - 0.35, "50/50 Undersampled Train Fold (~2,064 rows)",
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a")
ax.text(float(l2.mean() + l3.mean()) / 2, CV_FOLDS - 0.35, "Dropped\n(~668)",
        ha="center", va="bottom", fontsize=8.4, fontweight="semibold", color="#475569")
ax.text(float(l3.mean() + n_tr_total) / 2, CV_FOLDS - 0.35, "Untouched Val Fold\n(683 rows · 62/37)",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE_PRIMARY)

ax.set_yticks(y_pos)
ax.set_yticklabels(fold_labels, fontsize=9.5, fontweight="semibold")
ax.set_xlim(0, n_tr_total + 40)
ax.set_ylim(-0.6, CV_FOLDS + 0.35)
ax.set_xlabel("Training-Set Applications Partitioned per Fold (Total X_train = 3,415)")
ax.set_title("Leak-Free 5-Fold BalancedStratifiedKFold Cross-Validation Process", pad=16)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True, fontsize=8.8)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "07_balanced_cv_folds_process.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Define leak-free preprocessing ColumnTransformer and verify output matrix on balanced training set
cat_cols = ["education", "self_employed"]
num_cols = [c for c in X.columns if c not in cat_cols]

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
])
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("cat", cat_pipe, cat_cols),
    ("num", num_pipe, num_cols),
])

pre_check = clone(preprocessor)
X_train_t = pre_check.fit_transform(X_train_bal)
out_names = pre_check.get_feature_names_out()

print("Categorical columns          :", cat_cols)
print("Numeric columns              :", num_cols)
print("Transformed X_train_bal shape:", X_train_t.shape)
print("Any NaNs after transform     :", bool(np.isnan(X_train_t).any()))
print("Output feature names         :", list(out_names))

X_train_t_df = pd.DataFrame(X_train_t, columns=out_names)
num_out_cols = [c for c in out_names if c.startswith("num__")]
num_df = X_train_t_df[num_out_cols].rename(
    columns=lambda c: c.removeprefix("num__").replace("_", " ").title()
)
scale_check = pd.DataFrame({
    "Mean":   num_df.mean().round(4) + 0.0,
    "Std":    num_df.std(ddof=0).round(4) + 0.0,
    "Min":    num_df.min(),
    "Median": num_df.median(),
    "Max":    num_df.max(),
})
scale_check.index.name = "Numeric Feature"
display(style_table(scale_check, caption="Post-Scaling Sanity Check (Balanced Train Numeric Features)", precision=4))

# %% [markdown]
# **Preprocessing Verification Findings:**
# - The `ColumnTransformer` produces an exact `(2580, 11)` matrix (`1,290` Approved / `1,290` Rejected) with **0 NaN values**: 2 binary indicators (`cat__education_Not Graduate`, `cat__self_employed_Yes`) plus 9 standardized numeric columns.
# - Every numeric feature achieves **Mean = 0.0000** and **Std = 1.0000** on `X_train_bal`, bringing million-dollar monetary features and integer counts onto a shared unit-variance scale for linear, distance, and kernel learners.
# - Because the `ColumnTransformer` is embedded inside every model `Pipeline`, imputation and scaling parameters are refitted strictly on each balanced training fold during cross-validation, guaranteeing zero data leakage.
#
# ---
#
# # Part 2: Model Selection, Training & Evaluation
#
# ## 2.1 Model Selection & Leak-Free 5-Fold Balanced Cross-Validation
#
# We benchmark **6 diverse classifier families** against a **Stratified 50/50 `DummyClassifier`** baseline using 5-fold **`BalancedStratifiedKFold`** cross-validation. (On an exact 50/50 training fold, `strategy="most_frequent"` breaks ties by predicting only `Rejected` (`F1 = 0.0`); `strategy="stratified"` therefore provides a meaningful random-chance anchor.)
#
# Computing `return_train_score=True` simultaneously tracks the overfitting gap $\Delta_{\text{overfit}} = \text{F1}_{\text{train}} - \text{F1}_{\text{CV}}$.
#
# | Model | Family / Role |
# |---|---|
# | Baseline (Stratified 50/50) | Random-chance 50/50 anchor (`DummyClassifier`) |
# | Logistic Regression | L2-regularized linear classifier |
# | K-Nearest Neighbors | Distance-based non-linear classifier |
# | Support Vector Machine (RBF) | Radial kernel margin classifier |
# | Decision Tree | Single axis-aligned rule tree |
# | Random Forest | Bagged ensemble of decorrelated trees |
# | Gradient Boosting | Sequential residual-correcting boosted trees |

# %%
models = {
    "Baseline (Stratified 50/50)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
    "Logistic Regression":         LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "KNN":                         KNeighborsClassifier(n_neighbors=11),
    "SVM":                         SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "Decision Tree":               DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest":               RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting":           GradientBoostingClassifier(random_state=RANDOM_STATE),
}

cv = BalancedStratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
pretty  = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}

num_rows, fmt_rows = [], []
for name, m in models.items():
    t0 = time.time()
    res = cross_validate(
        Pipeline([("pre", clone(preprocessor)), ("model", m)]),
        X_train, y_train, cv=cv, scoring=scoring,
        return_train_score=True, n_jobs=-1,
    )
    elapsed = round(time.time() - t0, 1)

    train_f1 = res["train_f1"].mean()
    cv_f1    = res["test_f1"].mean()

    num_row = {"Model": name}
    fmt_row = {"Model": name}
    for s in scoring:
        mean_val = res[f"test_{s}"].mean()
        std_val  = res[f"test_{s}"].std()
        num_row[pretty[s]]            = mean_val
        num_row[f"{pretty[s]} (std)"] = std_val
        fmt_row[pretty[s]]            = f"{mean_val:.4f} ± {std_val:.4f}"

    num_row["Train F1"]          = train_f1
    num_row["F1 Gap (Train-CV)"] = train_f1 - cv_f1
    num_row["Time (s)"]          = elapsed

    fmt_row["Train F1"]          = f"{train_f1:.4f}"
    fmt_row["F1 Gap (Train-CV)"] = f"{train_f1 - cv_f1:+.4f}"
    fmt_row["Time (s)"]          = elapsed

    num_rows.append(num_row)
    fmt_rows.append(fmt_row)

cv_results = pd.DataFrame(num_rows).set_index("Model").sort_values("F1", ascending=False).round(4)
cv_display = pd.DataFrame(fmt_rows).set_index("Model").loc[cv_results.index]
display(style_table(cv_display, caption="5-Fold BalancedStratifiedKFold CV Benchmark (Mean ± Std)", precision=4))

# %%
plot_metrics  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
metric_colors = [PALETTE_PRIMARY, PALETTE_TEAL, PALETTE_AMBER, PALETTE_APPROVED, PALETTE_ACCENT]

is_base     = cv_results.index.str.contains("baseline", case=False)
ml_cv       = cv_results.loc[~is_base].sort_values("F1", ascending=False)
base_row    = cv_results.loc[is_base].iloc[0] if is_base.any() else None
models_list = list(ml_cv.index)

z_min   = float(ml_cv[plot_metrics].min().min())
z_floor = max(0.0, np.floor((z_min - 0.01) * 100) / 100)

fig = plt.figure(figsize=(13.0, 7.4))
ax  = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((max(1.55, len(models_list) * 0.27), 1.45, 0.90), zoom=0.86)

for mi, m_name in enumerate(models_list):
    is_winner = (mi == 0)
    for ki, met in enumerate(plot_metrics):
        val = float(ml_cv.loc[m_name, met])
        dz  = max(val - z_floor, 0.001)
        ax.bar3d(
            mi - 0.20, ki - 0.20, z_floor, 0.40, 0.40, dz,
            color=metric_colors[ki],
            alpha=0.96 if is_winner else 0.78,
            edgecolor="#0f172a" if is_winner else "white",
            linewidth=1.0 if is_winner else 0.45,
            shade=True,
        )

x_labels = [f"{m}\n(F1: {ml_cv.loc[m, 'F1']:.4f})" for m in models_list]
ax.set_xticks(range(len(models_list)))
ax.set_xticklabels(x_labels, rotation=18, ha="right", fontsize=8.8)
ax.set_yticks(range(len(plot_metrics)))
ax.set_yticklabels(plot_metrics, fontsize=9.2)
ax.tick_params(axis="x", pad=6)
ax.tick_params(axis="z", pad=5)

ax.set_zlim(z_floor, 1.002)
ax.zaxis.set_major_formatter(plt.FormatStrFormatter("%.3f" if (1.0 - z_floor) <= 0.08 else "%.2f"))
ax.set_zlabel("CV Score", labelpad=10, fontweight="bold")
style_3d_axis(ax, elev=26, azim=-50)

fig.suptitle("5-Fold Balanced Cross-Validation Performance by Model and Metric",
             y=0.96, fontsize=13.5, fontweight="bold")
if base_row is not None:
    fig.text(
        0.5, 0.915,
        f"Stratified 50/50 baseline excluded from z-scale "
        f"(F1: {base_row['F1']:.4f}, Accuracy: {base_row['Accuracy']:.4f}, ROC-AUC: {base_row['ROC-AUC']:.4f})",
        ha="center", fontsize=9.2, color="#475569", style="italic",
    )

legend_handles = [Patch(facecolor=c, edgecolor="white", label=m) for m, c in zip(plot_metrics, metric_colors)]
leg = fig.legend(
    handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
    ncol=len(plot_metrics), frameon=True, title="Metrics (Top Model Outlined)",
)
fig.subplots_adjust(top=0.89, bottom=0.16)

plt.savefig(
    IMAGE_DIR / "08_model_comparison_3d.png", dpi=150,
    bbox_inches="tight", bbox_extra_artists=[ax.zaxis.label, leg], pad_inches=0.25,
)
plt.show()

# %% [markdown]
# **Benchmark Findings:**
# - **Substantial Lift Over Chance:** The stratified 50/50 baseline scores `Accuracy = 0.4922`, `F1 = 0.5461`, and `ROC-AUC = 0.4927`. Every trained model surpasses it by `+0.368` to `+0.431` F1.
# - **Tree Families Dominate Step-Function Credit Policy:** The three tree-based models form a tightly grouped top tier—**`Decision Tree` (`F1 = 0.9772 ± 0.0045`)**, **`Gradient Boosting` (`F1 = 0.9764 ± 0.0062`, `ROC-AUC = 0.9972`)**, and **`Random Forest` (`F1 = 0.9761 ± 0.0052`, `ROC-AUC = 0.9969`)**—outperforming smooth/distance models (`SVM`: `0.9409`, `Logistic Regression`: `0.9333`, `KNN`: `0.9144`) by `3.5` to `6.3` percentage points. This directly validates our EDA finding that approval rules follow sharp axis-aligned cutoffs (`cibil_score ≈ 550`, `loan_term <= 4`) and ratio interactions.
# - **Bias-Variance Diagnosis:** Unpruned `Decision Tree` (`Train F1 = 1.0000`, gap `+0.0228`) and `Random Forest` (`Train F1 = 1.0000`, gap `+0.0239`) overfit training folds, motivating regularized hyperparameter tuning next.
#
# ## 2.2 Hyperparameter Tuning (`GridSearchCV`)
#
# We shortlist the top three classifiers by CV F1 (`Decision Tree`, `Gradient Boosting`, and `Random Forest`) and tune their complexity and regularization hyperparameters via exhaustive 5-fold **`GridSearchCV`** over `BalancedStratifiedKFold` (`refit=False`), then refit each winning configuration strictly on the 50/50 balanced training set (`X_train_bal`, `y_train_bal`).

# %%
top3 = [m for m in cv_results.index if "baseline" not in m.lower()][:3]
print("Top 3 models shortlisted by CV F1:", top3)

grids = {
    "Logistic Regression": {"model__C": [0.1, 1, 10]},
    "KNN":                 {"model__n_neighbors": [5, 11, 21], "model__weights": ["uniform", "distance"]},
    "SVM":                 {"model__C": [1, 10], "model__gamma": ["scale", 0.1]},
    "Decision Tree":       {"model__max_depth": [None, 6, 10, 14], "model__min_samples_leaf": [1, 3, 5]},
    "Random Forest":       {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 6, 10], "model__min_samples_leaf": [1, 3]},
    "Gradient Boosting":   {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3, 4]},
}

tuned, tuned_estimators, tune_rows = {}, {}, []
for name in top3:
    base_pipe = Pipeline([("pre", clone(preprocessor)), ("model", clone(models[name]))])
    gs = GridSearchCV(
        base_pipe, grids[name], cv=cv, scoring="f1", refit=False, n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    tuned[name] = gs

    # Refit strictly on the 50/50 undersampled training set
    best_pipe = clone(base_pipe).set_params(**gs.best_params_)
    best_pipe.fit(X_train_bal, y_train_bal)
    tuned_estimators[name] = best_pipe

    before_f1 = cv_results.loc[name, "F1"]
    after_f1  = round(gs.best_score_, 4)
    tune_rows.append({
        "Model": name,
        "CV F1 before": before_f1,
        "CV F1 after tuning": after_f1,
        "Delta F1": round(after_f1 - before_f1, 4),
        "Best parameters": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
    })

tune_table = pd.DataFrame(tune_rows).set_index("Model")
pd.set_option("display.max_colwidth", 120)
best_single_name = max(tuned, key=lambda n: tuned[n].best_score_)
print("Best individual model after tuning:", best_single_name)
display(style_table(
    tune_table,
    caption="GridSearchCV Hyperparameter Tuning Summary (5-Fold Balanced CV F1)",
    precision=4,
    gradient_cols=["CV F1 after tuning"],
    cmap="Greens",
))

# %% [markdown]
# **Tuning Findings:**
# - **`Gradient Boosting` (`0.9764` → `0.9815`, `+0.0051`):** Lowering `learning_rate` to `0.05`, doubling trees (`n_estimators = 200`), and increasing `max_depth` to `4` yielded the largest tuning lift and top single-model CV score.
# - **`Decision Tree` (`0.9772` → `0.9809`, `+0.0037`):** Setting `min_samples_leaf = 5` pruned single-sample leaf noise, slashing its train-CV gap from `+0.0228` down to `+0.0091`.
# - **`Random Forest` (`0.9761` → `0.9763`, `+0.0002`):** Achieved its strongest CV F1 with a leaner `n_estimators = 100` (`max_depth = None`, `min_samples_leaf = 1`) while maintaining top-tier probability ranking (`ROC-AUC = 0.9970`).
#
# ## 2.3 Stacking Meta-Classifier & Inference Walkthrough
#
# **Stacked generalization** combines our three complementary tuned tree models (pruned single tree, sequential boosting, and bagged forest) through a two-level pipeline:
#
# 1. **Level-0 (Base Learners):** Generate 5-fold out-of-fold (OOF) probabilities $p_m(x_i) = P_m(y_i = 1 \mid x_i)$ across the 50/50 balanced training set (`X_train_bal`, `2,580` rows), preventing the meta-learner from over-weighting memorized predictions.
# 2. **Level-1 (Meta-Learner):** A regularized `LogisticRegression` learns optimal blend weights over the three base probabilities:
#
# $$P_{\text{meta}}(\text{Approved} \mid \mathbf{p}) = \sigma\!\left(w_1 p_{\text{DT}} + w_2 p_{\text{GB}} + w_3 p_{\text{RF}} + b\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$

# %%
slug = lambda n: n.lower().replace(" ", "_")
base_models = [(slug(n), clone(tuned_estimators[n].named_steps["model"])) for n in top3]

stack_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    stack_method="predict_proba",
    cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    n_jobs=-1,
)
stack_model = Pipeline([("pre", clone(preprocessor)), ("model", stack_clf)])
stack_model.fit(X_train_bal, y_train_bal)

meta = stack_model.named_steps["model"].final_estimator_
weights = pd.Series(
    meta.coef_[0], index=[n for n, _ in base_models], name="meta-learner weight",
).round(3)
print("Base models  :", [n for n, _ in base_models])
print("Meta-learner :", type(meta).__name__)
print("\nLearned meta-learner weights:")
print(weights.to_string())
print("intercept:", round(float(meta.intercept_[0]), 3))

# %%
# Figure 09: Two-Stage Modeling Process (Level-0 GridSearchCV Lift -> Level-1 Stacking Meta-Learner Weights)
fig, ax = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.32})

y_idx = np.arange(len(top3))
bar_h = 0.34
f1_before = [float(tune_table.loc[m, "CV F1 before"]) for m in top3]
f1_after  = [float(tune_table.loc[m, "CV F1 after tuning"]) for m in top3]
f1_deltas = [float(tune_table.loc[m, "Delta F1"]) for m in top3]

ax[0].barh(y_idx + bar_h / 2, f1_before, height=bar_h, color="#94a3b8", edgecolor="white", linewidth=1.0, label="Default (5-Fold CV F1)")
ax[0].barh(y_idx - bar_h / 2, f1_after, height=bar_h, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.0, label="Tuned via GridSearchCV")

x_lo = max(0.95, np.floor((min(f1_before) - 0.006) * 200) / 200)
x_hi = min(1.00, max(f1_after) + 0.011)
for yi, b_val, a_val, d_val in zip(y_idx, f1_before, f1_after, f1_deltas):
    ax[0].text(b_val + 0.0005, yi + bar_h / 2, f"{b_val:.4f}", va="center", ha="left", fontsize=8.4, color="#475569")
    ax[0].text(
        a_val + 0.0005, yi - bar_h / 2, f"{a_val:.4f} ({d_val:+.4f})",
        va="center", ha="left", fontsize=8.6, fontweight="bold",
        color=PALETTE_APPROVED if d_val > 0 else PALETTE_SLATE,
    )

ax[0].set_yticks(y_idx)
ax[0].set_yticklabels(top3, fontsize=9.5, fontweight="semibold")
ax[0].invert_yaxis()
ax[0].set_xlim(x_lo, x_hi)
ax[0].set_xlabel("5-Fold BalancedStratifiedKFold CV F1")
ax[0].set_title("Stage 1 (Level-0): GridSearchCV Tuning Lift", pad=10)
ax[0].legend(loc="lower right", frameon=True, fontsize=8.5)

w_sorted = weights.sort_values(ascending=True)
w_labels = [n.replace("_", " ").title() for n in w_sorted.index]
w_colors = [PALETTE_TEAL, PALETTE_ACCENT, PALETTE_APPROVED][:len(w_sorted)]
ax[1].barh(w_labels, w_sorted.values, height=0.50, color=w_colors, edgecolor="#1e293b", linewidth=0.6)
for idx_w, val_w in enumerate(w_sorted.values):
    ax[1].text(val_w + 0.10, idx_w, f"{val_w:+.3f}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#0f172a")

intercept_val = float(meta.intercept_[0])
p_mid = 1.0 / (1.0 + np.exp(-(float(w_sorted.sum()) * 0.5 + intercept_val)))
ax[1].text(
    0.97, 0.10,
    f"Meta-Learner: LogisticRegression\n"
    f"Fitted on 5-fold OOF probs (50/50)\n"
    f"Intercept b = {intercept_val:+.3f}\n"
    f"P(Approved | base=0.50) = {p_mid:.3f}",
    transform=ax[1].transAxes, ha="right", va="bottom", fontsize=8.3,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0),
)
ax[1].set_xlim(0, float(w_sorted.max()) * 1.28)
ax[1].set_xlabel("Learned Logistic Meta-Learner Coefficient (w)")
ax[1].set_title("Stage 2 (Level-1): Stacking Meta-Learner Weights", pad=10)

fig.suptitle("Two-Stage Modeling Process: Base Tuning → OOF Stacking Combination", y=1.02, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "09_tuning_and_stacking_process.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Stacking inference walkthrough on the first 5 held-out test applications
Xs = X_test.iloc[:5]
Z  = stack_model.named_steps["pre"].transform(Xs)
base_probs = np.column_stack(
    [est.predict_proba(Z)[:, 1] for est in stack_model.named_steps["model"].estimators_]
)
walk = pd.DataFrame(
    base_probs, columns=[f"P(approved) {n}" for n, _ in base_models], index=Xs.index,
).round(3)
walk["meta-learner P(approved)"] = meta.predict_proba(base_probs)[:, 1].round(3)
walk["final prediction"] = np.where(walk["meta-learner P(approved)"] >= 0.5, "Approved", "Rejected")
walk["actual"]           = y_test.iloc[:5].map({1: "Approved", 0: "Rejected"}).values
assert (stack_model.predict(Xs) == (walk["final prediction"] == "Approved").astype(int)).all()
display(style_table(
    walk,
    caption="Stacking Inference Walkthrough (First 5 Held-Out Applications)",
    precision=3,
    gradient_cols=["meta-learner P(approved)"],
    cmap="RdYlGn",
))

# %% [markdown]
# **Stacking Mechanism Insight:** The level-1 `LogisticRegression` assigns its largest trust to `random_forest` (`4.699`), followed by `gradient_boosting` (`3.091`) and `decision_tree` (`2.044`), with intercept `-4.763`. On clear held-out cases (`3176`, `477`, `4023`, `134`), all three learners agree sharply (`0.009–0.010` for rejections; `0.992–0.994` for approvals), whereas row `2856` previews a high-CIBIL, high-leverage false positive analyzed in Section 2.6.
#
# ## 2.4 Tuned Base Models vs. Stacking Ensemble

# %%
compare_models = {f"{n} (tuned)": tuned_estimators[n] for n in top3}
compare_models["Meta-Classifier (Stacking)"] = stack_model

cv_rows, cv_fmt_rows, test_rows = {}, {}, {}
for name, pipe in compare_models.items():
    r = cross_validate(
        clone(pipe), X_train, y_train, cv=cv, scoring=scoring,
        return_train_score=True, n_jobs=-1,
    )
    cv_rows[name] = {
        **{"CV " + pretty[k]: r[f"test_{k}"].mean() for k in scoring},
        "Train F1": r["train_f1"].mean(),
    }
    cv_fmt_rows[name] = {
        **{"CV " + pretty[k]: f"{r[f'test_{k}'].mean():.4f} ± {r[f'test_{k}'].std():.4f}" for k in scoring},
        "Train F1": f"{r['train_f1'].mean():.4f}",
    }

    p  = pipe.predict(X_test)
    pr = pipe.predict_proba(X_test)[:, 1]
    test_rows[name] = {
        "Accuracy":  accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p),
        "Recall":    recall_score(y_test, p),
        "F1":        f1_score(y_test, p),
        "ROC-AUC":   roc_auc_score(y_test, pr),
        "PR-AUC":    average_precision_score(y_test, pr),
    }

cv_compare     = pd.DataFrame(cv_rows).T.round(4)
cv_compare_fmt = pd.DataFrame(cv_fmt_rows).T.loc[cv_compare.sort_values("CV F1", ascending=False).index]
test_compare   = pd.DataFrame(test_rows).T.round(4)

display(style_table(cv_compare_fmt, caption="Tuned Base Models vs. Stacking Ensemble: 5-Fold Balanced CV"))

best_single_f1 = test_compare.drop(index="Meta-Classifier (Stacking)")["F1"].max()
stack_f1       = test_compare.loc["Meta-Classifier (Stacking)", "F1"]
print(f"Best single tuned model test F1 : {best_single_f1:.4f}")
print(f"Meta-classifier test F1         : {stack_f1:.4f}  (difference {stack_f1 - best_single_f1:+.4f})")
display(style_table(
    test_compare.sort_values("F1", ascending=False),
    caption="Tuned Base Models vs. Stacking Ensemble: Untouched Held-Out Test Set (n=854)",
    precision=4,
    gradient_cols=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
    cmap="Greens",
))

# %%
# Figure 10: 2D Relative Performance Heatmap Across Held-Out Test Metrics
meta_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
meta_models  = list(test_compare.sort_values("F1", ascending=False).index)

df_plot   = test_compare.loc[meta_models, meta_metrics].astype(float)
col_min   = df_plot.min(axis=0)
col_ptp   = (df_plot.max(axis=0) - col_min).replace(0, 1.0)
norm_vals = (df_plot - col_min) / col_ptp

fig, ax = plt.subplots(figsize=(10.5, 4.4))
im = ax.imshow(norm_vals.values, cmap="YlGnBu", aspect="auto", vmin=-0.15, vmax=1.15)

for i, m_name in enumerate(meta_models):
    for j, met in enumerate(meta_metrics):
        val     = df_plot.iloc[i, j]
        is_best = np.isclose(val, df_plot[met].max(), atol=1e-6)
        color   = "white" if norm_vals.iloc[i, j] > 0.62 else "#0f172a"
        label   = f"{val:.4f}*" if is_best else f"{val:.4f}"
        ax.text(j, i, label, ha="center", va="center", color=color,
                fontsize=10, fontweight="bold" if is_best else "normal")

ax.add_patch(plt.Rectangle((-0.5, -0.5), len(meta_metrics), 1,
                           fill=False, edgecolor="#0f172a", linewidth=2.2, clip_on=False))

ax.set_xticks(range(len(meta_metrics)))
ax.set_xticklabels(meta_metrics, fontsize=10, fontweight="bold")
ax.xaxis.tick_top()
ax.set_yticks(range(len(meta_models)))
ax.set_yticklabels(meta_models, fontsize=10)
ax.set_xticks(np.arange(-0.5, len(meta_metrics), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(meta_models), 1), minor=True)
ax.grid(False, which="major")
ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
ax.tick_params(which="minor", length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, aspect=25)
cbar.set_label("Relative score per metric\n(0 = worst, 1 = best)", fontsize=9)
cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
cbar.set_ticklabels(["0.00 (worst)", "0.25", "0.50", "0.75", "1.00 (best)"])
cbar.ax.tick_params(labelsize=8)
cbar.outline.set_visible(False)

ax.set_title("Held-Out Test Comparison by Metric (Bold* = Column Best)",
             pad=28, fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "10_meta_comparison_2d.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Final Model Selection Decision (`Meta-Classifier (Stacking)`):**
# - **#1 on Cross-Validation (Selection Basis):** Under leak-free 5-fold `BalancedStratifiedKFold` CV, `Meta-Classifier (Stacking)` ranks **first on Accuracy (`0.9789 ± 0.0042`), F1 (`0.9829 ± 0.0035`), and ROC-AUC (`0.9975 ± 0.0013`)** with the tightest F1 variance across folds (`± 0.0035`), outperforming every individually tuned base model.
# - **Best Threshold-Free Ranking on Held-Out Test:** On the unseen 854-row test set, Stacking achieves the **highest `ROC-AUC = 0.9987` and `PR-AUC = 0.9992`**, alongside `Accuracy = 0.9813`, `Precision = 0.9868`, `Recall = 0.9831`, and `F1 = 0.9849` (within `0.0009`—a single applicant—of `Gradient Boosting (tuned)` at `0.9858`). Because model selection is governed by cross-validation stability and probability ranking quality, we select the **Stacking Meta-Classifier** as our final model.
#
# ## 2.5 Held-Out Test Evaluation (Confusion Matrix, ROC & PR Curves)
#
# Using the confusion-matrix outcomes (**TP**, **TN**, **FP**, **FN**), we evaluate the selected stacking ensemble across both threshold-dependent and threshold-free metrics:
#
# $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall (TPR)} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
#
# $$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}, \qquad \text{FNR} = \frac{\text{FN}}{\text{FN} + \text{TP}}$$

# %%
final_model = stack_model
final_name  = "Meta-Classifier (Stacking: " + " + ".join(top3) + " -> LogReg)"
y_pred = final_model.predict(X_test)
y_prob = final_model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy":  accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall":    recall_score(y_test, y_pred),
    "f1":        f1_score(y_test, y_pred),
    "roc_auc":   roc_auc_score(y_test, y_prob),
    "pr_auc":    average_precision_score(y_test, y_prob),
}
print("Selected model:", final_name)
print(pd.Series(metrics).round(4).to_string())
print()
print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"], digits=4))

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"False Positive Rate (FPR): {fp / (fp + tn):.4f}  |  False Negative Rate (FNR): {fn / (fn + tp):.4f}")

# %%
# Figure 11: Confusion Matrix
cm_mat = confusion_matrix(y_test, y_pred)
cm_pct = cm_mat / cm_mat.sum(axis=1, keepdims=True)
cm_tags = [["TN", "FP"], ["FN", "TP"]]
cm_labels = np.array([
    [f"{cm_tags[i][j]}\n{cm_mat[i, j]}\n({cm_pct[i, j]:.1%})" for j in range(2)]
    for i in range(2)
])

fig, ax = plt.subplots(figsize=(5.6, 4.8))
sns.heatmap(
    cm_mat, annot=cm_labels, fmt="", cmap="Blues", cbar=False, square=True,
    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"],
    linewidths=2.0, linecolor="white",
    annot_kws={"size": 11.5, "weight": "bold"}, ax=ax,
)
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color("#cbd5e1")
    spine.set_linewidth(1.2)

ax.set_xlabel("Predicted label", labelpad=8)
ax.set_ylabel("True label", labelpad=8)
ax.set_title("Test Set Confusion Matrix (Counts and Row %)", pad=12, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "11_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Figure 12: ROC & Precision-Recall Curves
fpr_arr, tpr_arr, _  = roc_curve(y_test, y_prob)
prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)

fpr_op  = cm_mat[0, 1] / cm_mat[0].sum()
tpr_op  = cm_mat[1, 1] / cm_mat[1].sum()
prec_op = cm_mat[1, 1] / cm_mat[:, 1].sum()

fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.8))

ax[0].plot(fpr_arr, tpr_arr, color=PALETTE_PRIMARY, linewidth=2.2,
           label=f"Meta-Classifier (AUC = {metrics['roc_auc']:.4f})")
ax[0].fill_between(fpr_arr, tpr_arr, alpha=0.16, color=PALETTE_PRIMARY)
ax[0].plot([0, 1], [0, 1], color=PALETTE_SLATE, linestyle="--", alpha=0.5, label="Chance (AUC = 0.50)")
ax[0].scatter([fpr_op], [tpr_op], color=PALETTE_REJECTED, s=55, zorder=5,
              edgecolors="white", linewidth=1.0, label="Threshold = 0.50")
ax[0].set_xlim(-0.015, 1.015)
ax[0].set_ylim(-0.015, 1.025)
ax[0].set_xlabel("False Positive Rate")
ax[0].set_ylabel("True Positive Rate")
ax[0].legend(loc="lower right", frameon=True)
ax[0].set_title("ROC Curve (Test Set)", fontweight="bold")

ax[1].plot(rec_arr, prec_arr, color=PALETTE_ACCENT, linewidth=2.2,
           label=f"Meta-Classifier (PR-AUC = {metrics['pr_auc']:.4f})")
ax[1].fill_between(rec_arr, prec_arr, alpha=0.16, color=PALETTE_ACCENT)
ax[1].axhline(y_test.mean(), color=PALETTE_SLATE, linestyle="--", alpha=0.5,
              label=f"No-skill ({y_test.mean():.2f})")
ax[1].scatter([tpr_op], [prec_op], color=PALETTE_REJECTED, s=55, zorder=5,
              edgecolors="white", linewidth=1.0, label="Threshold = 0.50")
ax[1].set_xlim(-0.015, 1.015)
ax[1].set_ylim(0.0, 1.035)
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].legend(loc="lower left", frameon=True)
ax[1].set_title("Precision-Recall Curve (Test Set)", fontweight="bold")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "12_roc_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Evaluation Findings:**
# - **Balanced, High-Precision Error Profile:** Across 854 unseen applications, the stacking ensemble correctly classifies **838 applicants (`98.13%`)** with **316 True Negatives** (`97.8%` of rejections caught), **522 True Positives** (`98.3%` of qualified loans captured), **7 False Positives** (`FPR = 2.17%`), and **9 False Negatives** (`FNR = 1.69%`). Precision (`0.9868`) exceeds Recall (`0.9831`), aligning cleanly with the higher credit-default cost of false approvals while keeping macro F1 strong at `0.9801`.
# - **Near-Ideal Probability Ranking:** Both `ROC-AUC = 0.9987` and `PR-AUC = 0.9992` hug the ideal upper corner, confirming sharp risk separation across custom underwriting thresholds.
#
# ## 2.6 Error Analysis & 2D Decision Boundary
#
# Because false positives represent direct credit default risk, we inspect all **7 wrongly approved test applicants** (`actual = Rejected`, `predicted = Approved`), compare their median financial profile against correctly rejected applications (`TN`), and project every misclassification onto the model's 2D approval probability contour over (`cibil_score`, `loan_term`).

# %%
fp_mask = (y_test == 0) & (y_pred == 1)
fn_mask = (y_test == 1) & (y_pred == 0)
tn_mask = (y_test == 0) & (y_pred == 0)

print(f"Total test errors: {int(fp_mask.sum() + fn_mask.sum())} / {len(y_test)} "
      f"(False Positives: {int(fp_mask.sum())}, False Negatives: {int(fn_mask.sum())})")

if fp_mask.any():
    fp_cases = X_test.loc[fp_mask].copy()
    fp_cases["loan_to_income"] = (fp_cases["loan_amount"] / fp_cases["income_annum"].replace(0, np.nan)).round(2)
    fp_cases["predicted_prob"] = y_prob[fp_mask].round(4)
    display(style_table(
        fp_cases.sort_values("predicted_prob", ascending=False),
        caption="False Positive Cases: Rejected Loans Approved by Model",
        precision=2,
        gradient_cols=["predicted_prob"],
        cmap="Reds",
    ))

    tn_cases = X_test.loc[tn_mask].copy()
    tn_cases["loan_to_income"] = (tn_cases["loan_amount"] / tn_cases["income_annum"].replace(0, np.nan)).round(2)
    fp_vs_tn = pd.DataFrame({
        "False Positives (median)": fp_cases[["cibil_score", "loan_term", "income_annum", "loan_amount", "loan_to_income"]].median(),
        "True Negatives (median)":  tn_cases[["cibil_score", "loan_term", "income_annum", "loan_amount", "loan_to_income"]].median(),
    }).round(2)
    display(style_table(
        fp_vs_tn,
        caption="False Positives vs. Correctly Rejected Applications (Median Profile)",
        precision=2,
    ))

# %%
# Figure 13: 2D Approval Probability Contour and Test Misclassifications
cibil_grid = np.linspace(df["cibil_score"].min(), df["cibil_score"].max(), 35)
term_grid  = np.linspace(df["loan_term"].min(), df["loan_term"].max(), 19)
CC, TT     = np.meshgrid(cibil_grid, term_grid)

template = {
    col: X_train_bal[col].mode().iloc[0] if col in cat_cols else float(X_train_bal[col].median())
    for col in features
}
grid_df = pd.DataFrame([template] * CC.size)[features]
grid_df["cibil_score"] = CC.ravel()
grid_df["loan_term"]   = TT.ravel()
ZZ = final_model.predict_proba(grid_df)[:, 1].reshape(CC.shape)

fig, ax = plt.subplots(figsize=(9.5, 5.8))
cf = ax.contourf(CC, TT, ZZ, levels=np.linspace(0, 1, 21), cmap="viridis", alpha=0.88)
cs = ax.contour(CC, TT, ZZ, levels=[0.50], colors="white", linestyles="--", linewidths=2.2)
ax.clabel(cs, fmt={0.50: "P = 0.50"}, fontsize=9.5, inline=True)

if fp_mask.any():
    ax.scatter(
        X_test.loc[fp_mask, "cibil_score"], X_test.loc[fp_mask, "loan_term"],
        c=PALETTE_REJECTED, marker="^", s=95, edgecolors="white", linewidth=1.0,
        zorder=5, label=f"False Positives (n={int(fp_mask.sum())})",
    )
if fn_mask.any():
    ax.scatter(
        X_test.loc[fn_mask, "cibil_score"], X_test.loc[fn_mask, "loan_term"],
        c=PALETTE_AMBER, marker="v", s=95, edgecolors="#0f172a", linewidth=1.0,
        zorder=5, label=f"False Negatives (n={int(fn_mask.sum())})",
    )

fig.colorbar(cf, ax=ax, pad=0.02, label="Predicted P(Approved)")
ax.set_xlabel("CIBIL Score")
ax.set_ylabel("Loan Term (years)")
ax.set_title("Approval Probability Contour and Held-Out Misclassifications", pad=12)
ax.grid(alpha=0.18, linestyle=":")
if fp_mask.any() or fn_mask.any():
    ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.savefig(IMAGE_DIR / "13_decision_boundary_2d.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Error Analysis Insights:**
# The 7 False Positives fall cleanly into two actionable underwriting regimes rather than random noise:
# 1. **High-CIBIL, High-Leverage Exceptions (3 of 7: rows `2856`, `348`, `1950`):** Strong credit scores (`587–674`) drive high confidence (`0.82–0.99`), yet all three request loans of **3.50× to 3.78× annual income** (far above the `2.88×` median for True Negatives) and two hold zero residential collateral.
# 2. **Sub-550 CIBIL, Short-Term Loans (4 of 7: rows `1475`, `1174`, `2962`, `2643`):** Weak credit scores (`346–507`) paired with **2–4 year terms** pull the FP median term down to `4.0 years` (vs. `12.0 years` for True Negatives). Notice how the contour plot's yellow approval plateau extends into this exact bottom-left corner (`loan_term <= 4`).
# 3. **Mitigation Takeaway:** Raising the approval cutoff modestly (e.g., to `0.60`) immediately eliminates borderline row `2643` (`P = 0.51`), while catching the remaining 6 high-confidence exceptions (`0.82–0.99`) motivates engineered affordability ratios (`loan_to_income`, `total_assets_to_loan`) and manual-review guardrails.
#
# ## 2.7 Permutation Feature Importance & Final Conclusions
#
# **Permutation Feature Importance** measures each feature's true generalization impact on `X_test` across $K = 10$ shuffles without retraining:
#
# $$\text{Importance}_j = s_{\text{base}} - \frac{1}{K} \sum_{k=1}^{K} s_{k, j}$$

# %%
# Figure 14: Permutation Feature Importance (Test Set F1 Drop)
perm = permutation_importance(
    final_model, X_test, y_test, n_repeats=10,
    random_state=RANDOM_STATE, scoring="f1", n_jobs=-1,
)
imp_df = pd.DataFrame({
    "Mean F1 drop": perm.importances_mean,
    "Std":          perm.importances_std,
}, index=X_test.columns).sort_values("Mean F1 drop", ascending=True)

bar_pal = sns.color_palette("viridis", n_colors=len(imp_df))
fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.barh(
    imp_df.index, imp_df["Mean F1 drop"], xerr=imp_df["Std"],
    color=bar_pal, edgecolor="#1e293b", linewidth=0.45,
    capsize=3.5, error_kw={"ecolor": PALETTE_SLATE, "elinewidth": 1.2},
)
x_pad = max(0.008, imp_df["Mean F1 drop"].max() * 0.02)
for idx, (val, sd) in enumerate(zip(imp_df["Mean F1 drop"], imp_df["Std"])):
    ax.text(max(val, 0) + sd + x_pad, idx, f"{val:.4f} ± {sd:.4f}",
            va="center", fontsize=8.5, fontweight="semibold")
ax.set_xlim(min(0, imp_df["Mean F1 drop"].min() - 0.02),
            (imp_df["Mean F1 drop"] + imp_df["Std"]).max() * 1.28)
ax.set_title("Permutation Feature Importance on Test Set (F1 Drop)")
ax.set_xlabel("Mean F1 drop (± 1 std across 10 repeats)")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "14_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

display(style_table(
    imp_df.sort_values("Mean F1 drop", ascending=False).round(4),
    caption="Permutation Feature Importance (Held-Out Test Set)",
    precision=4,
    gradient_cols=["Mean F1 drop"],
    cmap="Blues",
))

top_feature = imp_df["Mean F1 drop"].idxmax()
print("=== Final Model Summary Verification ===")
print(f"Dataset size          : {len(df):,} rows, {len(features)} predictive features")
print(f"Balanced train / test : {len(y_train_bal):,} (50/50) / {len(y_test):,} (62.2/37.8 real prior)")
print(f"Top 3 tuned models    : {', '.join(top3)}")
print(f"Selected model        : {final_name}")
print(f"Test Accuracy         : {metrics['accuracy']:.4f}")
print(f"Test Precision        : {metrics['precision']:.4f}")
print(f"Test Recall           : {metrics['recall']:.4f}")
print(f"Test F1               : {metrics['f1']:.4f}")
print(f"Test ROC-AUC / PR-AUC : {metrics['roc_auc']:.4f} / {metrics['pr_auc']:.4f}")
print(f"Dominant predictor    : {top_feature} (mean F1 drop = {imp_df.loc[top_feature, 'Mean F1 drop']:.4f})")

# %% [markdown]
# **Feature Importance Findings:**
# - **Credit Bureau Dominance:** Shuffling `cibil_score` collapses test F1 by **`0.3398 ± 0.0091`**—over **10× larger** than any other feature.
# - **Learned Affordability Interactions:** `loan_term` (`0.0317 ± 0.0043`), `loan_amount` (`0.0165 ± 0.0040`), and `income_annum` (`0.0100 ± 0.0022`) rank #2–#4, proving the stacking ensemble combines `loan_amount` and `income_annum` jointly despite their near-zero univariate correlations in Section 1.4.
# - **Low Marginal Weight of Demographics & Individual Assets:** `luxury_assets_value` (`0.0026`) and the remaining asset/demographic features (`<= 0.0000`) contribute minimal marginal F1 drop once core credit and affordability signals are present.
#
# ### Final Conclusions, Limitations & Future Work
#
# **Key Strengths**
# - **Leak-Free Balanced Data Engineering:** Deterministic domain cleaning, training-only 50/50 random undersampling (`BalancedStratifiedKFold` + `2,580` real balanced training rows), and an embedded `ColumnTransformer` prevent data leakage while preserving an untouched `854`-row real-prior test evaluation.
# - **Rigorous Model Comparison & Selection:** Across 6 candidate model families, tree-based learners outperform smooth/distance classifiers by `3.5–6.3` F1 points, and the tuned **Stacking Meta-Classifier** wins 5-fold CV (`0.9829 F1`, `0.9975 ROC-AUC`) while achieving **98.13% accuracy**, **0.9868 precision**, **0.9831 recall**, **0.9849 F1**, **0.9987 ROC-AUC**, and **0.9992 PR-AUC** on the held-out test set.
# - **Balanced Risk Profile & Interpretability:** 50/50 training yields a symmetric error profile (`FPR = 2.17%` vs. `FNR = 1.69%`; `7` FP vs. `9` FN), and error analysis + permutation importance pinpoint exact underwriting drivers and edge-case failure regimes.
#
# **Limitations & Future Work**
# - **Explicit Ratio Engineering:** Adding domain ratios (`loan_to_income`, `total_assets_to_loan`, annual debt-service ratio) inside a custom transformer should help separate the 3 high-CIBIL, high-leverage false positives.
# - **Risk-Tier Policy & Probability Calibration:** Pairing calibrated probabilities (`CalibratedClassifierCV`) with a three-tier underwriting policy (auto-approve, manual review for sub-550 short-term or `> 3.5×` leverage loans, auto-reject) directly addresses the remaining 6 high-confidence false positives.
# - **Bureau Dependency & Sampling Variance:** Heavy reliance on `cibil_score` warrants fallback modeling for thin-file applicants, and evaluating on larger external credit cohorts would tighten third-decimal confidence intervals.
#
# ## 2.8 Export Trained Models & Evaluation Artifacts
#
# We serialize the final selected **Stacking Meta-Classifier** (`loan_pipeline.joblib`) alongside all three tuned individual base pipelines (`decision_tree_pipeline.joblib`, `gradient_boosting_pipeline.joblib`, `random_forest_pipeline.joblib`) and their evaluation metadata into `model/`, then reload each artifact to verify bit-for-bit prediction parity.

# %%
# Export final stacking pipeline, all 3 tuned base pipelines, and evaluation metadata
exported_pipelines = {
    "loan_pipeline.joblib": final_model,
    **{f"{slug(name)}_pipeline.joblib": pipe for name, pipe in tuned_estimators.items()},
}
for filename, pipe in exported_pipelines.items():
    joblib.dump(pipe, MODEL_DIR / filename)

metrics_payload = {
    "model": final_name,
    "training_strategy": "random_undersampling_50_50",
    **{k: round(float(v), 4) for k, v in metrics.items()},
}
with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

with open(MODEL_DIR / "feature_order.json", "w", encoding="utf-8") as f:
    json.dump(features, f)

cv_results.to_csv(MODEL_DIR / "cv_results.csv")
cv_compare.join(test_compare, rsuffix=" (test)").to_csv(MODEL_DIR / "model_comparison.csv")

# Sanity-check: reload every saved pipeline and verify identical probabilities on held-out samples
check_slice = X_test.iloc[:5]
print("Reload parity check (first 5 held-out test rows):")
for filename, orig_pipe in exported_pipelines.items():
    reloaded = joblib.load(MODEL_DIR / filename)
    orig_probs = orig_pipe.predict_proba(check_slice)[:, 1]
    reload_probs = reloaded.predict_proba(check_slice)[:, 1]
    assert np.allclose(orig_probs, reload_probs, atol=1e-12), f"Mismatch in {filename}"
    print(f"  [OK] {filename:34s} | mean P(Approved) = {reload_probs.mean():.4f}")

print(f"\nExported files in {MODEL_DIR}:")
for p in sorted(MODEL_DIR.iterdir()):
    print(f"  {p.name:34s} ({p.stat().st_size / 1024:7.1f} KB)")

