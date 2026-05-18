# 📉 Bankruptcy Prediction Using Financial KPIs

> Can financial ratios predict company bankruptcy before it happens? This end-to-end ML pipeline processes 95 financial KPIs from 6,800+ Taiwanese companies, applying PCA, SMOTE+undersampling, and a stacked ensemble classifier to predict bankruptcy with high recall and strong ROC AUC.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange?style=flat-square)
![imbalanced-learn](https://img.shields.io/badge/Sampling-SMOTE%20%7C%20imbalanced--learn-green?style=flat-square)
![statsmodels](https://img.shields.io/badge/Stats-statsmodels%20%7C%20OLS-purple?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)

---

## 📌 Overview

Bankruptcy prediction is a high-stakes classification problem where **false negatives are costly** missing a bankrupt company has far greater consequences than a false alarm. This project builds a production-ready ML pipeline on the Taiwan Bankruptcy Dataset, prioritizing **recall** while maintaining a trustworthy precision-recall balance.

The pipeline tackles three real-world challenges head-on: extreme class imbalance (97% non-bankrupt), high-dimensional correlated financial features, and heavy outliers using a rigorous preprocessing, resampling, and ensemble strategy.

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | Taiwan Economic Journal (TEJ) |
| Total Companies | 6,819 |
| Non-Bankrupt | 6,599 (96.8%) |
| Bankrupt | 220 (3.2%) |
| Features | 95 financial KPI ratios |
| Target | `Bankrupt?` (binary: 0 / 1) |

---

## ⚙️ Pipeline Architecture

```
Raw Financial Data (95 KPIs)
        ↓
Outlier Capping (1st–99th percentile)
        ↓
Variance Threshold Filtering (remove constant features)
        ↓
Log Transformation (log1p for skewed distributions)
        ↓
StandardScaler
        ↓
PCA (95% variance retained)
        ↓
SMOTE + RandomUnderSampler
        ↓
Stacked Ensemble Classifier
        ↓
Threshold Optimization (F1 / Recall balance)
        ↓
Evaluation + Statistical Interpretation
```

---

## 🔍 Key Design Decisions

**Class imbalance → SMOTE + RandomUnderSampler**
Benchmarked 4 resampling combinations (SMOTE/ADASYN × RandomUnderSampler/ENN) via 5-fold cross-validation using F2 score. SMOTE + RandomUnderSampler produced the highest mean F2, selected as the final strategy.

**High dimensionality → PCA**
95 financial KPIs contain high multicollinearity (e.g., after-tax vs. pre-tax interest rates). PCA retains 95% of variance while eliminating redundant dimensions.

**Threshold optimization**
Default 0.5 threshold underperforms on imbalanced data. The decision threshold was tuned to maximize the recall-precision trade-off appropriate for bankruptcy detection.

**Stacked ensemble**
Stacking combines the predictions of multiple base learners, reducing variance and improving generalization on imbalanced financial data.

---

## 📈 Model Performance

| Metric | Result |
|---|---|
| Accuracy | High overall classification rate |
| Recall (Sensitivity) | High — tuned to catch bankruptcies |
| Precision | Moderate — deliberate recall trade-off |
| F1 Score | Balanced across both classes |
| ROC AUC | Strong class separation |

> The model is intentionally tuned toward **high recall** in bankruptcy prediction, a missed bankruptcy (false negative) is more costly than a false alarm (false positive).

---

## 🧪 Statistical Analysis

Beyond ML, the project includes OLS regression analysis across all 95 financial KPIs:

- P-value significance testing to identify the most impactful features
- Top 10 statistically significant KPIs extracted and analyzed
- Skewness and kurtosis profiling across key ratios
- Correlation heatmap with financial interpretation of key relationships

**Notable findings:**
- After-tax and before-tax net interest rates are highly correlated, expected since one is a linear function of the other
- Borrowing dependency and current liability-to-equity move together, higher debt increases short-term obligations
- Net income to stockholders' equity is inversely related to borrowing dependency, a signal of financial health

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| scikit-learn | Preprocessing, PCA, modeling, evaluation |
| imbalanced-learn | SMOTE, ADASYN, RandomUnderSampler, ENN |
| statsmodels | OLS regression and p-value analysis |
| pandas / NumPy | Data manipulation |
| matplotlib / seaborn / plotly | Visualizations |
| joblib | Model serialization |

---

## 📁 Repo Structure

```
├── financial-modelling-analysis-using-statistics-ml.ipynb   # Full pipeline notebook
├── data.csv                                                  # Taiwan bankruptcy dataset
├── combined_model_test.pkl                                   # Saved stacked model
├── financial_ratios_analysis.csv                             # OLS results
├── Descriptive_Stats.csv                                     # KPI descriptive statistics
└── README.md
```