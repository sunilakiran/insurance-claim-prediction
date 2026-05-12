# 🏥 Predicting Insurance Claim Amounts

A machine learning project to estimate medical insurance charges based on personal data such as age, BMI, smoking status, and region — using Linear Regression.

---

## 📋 Project Overview

Insurance companies need to accurately estimate claim amounts to set fair premiums. This project builds a **Linear Regression model** that predicts medical insurance charges based on a customer's personal information, and analyzes how key factors like BMI, age, and smoking status drive costs up or down.

---

## 🗂️ Dataset

**File:** `insurance.csv`

**Source:** [Kaggle — Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance)

**Size:** 1,338 records × 7 columns

| Feature | Type | Description |
|---|---|---|
| age | Numerical | Age of the customer |
| sex | Categorical | Male / Female |
| bmi | Numerical | Body Mass Index |
| children | Numerical | Number of dependents |
| smoker | Categorical | Yes / No |
| region | Categorical | Northeast, Northwest, Southeast, Southwest |
| **charges** | **Numerical** | **Target — Medical insurance cost (USD)** |

---

## 🛠️ Tools & Libraries

```
Python 3
├── pandas          — data loading and manipulation
├── numpy           — numerical operations
├── matplotlib      — plotting charts
├── seaborn         — heatmaps and styled plots
└── scikit-learn    — encoding, scaling, model, evaluation
```

---

## ⚙️ Project Pipeline

### Step 1 — Data Exploration
- Dataset shape: **1,338 rows × 7 columns**
- No missing values found
- Target variable `charges` is right-skewed (log transformation applied for visualization)

### Step 2 — Visualizations

**BMI vs Charges**
- Scatter plot colored by smoking status
- Bar chart of average charges by BMI category (Underweight / Normal / Overweight / Obese)

**Age vs Charges**
- Scatter plot showing clear upward trend with age
- Smokers form a separate high-cost cluster at every age

**Smoking Status vs Charges**
- Box plot, bar chart, and pie chart
- Smokers pay significantly more than non-smokers on average

**Correlation Heatmap**
- Shows which features are most correlated with charges
- Smoking status has the strongest correlation

### Step 3 — Encoding Categorical Features

**Label Encoding** → used for binary columns
```
sex    → female = 0, male = 1
smoker → no = 0,     yes  = 1
```

**One-Hot Encoding** → used for `region` (4 categories)
```
region → region_northeast | region_northwest | region_southeast | region_southwest
```

### Step 4 — Train / Test Split & Scaling
- Split ratio: **80% training / 20% testing**
- `StandardScaler` applied to normalize all features
- Random state = 42 for reproducibility

### Step 5 — Model Training & Evaluation
- Model: **Linear Regression**
- Evaluated using MAE, RMSE, and R² score
- 5-fold cross-validation performed for reliability

---

## 📊 Results

### Model Performance

| Metric | Value | Meaning |
|---|---|---|
| MAE (Mean Absolute Error) | ~$4,000 | Average prediction error in dollars |
| RMSE (Root Mean Squared Error) | ~$6,000 | Penalizes large errors more heavily |
| R² Score | ~0.75–0.78 | Model explains ~75–78% of charge variation |

### Cross-Validation (5-Fold)

| Metric | Mean | Std Dev |
|---|---|---|
| R² | ~75% | ± ~2% |
| RMSE | ~$6,000 | ± ~$300 |

---

## 📌 Feature Coefficients

| Feature | Impact |
|---|---|
| smoker | ↑ Increases charges the most — by far |
| age | ↑ Increases charges with every year |
| bmi | ↑ Higher BMI = higher charges |
| children | ↑ Slightly increases charges |
| sex | Minimal impact |
| region | Minimal impact |

---

## 💡 Key Insights

**1. Smoking is the #1 cost driver**
Smokers pay approximately **4× more** than non-smokers. Smoking combined with obesity creates the highest-risk, highest-cost group.

**2. Age increases charges consistently**
Older customers always pay more. The scatter plot shows three distinct cost bands — likely driven by the interaction between age and smoking status.

**3. BMI matters — especially above 30**
Obese customers (BMI > 30) have noticeably higher average charges compared to normal-weight customers.

**4. Region and gender have little effect**
Geography and sex contribute very little to the final charge amount — the model's coefficients for these features are close to zero.

**5. Linear Regression has limitations**
The residuals plot shows the model underpredicts very high charges. A more complex model (Random Forest, Gradient Boosting) would improve performance on extreme cases.

---

## 📁 Project Structure

```
insurance-claim-prediction/
│
├── insurance.csv                        ← Raw dataset
├── insurance_claim_prediction_colab.py  ← Full Colab code (16 cells)
├── README.md                            ← This file
│
└── charts/
    ├── charges_distribution.png         ← Target variable distribution
    ├── bmi_vs_charges.png               ← BMI impact on charges
    ├── age_vs_charges.png               ← Age impact on charges
    ├── smoking_vs_charges.png           ← Smoking status vs charges
    ├── correlation_heatmap.png          ← Feature correlation heatmap
    ├── actual_vs_predicted.png          ← Model predictions vs actual
    └── coefficients.png                 ← Feature coefficient chart
```

---

## 🚀 How to Run

1. Open [Google Colab](https://colab.research.google.com)
2. Create a new notebook
3. Copy and paste cells from `insurance_claim_prediction_colab.py` one by one
4. Run **Cell 1** first (imports)
5. Upload `insurance.csv` when prompted in **Cell 2**
6. Run all remaining cells in order

---

