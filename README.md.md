# 🌐 Task 4: Real-World Data Project — Finance, Health & Retail
### Internship Task #4 — Data Science

---

## 📁 Project Structure
```
DS-Internship-Task-4/
├── realworld_analysis.py      # Full end-to-end pipeline (all 3 domains)
├── task4_stock_data.csv       # Finance: 365-day stock prices
├── task4_health_data.csv      # Health: 800 patient records
├── task4_retail_data.csv      # Retail: 1,000 store transactions
├── task4_dashboard.png        # 15-panel master dashboard
└── README.md                  # This file
```

---

## 🎯 Objective
Apply data science skills in **three real-world domains** — Finance, Health, and Retail — performing end-to-end analysis and prediction on domain-specific datasets.

---

## 🛠️ Tools & Libraries
| Library | Purpose |
|---|---|
| **Pandas / NumPy** | Data generation, manipulation |
| **Matplotlib / Seaborn** | 15-panel visualization dashboard |
| **Scikit-learn** | ML models (Random Forest + Linear Regression) |
| **SciPy** | Statistical analysis, KDE, regression |

---

## 📈 DOMAIN 1: Finance — Stock Market Analysis

### Dataset
- **4 companies**: TECH_CO, BANK_CO, HEALTH_CO, RETAIL_CO
- **365 trading days** of simulated stock prices using Geometric Brownian Motion (GBM)

### Analysis
- Normalized performance comparison across all 4 stocks
- Moving Average crossover strategy (MA-20 vs MA-50) — Bullish/Bearish signals
- Daily returns distribution with normality test
- Inter-stock correlation matrix

### Key Results
| Metric | Value |
|---|---|
| TECH_CO Annual Return | +20.4% |
| Best Performer | TECH_CO |
| Avg Daily Volatility | ~1.8%/day |
| Sharpe Ratio (approx) | Calculated in dashboard |

### Key Insight
- **MA-20 crossing above MA-50** signals buy opportunities (Bullish zone)
- **TECH_CO** shows highest return with moderate volatility

---

## 🏥 DOMAIN 2: Health — Patient Heart Risk Prediction

### Dataset
- **800 patients**, 8 clinical features
- Target: **Heart Disease Risk** (binary classification)

| Feature | Description |
|---|---|
| Age | Patient age (25–80) |
| BMI | Body Mass Index |
| Blood_Pressure | Systolic blood pressure (mmHg) |
| Cholesterol | Total cholesterol (mg/dL) |
| Glucose | Fasting blood glucose (mg/dL) |
| Smoker | 1 = smoker, 0 = non-smoker |
| Exercise | None / Light / Moderate / Intense |
| Heart_Risk | 1 = at risk, 0 = healthy |

### ML Model: Random Forest Classifier
- **Accuracy: 95.6%**
- Train/Test split: 80/20

### Top Risk Factors (Feature Importance)
1. 🔴 Smoking status
2. 🔴 Blood Pressure
3. 🟡 Cholesterol
4. 🟡 Age
5. 🟢 BMI

### Key Insights
- Obese patients have **3x higher** heart risk than normal BMI
- Risk increases sharply after **age 55**
- Smokers show **significantly higher** cholesterol AND blood pressure

---

## 🛒 DOMAIN 3: Retail — Sales Forecasting

### Dataset
- **1,000 store records** across 6 departments and 3 store types

| Feature | Description |
|---|---|
| Department | Electronics, Groceries, Clothing, Furniture, Pharmacy, Toys |
| Store_Type | Urban, Suburban, Rural |
| Footfall | Daily customer count |
| Promo_Active | 1 = promotion running, 0 = no promotion |
| Sales | Total daily sales ($) |
| Satisfaction | Customer satisfaction (1–5) |

### ML Model: Linear Regression (Sales Prediction)
- **RMSE: $2,183**
- Key predictors: Footfall, Promo_Active, Loyalty_Points

### Key Insights
- **Promotions increase sales by ~15–20%** across all store types
- **Furniture** has the highest average sales ($6,000+)
- **Footfall** has strong positive correlation with revenue (r ≈ 0.45)
- **Urban stores** consistently outperform suburban and rural

---

## 📊 Dashboard Overview (15 Charts)

| # | Domain | Chart |
|---|---|---|
| 1 | Finance | Normalized stock performance comparison |
| 2 | Health | Heart risk rate by age group |
| 3 | Retail | Avg sales by department |
| 4 | Finance | TECH_CO moving averages (MA-20/50) |
| 5 | Health | Feature importance — heart risk |
| 6 | Retail | Promo vs No-Promo sales by store type |
| 7 | Finance | Daily returns distribution + KDE |
| 8 | Health | BMI category vs heart risk |
| 9 | Retail | Monthly sales trend |
| 10 | Finance | Stock return correlation heatmap |
| 11 | Health | Cholesterol vs BP scatter (smokers) |
| 12 | Retail | Footfall vs sales scatter + trend |
| 13 | Finance | Finance KPI summary |
| 14 | Health | Health KPI summary |
| 15 | Retail | Retail KPI summary |

---

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
python realworld_analysis.py
```

---

## 🏆 Summary of Results

| Domain | Model | Performance |
|---|---|---|
| Finance | GBM Simulation + MA Signals | TECH_CO +20.4% return |
| Health | Random Forest Classifier | **95.6% Accuracy** |
| Retail | Linear Regression | RMSE = $2,183 |
