import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 65)
print("  TASK 4: REAL-WORLD DATA PROJECT — FINANCE, HEALTH & RETAIL")
print("=" * 65)

np.random.seed(42)

# ============================================================
# DOMAIN 1: FINANCE — Stock Price Analysis & Prediction
# ============================================================
print("\n[FINANCE] Generating stock data...")
days = 365
dates = pd.date_range('2024-01-01', periods=days, freq='B')  # business days
companies = {
    'TECH_CO':  {'start': 150, 'vol': 0.018, 'drift': 0.0005},
    'BANK_CO':  {'start': 85,  'vol': 0.012, 'drift': 0.0003},
    'HEALTH_CO':{'start': 220, 'vol': 0.015, 'drift': 0.0004},
    'RETAIL_CO':{'start': 60,  'vol': 0.020, 'drift': 0.0002},
}
stock_data = {}
for ticker, params in companies.items():
    returns = np.random.normal(params['drift'], params['vol'], len(dates))
    prices  = [params['start']]
    for r in returns[1:]:
        prices.append(prices[-1] * (1 + r))
    stock_data[ticker] = np.array(prices)

df_stock = pd.DataFrame(stock_data, index=dates[:len(stock_data['TECH_CO'])])
df_stock.index.name = 'Date'

# Moving averages & signals for TECH_CO
df_stock['MA20']  = df_stock['TECH_CO'].rolling(20).mean()
df_stock['MA50']  = df_stock['TECH_CO'].rolling(50).mean()
df_stock['Daily_Return'] = df_stock['TECH_CO'].pct_change() * 100
df_stock['Volatility_20'] = df_stock['Daily_Return'].rolling(20).std()

print(f"  Stock data: {len(df_stock)} trading days, {len(companies)} companies")
print(f"  TECH_CO: Start=${df_stock['TECH_CO'].iloc[0]:.2f}  End=${df_stock['TECH_CO'].iloc[-1]:.2f}  Return={((df_stock['TECH_CO'].iloc[-1]/df_stock['TECH_CO'].iloc[0])-1)*100:.1f}%")

# ============================================================
# DOMAIN 2: HEALTH — Patient Risk Analysis
# ============================================================
print("\n[HEALTH] Generating patient data...")
n_patients = 800
age_h       = np.random.randint(25, 80, n_patients)
bmi         = np.clip(np.random.normal(27, 5, n_patients), 16, 45).round(1)
blood_press = np.clip(np.random.normal(125, 18, n_patients), 90, 200).round(0).astype(int)
cholesterol = np.clip(np.random.normal(210, 40, n_patients), 130, 320).round(0).astype(int)
glucose     = np.clip(np.random.normal(105, 25, n_patients), 70, 250).round(0).astype(int)
smoker      = np.random.choice([0,1], n_patients, p=[0.75, 0.25])
exercise    = np.random.choice(['None','Light','Moderate','Intense'], n_patients, p=[0.20,0.30,0.35,0.15])
gender_h    = np.random.choice(['Male','Female'], n_patients, p=[0.52,0.48])

# Heart disease risk (realistic logic)
risk_score = (
    0.03*(age_h - 25)/55 +
    0.02*(bmi > 30).astype(float) +
    0.02*((blood_press > 140).astype(float)) +
    0.015*((cholesterol > 240).astype(float)) +
    0.03*(smoker) +
    0.02*(glucose > 125).astype(float) -
    0.01*(exercise == 'Intense').astype(float) +
    np.random.normal(0, 0.04, n_patients)
)
risk_score  = np.clip(risk_score, 0.01, 0.95)
heart_risk  = (risk_score > 0.12).astype(int)

df_health = pd.DataFrame({
    'Age': age_h, 'Gender': gender_h, 'BMI': bmi,
    'Blood_Pressure': blood_press, 'Cholesterol': cholesterol,
    'Glucose': glucose, 'Smoker': smoker, 'Exercise': exercise,
    'Heart_Risk': heart_risk, 'Risk_Score': risk_score.round(3)
})
df_health['BMI_Category'] = pd.cut(df_health['BMI'], bins=[0,18.5,25,30,100],
                                    labels=['Underweight','Normal','Overweight','Obese'])
df_health['Age_Group'] = pd.cut(df_health['Age'], bins=[24,35,45,55,65,80],
                                 labels=['25-35','36-45','46-55','56-65','66-80'])
print(f"  Patients: {n_patients}, Heart Risk Rate: {heart_risk.mean()*100:.1f}%")

# ============================================================
# DOMAIN 3: RETAIL — Sales Forecasting & Customer Segmentation
# ============================================================
print("\n[RETAIL] Generating retail data...")
n_ret = 1000
departments = ['Electronics','Groceries','Clothing','Furniture','Pharmacy','Toys']
dept        = np.random.choice(departments, n_ret, p=[0.20,0.25,0.18,0.12,0.15,0.10])
store_type  = np.random.choice(['Urban','Suburban','Rural'], n_ret, p=[0.45,0.35,0.20])
footfall    = np.random.randint(100, 1200, n_ret)
promo       = np.random.choice([0,1], n_ret, p=[0.60,0.40])

base_sales  = {'Electronics':4500,'Groceries':1800,'Clothing':2200,'Furniture':6000,'Pharmacy':1200,'Toys':900}
sales       = np.array([base_sales[d] for d in dept])
sales       = (sales * np.random.uniform(0.6,1.5,n_ret)
               + footfall * np.random.uniform(2,6,n_ret)
               + promo * np.random.uniform(300,800,n_ret)).round(0).astype(int)

cust_age    = np.random.randint(18, 70, n_ret)
loyalty_pts = np.random.randint(0, 5000, n_ret)
satisfaction= np.random.choice([1,2,3,4,5], n_ret, p=[0.05,0.10,0.20,0.40,0.25])
returns_r   = np.random.choice([0,1], n_ret, p=[0.88,0.12])
month_r     = np.random.choice(range(1,13), n_ret)

df_retail = pd.DataFrame({
    'Department': dept, 'Store_Type': store_type,
    'Footfall': footfall, 'Promo_Active': promo,
    'Sales': sales, 'Cust_Age': cust_age,
    'Loyalty_Points': loyalty_pts, 'Satisfaction': satisfaction,
    'Returned': returns_r, 'Month': month_r
})
df_retail['Sales_Category'] = pd.qcut(df_retail['Sales'],
                                       q=3, labels=['Low','Medium','High'])
print(f"  Retail records: {n_ret}, Avg Sales: ${df_retail['Sales'].mean():,.0f}")

# ============================================================
# ML: HEALTH RISK PREDICTION
# ============================================================
features_h = ['Age','BMI','Blood_Pressure','Cholesterol','Glucose','Smoker']
X_h = df_health[features_h]
y_h = df_health['Heart_Risk']
X_tr, X_te, y_tr, y_te = train_test_split(X_h, y_h, test_size=0.2, random_state=42)
rf_h = RandomForestClassifier(n_estimators=100, random_state=42)
rf_h.fit(X_tr, y_tr)
health_acc = accuracy_score(y_te, rf_h.predict(X_te))
feat_imp_h = pd.Series(rf_h.feature_importances_, index=features_h).sort_values(ascending=False)
print(f"\n[ML] Health Risk Model Accuracy: {health_acc*100:.1f}%")

# ML: RETAIL SALES REGRESSION
features_r = ['Footfall','Promo_Active','Loyalty_Points','Cust_Age']
X_r = df_retail[features_r]; y_r = df_retail['Sales']
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_r, y_r, test_size=0.2, random_state=42)
lr = LinearRegression(); lr.fit(X_tr2, y_tr2)
rmse = np.sqrt(mean_squared_error(y_te2, lr.predict(X_te2)))
print(f"[ML] Retail Sales Regression RMSE: ${rmse:,.0f}")

# ============================================================
# MASTER VISUALIZATION DASHBOARD
# ============================================================
C = {'p':'#1A3C5E','s':'#2E86AB','a':'#A8DADC','bg':'#F5F9FC','dk':'#0D1F2D',
     'r':'#E63946','o':'#F4A261','g':'#2D6A4F','pu':'#6A4C93','teal':'#148F77',
     'gold':'#D4AC0D','gr':'#95A5A6','fin':'#1A3C5E','hlt':'#1A7A4A','ret':'#7D2E68'}

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

fig = plt.figure(figsize=(22, 32))
fig.patch.set_facecolor(C['bg'])

# Header
fig.text(0.5, 0.993, '🌐 Real-World Data Project: Finance · Health · Retail',
         fontsize=28, fontweight='bold', ha='center', va='top', color=C['dk'])
fig.text(0.5, 0.978,
         'Domain 1: Stock Market Analysis  |  Domain 2: Patient Heart Risk  |  Domain 3: Retail Sales Forecasting',
         fontsize=12.5, ha='center', va='top', color=C['s'])

# Domain labels (colored banners)
for x, label, col in [(0.17,'📈 FINANCE',C['fin']),(0.50,'🏥 HEALTH',C['hlt']),(0.83,'🛒 RETAIL',C['ret'])]:
    fig.text(x, 0.965, label, fontsize=14, fontweight='bold', ha='center', color=col,
             bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=col, linewidth=2))

gs = GridSpec(5, 3, figure=fig, hspace=0.48, wspace=0.33,
              top=0.955, bottom=0.025, left=0.06, right=0.97)

# ── ROW 1 ───────────────────────────────────────────────────

# F1: Stock Price Trend
ax = fig.add_subplot(gs[0, 0])
colors_stock = [C['fin'], C['r'], C['g'], C['gold']]
for ticker, col in zip(companies.keys(), colors_stock):
    normalized = df_stock[ticker] / df_stock[ticker].iloc[0] * 100
    ax.plot(df_stock.index, normalized, lw=1.8, label=ticker.replace('_CO',''), color=col, alpha=0.9)
ax.axhline(100, color=C['gr'], ls='--', lw=1, alpha=0.7, label='Baseline')
ax.set_title('📈 Stock Price Performance (Normalized)', fontsize=10.5, fontweight='bold', color=C['fin'])
ax.set_ylabel('Index (Base=100)'); ax.legend(fontsize=7.5, ncol=2); ax.set_facecolor('#fff')
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%b'))

# H1: Heart Risk by Age Group
ax = fig.add_subplot(gs[0, 1])
risk_age = df_health.groupby('Age_Group', observed=True)['Heart_Risk'].mean() * 100
bars = ax.bar(risk_age.index, risk_age.values,
              color=[C['g'],C['gold'],C['o'],C['r'],C['r']], edgecolor='white')
for b, v in zip(bars, risk_age.values):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.5, f'{v:.1f}%',
            ha='center', fontsize=9, fontweight='bold')
ax.set_title('🏥 Heart Risk Rate by Age Group', fontsize=10.5, fontweight='bold', color=C['hlt'])
ax.set_ylabel('Risk Rate (%)'); ax.set_xlabel('Age Group'); ax.set_facecolor('#fff')

# R1: Sales by Department
ax = fig.add_subplot(gs[0, 2])
dept_sales = df_retail.groupby('Department')['Sales'].mean().sort_values()
ret_colors = [C['ret'],C['pu'],C['s'],C['o'],C['g'],C['gold']]
bars_r = ax.barh(dept_sales.index, dept_sales.values/1000, color=ret_colors, edgecolor='white')
for b, v in zip(bars_r, dept_sales.values/1000):
    ax.text(b.get_width()+0.05, b.get_y()+b.get_height()/2, f'${v:.1f}K', va='center', fontsize=8.5)
ax.set_title('🛒 Avg Sales by Department', fontsize=10.5, fontweight='bold', color=C['ret'])
ax.set_xlabel('Avg Sales ($K)'); ax.set_facecolor('#fff')

# ── ROW 2 ───────────────────────────────────────────────────

# F2: Moving Averages
ax = fig.add_subplot(gs[1, 0])
ax.plot(df_stock.index, df_stock['TECH_CO'], color=C['a'], lw=1.2, alpha=0.8, label='TECH_CO')
ax.plot(df_stock.index, df_stock['MA20'],    color=C['o'], lw=1.8, ls='--', label='MA-20')
ax.plot(df_stock.index, df_stock['MA50'],    color=C['r'], lw=1.8, ls='--', label='MA-50')
ax.fill_between(df_stock.index, df_stock['MA20'], df_stock['MA50'],
                where=df_stock['MA20']>df_stock['MA50'], alpha=0.15, color=C['g'], label='Bullish')
ax.fill_between(df_stock.index, df_stock['MA20'], df_stock['MA50'],
                where=df_stock['MA20']<=df_stock['MA50'], alpha=0.15, color=C['r'], label='Bearish')
ax.set_title('📈 TECH_CO — Moving Averages (20 & 50)', fontsize=10.5, fontweight='bold', color=C['fin'])
ax.set_ylabel('Price ($)'); ax.legend(fontsize=7.5, ncol=3); ax.set_facecolor('#fff')
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%b'))

# H2: Feature Importance
ax = fig.add_subplot(gs[1, 1])
colors_fi = [C['r'] if i==0 else C['g'] if i==1 else C['s'] for i in range(len(feat_imp_h))]
brs = ax.barh(feat_imp_h.index[::-1], feat_imp_h.values[::-1], color=colors_fi[::-1], edgecolor='white')
for b, v in zip(brs, feat_imp_h.values[::-1]):
    ax.text(b.get_width()+0.002, b.get_y()+b.get_height()/2, f'{v:.3f}', va='center', fontsize=8.5)
ax.set_title(f'🏥 Heart Risk — Feature Importance (Acc={health_acc*100:.1f}%)', fontsize=10.5, fontweight='bold', color=C['hlt'])
ax.set_xlabel('Importance Score'); ax.set_facecolor('#fff')

# R2: Sales by Store Type + Promo
ax = fig.add_subplot(gs[1, 2])
pivot_r = df_retail.groupby(['Store_Type','Promo_Active'])['Sales'].mean().unstack()
pivot_r.columns = ['No Promo','With Promo']
x_r = np.arange(len(pivot_r))
ax.bar(x_r-0.2, pivot_r['No Promo']/1000, 0.35, label='No Promo', color=C['s'], edgecolor='white', alpha=0.9)
ax.bar(x_r+0.2, pivot_r['With Promo']/1000, 0.35, label='With Promo', color=C['o'], edgecolor='white', alpha=0.9)
ax.set_xticks(x_r); ax.set_xticklabels(pivot_r.index)
ax.set_title('🛒 Sales: Promo vs No Promo by Store', fontsize=10.5, fontweight='bold', color=C['ret'])
ax.set_ylabel('Avg Sales ($K)'); ax.legend(fontsize=9); ax.set_facecolor('#fff')

# ── ROW 3 ───────────────────────────────────────────────────

# F3: Daily Returns Distribution
ax = fig.add_subplot(gs[2, 0])
returns_clean = df_stock['Daily_Return'].dropna()
ax.hist(returns_clean, bins=40, color=C['s'], edgecolor='white', alpha=0.8, density=True)
kde_x = np.linspace(returns_clean.min(), returns_clean.max(), 300)
ax.plot(kde_x, stats.norm.pdf(kde_x, returns_clean.mean(), returns_clean.std()),
        color=C['r'], lw=2.5, label='Normal fit')
ax.axvline(0, color=C['dk'], ls='--', lw=1.5)
ax.axvline(returns_clean.mean(), color=C['o'], ls='--', lw=1.5, label=f'Mean: {returns_clean.mean():.3f}%')
ax.set_title('📈 TECH_CO Daily Returns Distribution', fontsize=10.5, fontweight='bold', color=C['fin'])
ax.set_xlabel('Daily Return (%)'); ax.legend(fontsize=8); ax.set_facecolor('#fff')

# H3: BMI Category vs Heart Risk
ax = fig.add_subplot(gs[2, 1])
bmi_risk = df_health.groupby('BMI_Category', observed=True)['Heart_Risk'].mean()*100
colors_bmi = [C['g'],C['gold'],C['o'],C['r']]
bars_b = ax.bar(bmi_risk.index, bmi_risk.values, color=colors_bmi, edgecolor='white')
for b, v in zip(bars_b, bmi_risk.values):
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.3, f'{v:.1f}%',
            ha='center', fontsize=9.5, fontweight='bold')
ax.set_title('🏥 Heart Risk by BMI Category', fontsize=10.5, fontweight='bold', color=C['hlt'])
ax.set_ylabel('Risk Rate (%)'); ax.set_xlabel('BMI Category'); ax.set_facecolor('#fff')

# R3: Monthly Sales Trend
ax = fig.add_subplot(gs[2, 2])
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
monthly_r = df_retail.groupby('Month')['Sales'].mean()/1000
ax.plot(range(1,13), monthly_r.values, color=C['ret'], lw=2.5, marker='s', markersize=6)
ax.fill_between(range(1,13), monthly_r.values, alpha=0.12, color=C['ret'])
ax.set_xticks(range(1,13)); ax.set_xticklabels(month_names, rotation=45, fontsize=8)
ax.set_title('🛒 Monthly Sales Trend', fontsize=10.5, fontweight='bold', color=C['ret'])
ax.set_ylabel('Avg Sales ($K)'); ax.set_facecolor('#fff')

# ── ROW 4 ───────────────────────────────────────────────────

# F4: Correlation Matrix of stocks
ax = fig.add_subplot(gs[3, 0])
stock_corr = df_stock[list(companies.keys())].pct_change().corr()
stock_corr.index   = [t.replace('_CO','') for t in stock_corr.index]
stock_corr.columns = [t.replace('_CO','') for t in stock_corr.columns]
sns.heatmap(stock_corr, ax=ax, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
            linewidths=1, linecolor='white', annot_kws={'size':10,'weight':'bold'})
ax.set_title('📈 Stock Return Correlations', fontsize=10.5, fontweight='bold', color=C['fin'])

# H4: Smoker vs Non-Smoker — Cholesterol + BP Scatter
ax = fig.add_subplot(gs[3, 1])
for s, col, lbl in [(0, C['g'], 'Non-Smoker'), (1, C['r'], 'Smoker')]:
    mask = df_health['Smoker'] == s
    ax.scatter(df_health[mask]['Cholesterol'], df_health[mask]['Blood_Pressure'],
               alpha=0.35, s=20, color=col, label=lbl, edgecolors='none')
ax.set_xlabel('Cholesterol (mg/dL)'); ax.set_ylabel('Blood Pressure (mmHg)')
ax.set_title('🏥 Cholesterol vs Blood Pressure\n(Smoker vs Non-Smoker)', fontsize=10.5, fontweight='bold', color=C['hlt'])
ax.legend(fontsize=9); ax.set_facecolor('#fff')

# R4: Footfall vs Sales Scatter
ax = fig.add_subplot(gs[3, 2])
dept_colors_r = {d:c for d,c in zip(departments, [C['ret'],C['pu'],C['s'],C['o'],C['g'],C['gold']])}
for dept_n in departments:
    m = df_retail['Department'] == dept_n
    ax.scatter(df_retail[m]['Footfall'], df_retail[m]['Sales']/1000,
               alpha=0.35, s=18, color=dept_colors_r[dept_n], label=dept_n, edgecolors='none')
m_r, b_r, r_r, _, _ = stats.linregress(df_retail['Footfall'], df_retail['Sales']/1000)
xline = np.linspace(100, 1200, 200)
ax.plot(xline, m_r*xline+b_r, color=C['dk'], lw=2, ls='--', label=f'Trend r={r_r:.2f}')
ax.set_xlabel('Daily Footfall'); ax.set_ylabel('Sales ($K)')
ax.set_title('🛒 Footfall vs Sales by Department', fontsize=10.5, fontweight='bold', color=C['ret'])
ax.legend(fontsize=6.5, ncol=2); ax.set_facecolor('#fff')

# ── ROW 5 — KPI SUMMARY PANELS ──────────────────────────────

# Finance KPI
ax = fig.add_subplot(gs[4, 0])
ax.axis('off')
ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,
             fill=True,facecolor='#EAF2FB',edgecolor=C['fin'],linewidth=2))
ax.set_title('📈 Finance KPIs', fontsize=12, fontweight='bold', color=C['fin'], pad=10)
tech_ret = ((df_stock['TECH_CO'].iloc[-1]/df_stock['TECH_CO'].iloc[0])-1)*100
kpis_f = [
    ('Analysis Period', '365 trading days'),
    ('TECH_CO Return', f"{tech_ret:+.1f}%"),
    ('TECH_CO Volatility', f"{df_stock['Daily_Return'].std():.3f}%/day"),
    ('Best Performer', max(companies.keys(), key=lambda k: df_stock[k].iloc[-1]/df_stock[k].iloc[0]).replace('_CO','')),
    ('Avg Daily Return', f"{df_stock['Daily_Return'].mean():.4f}%"),
    ('Sharpe Approx', f"{df_stock['Daily_Return'].mean()/df_stock['Daily_Return'].std():.3f}"),
]
for i,(l,v) in enumerate(kpis_f):
    y=0.88-i*0.145
    ax.text(0.04,y,f"▸ {l}:",transform=ax.transAxes,fontsize=8.5,color=C['fin'],fontweight='bold')
    ax.text(0.97,y,v,transform=ax.transAxes,fontsize=9,color=C['dk'],ha='right',fontweight='bold')

# Health KPI
ax = fig.add_subplot(gs[4, 1])
ax.axis('off')
ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,
             fill=True,facecolor='#EAFAF1',edgecolor=C['hlt'],linewidth=2))
ax.set_title('🏥 Health KPIs', fontsize=12, fontweight='bold', color=C['hlt'], pad=10)
kpis_h = [
    ('Total Patients', f"{n_patients:,}"),
    ('Heart Risk Rate', f"{df_health['Heart_Risk'].mean()*100:.1f}%"),
    ('Avg Age', f"{df_health['Age'].mean():.1f} yrs"),
    ('Avg BMI', f"{df_health['BMI'].mean():.1f}"),
    ('Smoker Rate', f"{df_health['Smoker'].mean()*100:.1f}%"),
    ('ML Accuracy', f"{health_acc*100:.1f}% (Random Forest)"),
]
for i,(l,v) in enumerate(kpis_h):
    y=0.88-i*0.145
    ax.text(0.04,y,f"▸ {l}:",transform=ax.transAxes,fontsize=8.5,color=C['hlt'],fontweight='bold')
    ax.text(0.97,y,v,transform=ax.transAxes,fontsize=9,color=C['dk'],ha='right',fontweight='bold')

# Retail KPI
ax = fig.add_subplot(gs[4, 2])
ax.axis('off')
ax.add_patch(plt.Rectangle((0,0),1,1,transform=ax.transAxes,
             fill=True,facecolor='#F9EBF8',edgecolor=C['ret'],linewidth=2))
ax.set_title('🛒 Retail KPIs', fontsize=12, fontweight='bold', color=C['ret'], pad=10)
kpis_r = [
    ('Total Records', f"{n_ret:,}"),
    ('Total Revenue', f"${df_retail['Sales'].sum():,.0f}"),
    ('Avg Sales/Store', f"${df_retail['Sales'].mean():,.0f}"),
    ('Promo Lift', f"+{((df_retail[df_retail['Promo_Active']==1]['Sales'].mean()/df_retail[df_retail['Promo_Active']==0]['Sales'].mean())-1)*100:.1f}%"),
    ('Avg Satisfaction', f"{df_retail['Satisfaction'].mean():.2f}/5"),
    ('Sales RMSE', f"${rmse:,.0f}"),
]
for i,(l,v) in enumerate(kpis_r):
    y=0.88-i*0.145
    ax.text(0.04,y,f"▸ {l}:",transform=ax.transAxes,fontsize=8.5,color=C['ret'],fontweight='bold')
    ax.text(0.97,y,v,transform=ax.transAxes,fontsize=9,color=C['dk'],ha='right',fontweight='bold')

plt.savefig('/home/claude/task4_dashboard.png', dpi=150, bbox_inches='tight', facecolor=C['bg'])
df_stock.to_csv('/home/claude/task4_stock_data.csv')
df_health.to_csv('/home/claude/task4_health_data.csv', index=False)
df_retail.to_csv('/home/claude/task4_retail_data.csv', index=False)
print("\n✅ Dashboard + 3 CSVs saved!")
