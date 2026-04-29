"""
AN7914 Data Analytics and Modelling
University of Winchester – Dr Sakib Anwar
Lending Club Interest Rate Analysis
"""

# ============================================================
# 0. IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
import warnings
warnings.filterwarnings('ignore')

# Set global plot style
plt.rcParams.update({
    'figure.dpi': 150,
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ============================================================
# 1. LOAD DATA
# ============================================================
# Try to load real data; fall back to synthetic data for demonstration
try:
    df_raw = pd.read_csv('loans_dataset.csv')
    print(f"Loaded real dataset: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    USING_REAL_DATA = True
except FileNotFoundError:
    print("Dataset file not found – generating synthetic data for demonstration.")
    USING_REAL_DATA = False

    n = 10000
    grades = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    grade_weights = [0.20, 0.25, 0.22, 0.15, 0.10, 0.05, 0.03]
    grade_arr = np.random.choice(grades, size=n, p=grade_weights)
    grade_rate = {'A': 7, 'B': 10, 'C': 13, 'D': 16, 'E': 20, 'F': 24, 'G': 27}

    annual_income = np.random.lognormal(mean=np.log(60000), sigma=0.6, size=n)
    annual_income = np.clip(annual_income, 10000, 500000)
    debt_to_income = np.random.exponential(scale=15, size=n)
    debt_to_income = np.clip(debt_to_income, 0, 60)
    loan_amount = np.random.choice(
        [5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000],
        size=n, p=[0.10, 0.20, 0.18, 0.17, 0.12, 0.10, 0.08, 0.05])
    term = np.random.choice([36, 60], size=n, p=[0.60, 0.40])
    total_credit_limit = np.random.lognormal(mean=np.log(30000), sigma=0.8, size=n)
    total_credit_utilized = np.random.uniform(0, 1, size=n) * total_credit_limit * 0.7
    public_record_bankrupt = np.random.choice([0, 1, 2], size=n, p=[0.90, 0.08, 0.02])
    verified_income = np.random.choice(
        ['Verified', 'Source Verified', 'Not Verified'], size=n, p=[0.35, 0.35, 0.30])
    homeownership = np.random.choice(
        ['RENT', 'MORTGAGE', 'OWN', 'OTHER'], size=n, p=[0.40, 0.42, 0.15, 0.03])
    loan_purpose = np.random.choice(
        ['debt_consolidation', 'credit_card', 'home_improvement',
         'other', 'major_purchase', 'medical', 'car', 'small_business'],
        size=n, p=[0.45, 0.20, 0.10, 0.08, 0.07, 0.05, 0.03, 0.02])
    emp_length = np.random.choice(
        [0,1,2,3,4,5,6,7,8,9,10], size=n,
        p=[0.08,0.09,0.09,0.09,0.08,0.09,0.08,0.08,0.08,0.08,0.16])
    inquiries_last_12m = np.random.poisson(lam=1.5, size=n)
    issue_month_opts = ['Jan-2018','Feb-2018','Mar-2018','Apr-2018','May-2018',
                        'Jun-2018','Jul-2018','Aug-2018','Sep-2018','Oct-2018',
                        'Nov-2018','Dec-2018']
    issue_month = np.random.choice(issue_month_opts, size=n)

    base_rate = np.array([grade_rate[g] for g in grade_arr], dtype=float)
    noise = np.random.normal(0, 1.5, size=n)
    interest_rate = (base_rate
                     + 0.05 * debt_to_income
                     + 1.5 * public_record_bankrupt
                     + 0.2 * (verified_income == 'Not Verified').astype(int)
                     - 0.5 * (verified_income == 'Verified').astype(int)
                     + 0.003 * (loan_amount / 1000)
                     + noise)
    interest_rate = np.clip(interest_rate, 5.0, 35.99)

    df_raw = pd.DataFrame({
        'interest_rate': np.round(interest_rate, 2),
        'verified_income': verified_income,
        'debt_to_income': np.round(debt_to_income, 2),
        'total_credit_utilized': np.round(total_credit_utilized, 2),
        'total_credit_limit': np.round(total_credit_limit, 2),
        'public_record_bankrupt': public_record_bankrupt,
        'loan_purpose': loan_purpose,
        'term': term,
        'inquiries_last_12m': inquiries_last_12m,
        'issue_month': issue_month,
        'annual_income': np.round(annual_income, 2),
        'loan_amount': loan_amount.astype(int),
        'grade': grade_arr,
        'emp_length': emp_length,
        'homeownership': homeownership,
    })

print(f"Raw dataset shape: {df_raw.shape}")

# ============================================================
# PART A: DATA PREPARATION
# ============================================================

# A.1(a) – Subset the data
required_cols = [
    'interest_rate', 'verified_income', 'debt_to_income',
    'total_credit_utilized', 'total_credit_limit', 'public_record_bankrupt',
    'loan_purpose', 'term', 'inquiries_last_12m',
    'issue_month', 'annual_income', 'loan_amount',
    'grade', 'emp_length', 'homeownership'
]
df = df_raw[required_cols].copy()

# A.1(b) – Rename column
df.rename(columns={'inquiries_last_12m': 'credit_checks'}, inplace=True)

# A.1(c) – Documentation
n_original = df_raw.shape[0]
n_cleaned = df.shape[0]
print(f"\nPart A – Observations:\n  Original: {n_original}\n  Cleaned subset: {n_cleaned}")

numerical_cols = ['interest_rate', 'debt_to_income', 'total_credit_utilized',
                  'total_credit_limit', 'annual_income', 'loan_amount',
                  'credit_checks', 'public_record_bankrupt', 'emp_length']
summary_stats = df[numerical_cols].describe().loc[['count','mean','std','min','max']]
print("\nSummary Statistics (Cleaned Numerical Variables):")
print(summary_stats.to_string())

# ============================================================
# PART B: EDA
# ============================================================

# B.2.1 – Descriptive statistics
desc_vars = ['interest_rate', 'annual_income', 'debt_to_income', 'loan_amount']
desc_stats = df[desc_vars].agg(['mean', 'median', 'std', 'min', 'max']).round(2)
desc_stats.columns = ['Interest Rate (%)', 'Annual Income ($)', 'Debt-to-Income', 'Loan Amount ($)']
print("\nDescriptive Statistics Table:")
print(desc_stats.T.to_string())

# Categorical frequencies
for col in ['grade', 'verified_income', 'homeownership']:
    vc = df[col].value_counts()
    pct = (vc / len(df) * 100).round(1)
    print(f"\n{col} – {df[col].nunique()} unique categories:")
    for cat in vc.index:
        print(f"  {cat}: {vc[cat]} ({pct[cat]}%)")

# ============================================================
# B.2.2 – VISUALISATIONS
# ============================================================

# (a) Histogram – interest_rate
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist(df['interest_rate'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
ax.set_title('Distribution of Interest Rate', fontsize=14, fontweight='bold')
ax.set_xlabel('Interest Rate (%)')
ax.set_ylabel('Frequency')
ax.axvline(df['interest_rate'].mean(), color='red', linestyle='--', label=f"Mean: {df['interest_rate'].mean():.2f}%")
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/fig_hist_interest_rate.png', bbox_inches='tight')
plt.close()
print("Saved: fig_hist_interest_rate.png")

# (a) Histogram – annual_income
fig, ax = plt.subplots(figsize=(9, 6))
ax.hist(df['annual_income'], bins=50, color='darkorange', edgecolor='white', alpha=0.85)
ax.set_title('Distribution of Annual Income', fontsize=14, fontweight='bold')
ax.set_xlabel('Annual Income ($)')
ax.set_ylabel('Frequency')
ax.axvline(df['annual_income'].mean(), color='red', linestyle='--', label=f"Mean: ${df['annual_income'].mean():,.0f}")
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/fig_hist_annual_income.png', bbox_inches='tight')
plt.close()
print("Saved: fig_hist_annual_income.png")

# (b) Scatterplot – interest_rate vs annual_income
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(df['annual_income'], df['interest_rate'], alpha=0.15, s=8, color='steelblue')
ax.set_title('Interest Rate vs Annual Income', fontsize=14, fontweight='bold')
ax.set_xlabel('Annual Income ($)')
ax.set_ylabel('Interest Rate (%)')
ax.set_xlim(0, df['annual_income'].quantile(0.99))
plt.tight_layout()
plt.savefig('/home/claude/fig_scatter_rate_income.png', bbox_inches='tight')
plt.close()
print("Saved: fig_scatter_rate_income.png")

# (b) Scatterplot – interest_rate vs debt_to_income with regression line
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(df['debt_to_income'], df['interest_rate'], alpha=0.15, s=8, color='teal')
m, b, r, p, se = stats.linregress(df['debt_to_income'], df['interest_rate'])
x_line = np.linspace(df['debt_to_income'].min(), df['debt_to_income'].max(), 300)
ax.plot(x_line, m * x_line + b, color='red', linewidth=2, label=f'OLS: y = {b:.2f} + {m:.3f}x')
ax.set_title('Interest Rate vs Debt-to-Income Ratio (with OLS Line)', fontsize=14, fontweight='bold')
ax.set_xlabel('Debt-to-Income Ratio')
ax.set_ylabel('Interest Rate (%)')
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/fig_scatter_rate_dti.png', bbox_inches='tight')
plt.close()
print("Saved: fig_scatter_rate_dti.png")

# (c) Boxplot – interest_rate by grade
fig, ax = plt.subplots(figsize=(10, 6))
grade_order = sorted(df['grade'].unique())
data_by_grade = [df.loc[df['grade']==g, 'interest_rate'].values for g in grade_order]
bp = ax.boxplot(data_by_grade, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightblue')
ax.set_xticks(range(1, len(grade_order)+1))
ax.set_xticklabels(grade_order)
ax.set_title('Interest Rate by Loan Grade', fontsize=14, fontweight='bold')
ax.set_xlabel('Loan Grade')
ax.set_ylabel('Interest Rate (%)')
plt.tight_layout()
plt.savefig('/home/claude/fig_box_rate_grade.png', bbox_inches='tight')
plt.close()
print("Saved: fig_box_rate_grade.png")

# (c) Boxplot – interest_rate by verified_income
fig, ax = plt.subplots(figsize=(9, 6))
vi_order = [v for v in ['Verified', 'Source Verified', 'Not Verified'] if v in df['verified_income'].unique()]
data_by_vi = [df.loc[df['verified_income']==v, 'interest_rate'].values for v in vi_order]
bp = ax.boxplot(data_by_vi, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightyellow')
ax.set_xticks(range(1, len(vi_order)+1))
ax.set_xticklabels(vi_order, fontsize=9)
ax.set_title('Interest Rate by Income Verification Status', fontsize=14, fontweight='bold')
ax.set_xlabel('Income Verification Status')
ax.set_ylabel('Interest Rate (%)')
plt.tight_layout()
plt.savefig('/home/claude/fig_box_rate_verified.png', bbox_inches='tight')
plt.close()
print("Saved: fig_box_rate_verified.png")

# (c) Boxplot – interest_rate by homeownership
fig, ax = plt.subplots(figsize=(9, 6))
ho_order = sorted(df['homeownership'].unique())
data_by_ho = [df.loc[df['homeownership']==h, 'interest_rate'].values for h in ho_order]
bp = ax.boxplot(data_by_ho, patch_artist=True)
for patch in bp['boxes']:
    patch.set_facecolor('lightgreen')
ax.set_xticks(range(1, len(ho_order)+1))
ax.set_xticklabels(ho_order)
ax.set_title('Interest Rate by Homeownership Status', fontsize=14, fontweight='bold')
ax.set_xlabel('Homeownership Status')
ax.set_ylabel('Interest Rate (%)')
plt.tight_layout()
plt.savefig('/home/claude/fig_box_rate_homeown.png', bbox_inches='tight')
plt.close()
print("Saved: fig_box_rate_homeown.png")

# ============================================================
# B.2.3 – FEATURE ENGINEERING
# ============================================================

# (a) Credit Utilisation Ratio
df['credit_util'] = np.where(
    df['total_credit_limit'] == 0,
    0,
    df['total_credit_utilized'] / df['total_credit_limit']
)
cu_mean = df['credit_util'].mean()
cu_nonzero_pct = (df['credit_util'] > 0).mean() * 100
print(f"\ncredit_util  |  Mean: {cu_mean:.4f}  |  Non-zero: {cu_nonzero_pct:.1f}%")

# (b) Bankruptcy Dummy
df['bankruptcy_dummy'] = (df['public_record_bankrupt'] >= 1).astype(int)
bd_mean = df['bankruptcy_dummy'].mean()
bd_nonzero_pct = (df['bankruptcy_dummy'] == 1).mean() * 100
print(f"bankruptcy_dummy  |  Mean: {bd_mean:.4f}  |  Non-zero: {bd_nonzero_pct:.1f}%")

# ============================================================
# PART C: REGRESSION ANALYSIS
# ============================================================

# ---- Model 1: Simple Linear Regression – DTI ----
model1 = smf.ols('interest_rate ~ debt_to_income', data=df).fit()
b0_m1 = model1.params['Intercept']
b1_m1 = model1.params['debt_to_income']
print(f"\nModel 1 fitted equation:")
print(f"  interest_rate = {b0_m1:.4f} + {b1_m1:.4f} * debt_to_income")
print(f"  p-value for debt_to_income: {model1.pvalues['debt_to_income']:.4f}")

# ---- Model 2: Simple Linear Regression – Bankruptcy Dummy ----
model2 = smf.ols('interest_rate ~ bankruptcy_dummy', data=df).fit()
b0_m2 = model2.params['Intercept']
b1_m2 = model2.params['bankruptcy_dummy']
print(f"\nModel 2 fitted equation:")
print(f"  interest_rate = {b0_m2:.4f} + {b1_m2:.4f} * bankruptcy_dummy")
print(f"  p-value for bankruptcy_dummy: {model2.pvalues['bankruptcy_dummy']:.4f}")

# ---- Model 3: Verified Income Dummies (reference = 'Verified') ----
# Create dummies; drop 'Verified' as base
df['vi_source_verified'] = (df['verified_income'] == 'Source Verified').astype(int)
df['vi_not_verified']    = (df['verified_income'] == 'Not Verified').astype(int)
# Reference: 'Verified'

model3 = smf.ols('interest_rate ~ vi_source_verified + vi_not_verified', data=df).fit()
b0_m3 = model3.params['Intercept']
b1_m3 = model3.params['vi_source_verified']
b2_m3 = model3.params['vi_not_verified']
print(f"\nModel 3 – Reference category: 'Verified'")
print(f"  Predicted avg interest rate for 'Verified': {b0_m3:.4f}%")
print(f"  beta_1 (Source Verified): {b1_m3:.4f}")
print(f"  beta_2 (Not Verified):    {b2_m3:.4f}")

# ---- Model 4: Multiple Regression ----
model4 = smf.ols(
    'interest_rate ~ debt_to_income + credit_util + bankruptcy_dummy',
    data=df
).fit()
print(f"\nModel 4 – debt_to_income coeff: {model4.params['debt_to_income']:.4f}")
print(f"  credit_util coeff: {model4.params['credit_util']:.4f}")

# ---- Model 5: Full Specification ----
# Encode categoricals; reference: grade='A', homeownership='MORTGAGE'
df['term_60'] = (df['term'] == 60).astype(int)

# Grade dummies (drop 'A')
grade_dummies = pd.get_dummies(df['grade'], prefix='grade', drop_first=False)
grade_dummies.drop(columns=['grade_A'], inplace=True)
grade_dummy_cols = grade_dummies.columns.tolist()

# Homeownership dummies (drop 'MORTGAGE')
home_dummies = pd.get_dummies(df['homeownership'], prefix='home', drop_first=False)
if 'home_MORTGAGE' in home_dummies.columns:
    home_dummies.drop(columns=['home_MORTGAGE'], inplace=True)
home_dummy_cols = home_dummies.columns.tolist()

# Loan purpose dummies (drop 'debt_consolidation')
purpose_dummies = pd.get_dummies(df['loan_purpose'], prefix='purpose', drop_first=False)
if 'purpose_debt_consolidation' in purpose_dummies.columns:
    purpose_dummies.drop(columns=['purpose_debt_consolidation'], inplace=True)
purpose_dummy_cols = purpose_dummies.columns.tolist()

# emp_length dummies (drop '0')
emp_dummies = pd.get_dummies(df['emp_length'], prefix='emp', drop_first=False)
if 'emp_0' in emp_dummies.columns:
    emp_dummies.drop(columns=['emp_0'], inplace=True)
emp_dummy_cols = emp_dummies.columns.tolist()

# Merge all dummies into temp df
df_model5 = pd.concat([
    df[['interest_rate','debt_to_income','credit_util','bankruptcy_dummy',
        'annual_income','loan_amount','term_60','credit_checks',
        'vi_source_verified','vi_not_verified']],
    grade_dummies, home_dummies, purpose_dummies, emp_dummies
], axis=1)

# Build formula
rhs_vars = (['debt_to_income','credit_util','bankruptcy_dummy',
             'annual_income','loan_amount','term_60','credit_checks',
             'vi_source_verified','vi_not_verified']
            + grade_dummy_cols + home_dummy_cols + purpose_dummy_cols + emp_dummy_cols)

formula5 = 'interest_rate ~ ' + ' + '.join(rhs_vars)
model5 = smf.ols(formula5, data=df_model5).fit()

# Residuals for first 5 rows
residuals_5 = model5.resid.head(5)
fitted_5    = model5.fittedvalues.head(5)
actual_5    = df_model5['interest_rate'].head(5)
print("\nModel 5 – Residuals for first 5 rows:")
for i in range(5):
    print(f"  Row {i}: Actual={actual_5.iloc[i]:.4f}, Fitted={fitted_5.iloc[i]:.4f}, Residual={residuals_5.iloc[i]:.4f}")

# ============================================================
# C.3.2 – REGRESSION TABLE (Models 1-5)
# ============================================================
# Build comparison using statsmodels summary_col
reg_table = summary_col(
    [model1, model2, model3, model4, model5],
    model_names=['Model 1', 'Model 2', 'Model 3', 'Model 4', 'Model 5'],
    stars=True,
    info_dict={'N': lambda x: f"{int(x.nobs)}", 'R2': lambda x: f"{x.rsquared:.4f}",
               'F-stat': lambda x: f"{x.fvalue:.2f}"},
    regressor_order=['Intercept','debt_to_income','bankruptcy_dummy',
                     'vi_source_verified','vi_not_verified',
                     'credit_util','annual_income','loan_amount','term_60','credit_checks']
)
print("\nRegression Table (partial):")
print(reg_table)

# Save numerical outputs for use in the PDF report
results = {
    'n_original': n_original,
    'n_cleaned': n_cleaned,
    'desc_stats': desc_stats,
    'cu_mean': cu_mean,
    'cu_nonzero_pct': cu_nonzero_pct,
    'bd_mean': bd_mean,
    'bd_nonzero_pct': bd_nonzero_pct,
    'model1': model1,
    'model2': model2,
    'model3': model3,
    'model4': model4,
    'model5': model5,
    'residuals_5': residuals_5,
    'actual_5': actual_5,
    'fitted_5': fitted_5,
    'df': df,
}

print("\n✅ Analysis complete. All figures saved.")
