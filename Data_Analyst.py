# data_analyst_jobs_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

warnings.filterwarnings('ignore')

# =======================
# PATHS
# =======================
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)

def save_plot(fig, filename):
    """Save matplotlib figure to PNG."""
    fig.savefig(PLOT_DIR / filename, bbox_inches='tight', dpi=300)
    plt.close(fig)

# =======================
# STEP 1: LOAD DATA
# =======================
data = pd.read_csv("DataAnalyst.csv")

# Drop unnecessary columns
drop_cols = ['Unnamed: 0', 'Founded', 'Competitors']
data = data.drop(columns=[col for col in drop_cols if col in data.columns])

print(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}, Missing Values: {data.isna().sum().sum()}")

# =======================
# STEP 2: CLEAN COLUMN NAMES
# =======================
rename_map = {
    "Job Title": "job_title",
    "Salary Estimate": "salary_estimate",
    "Job Description": "job_description",
    "Company Name": "company_name",
    "Location": "location",
    "Headquarters": "headquarters",
    "Size": "size",
    "Type of ownership": "type_of_ownership",
    "Industry": "industry",
    "Sector": "sector",
    "Revenue": "revenue",
    "Easy Apply": "easy_apply"
}
data.rename(columns=rename_map, inplace=True)

# =======================
# STEP 3: STANDARDIZE JOB TITLES
# =======================
data['job_title'] = data['job_title'].replace(
    ['Sr. Data Analyst', 'sr. data analyst', 'Sr Data Analyst', 'senior data analyst', 'Data Analyst III'],
    'Senior Data Analyst', regex=True
)
data['job_title'] = data['job_title'].replace(
    ['Data Analyst I', 'data analyst junior', 'Junior Data AnalystI'],
    'Junior Data Analyst', regex=True
)
data['job_title'] = data['job_title'].replace(
    ['Data Analyst II', 'Middle Data Analyst'],
    'Middle Data Analyst', regex=True
)

# =======================
# STEP 4: SALARY EXTRACTION
# =======================
salary_match = data['salary_estimate'].str.extract(r'\$(\d+)K-\$(\d+)K')
data['MinSalary'] = pd.to_numeric(salary_match[0], errors='coerce')
data['MaxSalary'] = pd.to_numeric(salary_match[1], errors='coerce')
data['average_salary'] = (data['MinSalary'] + data['MaxSalary']) / 2
data.drop(columns=['salary_estimate', 'MinSalary', 'MaxSalary'], inplace=True)

# =======================
# STEP 5: EDA VISUALS (SAVE AS PNG)
# =======================
fig = plt.figure()
sns.boxenplot(data=data, x='average_salary')
plt.title('Distribution of Average Salary')
save_plot(fig, "01_average_salary_distribution.png")

top_jobs = data['job_title'].value_counts().head(10)
fig = plt.figure()
sns.barplot(x=top_jobs.values, y=top_jobs.index)
plt.title('Top 10 Jobs')
save_plot(fig, "02_top_10_jobs.png")

top_locations_salary = data.groupby('location')['average_salary'].mean().nlargest(10)
fig = plt.figure()
sns.barplot(x=top_locations_salary.values, y=top_locations_salary.index)
plt.title('Top 10 Locations by Salary')
save_plot(fig, "03_top_10_locations_salary.png")

# =======================
# STEP 6: FEATURE ENCODING
# =======================
size_mapping = {size: idx for idx, size in enumerate(data['size'].unique())}
data['size_encoded'] = data['size'].map(size_mapping)

for col in ['industry', 'sector']:
    le = LabelEncoder()
    data[col + '_encoded'] = le.fit_transform(data[col].astype(str))

# =======================
# STEP 7: MODELING
# =======================
features = ['Rating', 'size_encoded', 'industry_encoded', 'sector_encoded']
target = 'average_salary'

X = data[features].fillna(0)
y = data[target].fillna(data[target].mean())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"R²: {r2_score(y_test, y_pred):.2f}")

feature_importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature Importance:")
print(feature_importance)
