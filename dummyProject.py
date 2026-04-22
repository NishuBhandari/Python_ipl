# =========================================
# IPL BALL-BY-BALL ANALYSIS (INTERACTIVE)
# =========================================

import pandas as pd
import numpy as np

import plotly.express as px
import plotly.io as pio

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dark theme for better visuals
pio.templates.default = "plotly_dark"

# =========================================
# LOAD DATA
# =========================================

df = pd.read_csv("deliveries.csv")

print("Dataset Loaded ✅")
print("Columns:", df.columns)


# =========================================
# FIX COLUMN NAMES
# =========================================

if 'batter' in df.columns:
    df.rename(columns={'batter': 'batsman'}, inplace=True)

# Create total runs if not present
if 'total_runs' not in df.columns:
    df['total_runs'] = df['batsman_runs'] + df['extra_runs']


# =========================================
# DATA CLEANING
# =========================================

df.drop_duplicates(inplace=True)

if 'player_dismissed' in df.columns:
    df['player_dismissed'] = df['player_dismissed'].fillna("Not Out")

df['is_boundary'] = np.where(df['batsman_runs'] >= 4, 1, 0)

print("\nData cleaned ✅")


# =========================================
# EDA
# =========================================

print("\nBasic Stats:\n", df.describe())


# =========================================
# 🎨 INTERACTIVE VISUALIZATIONS
# =========================================

# ------------------------------
# 1. Run Distribution
# ------------------------------
fig1 = px.histogram(
    df,
    x="total_runs",
    nbins=30,
    title="Run Distribution per Ball",
    color_discrete_sequence=["#00CC96"]
)
fig1.show()


# ------------------------------
# 2. Top Batsmen
# ------------------------------
top = df.groupby('batsman')['batsman_runs'].sum().sort_values(ascending=False).head(10).reset_index()

fig2 = px.bar(
    top,
    x="batsman_runs",
    y="batsman",
    orientation='h',
    title="Top 10 Batsmen",
    color="batsman_runs",
    color_continuous_scale="viridis"
)
fig2.show()


# ------------------------------
# 3. Dismissal Types
# ------------------------------
if 'dismissal_kind' in df.columns:
    dismiss = df['dismissal_kind'].value_counts().reset_index()
    dismiss.columns = ['dismissal_kind', 'count']

    fig3 = px.bar(
        dismiss,
        x="dismissal_kind",
        y="count",
        title="Dismissal Types",
        color="count",
        color_continuous_scale="plasma"
    )
    fig3.show()


# ------------------------------
# 4. Runs per Over
# ------------------------------
runs_over = df.groupby('over')['total_runs'].mean().reset_index()

fig4 = px.line(
    runs_over,
    x="over",
    y="total_runs",
    title="Average Runs per Over",
    markers=True
)
fig4.show()


# ------------------------------
# 5. Scatter Plot (Professional Look)
# ------------------------------
sample_df = df.sample(2000)

fig5 = px.scatter(
    sample_df,
    x="over",
    y="total_runs",
    color="total_runs",
    title="Runs Distribution Across Overs",
    color_continuous_scale="Turbo"
)
fig5.show()


# =========================================
# CORRELATION
# =========================================

print("\nCorrelation:\n")
print(df[['over','ball','batsman_runs','extra_runs','total_runs']].corr())


# =========================================
# STATISTICAL TESTS
# =========================================

# T-test
early = df[df['over'] <= 6]['total_runs']
late = df[df['over'] >= 16]['total_runs']

t_stat, p = stats.ttest_ind(early, late)
print("\nT-test p-value:", p)

# Shapiro test
sample = df['total_runs'].sample(500)
stat, p = stats.shapiro(sample)
print("Shapiro p-value:", p)


# =========================================
# MACHINE LEARNING
# =========================================

X = df[['over','ball','extra_runs']]
y = df['is_boundary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, pred))


# =========================================
# FINAL INSIGHTS
# =========================================

print("""
--- Insights ---
- Most balls result in low runs (0–1)
- Death overs have higher scoring
- Data is not normally distributed
- Boundaries are rare but impactful
""")
