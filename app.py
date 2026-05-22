import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Stroke EDA - ID 70177766",
    page_icon="🧠",
    layout="wide"
)

# ── Header ────────────────────────────────────────────────────────
st.title("🧠 Stroke Prediction — Exploratory Data Analysis")
st.markdown("**Student ID:** 70177766 &nbsp;|&nbsp; **Dataset:** Stroke Prediction (Kaggle) &nbsp;|&nbsp; **Patients:** 5,110 &nbsp;|&nbsp; **Features:** 12")
st.markdown("---")

# ── Load & Clean Data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("healthcare-dataset-stroke-data.csv")
    df.columns = df.columns.str.strip().str.lower()
    df['bmi'].fillna(df['bmi'].median(), inplace=True)
    df = df[df['gender'] != 'Other']
    return df

df = load_data()

# ── Section 1: Dataset Overview ───────────────────────────────────
st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Patients", f"{df.shape[0]:,}")
col2.metric("Total Features", df.shape[1])
col3.metric("Stroke Cases", df['stroke'].sum())
col4.metric("Stroke Rate", f"{round(df['stroke'].mean()*100, 2)}%")

st.subheader("First 10 rows of the dataset")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Statistical Summary")
st.dataframe(df.describe().round(2), use_container_width=True)

# ── Section 2: Data Cleaning ──────────────────────────────────────
st.header("2. Data Cleaning")

col1, col2 = st.columns(2)
with col1:
    st.info("**Missing Values Found:**\n\nOnly the `bmi` column had 201 missing values (~3.9% of data).\nThese were filled using the **median BMI value**.")
with col2:
    st.info("**Rows Removed:**\n\n1 row where `gender = 'Other'` was removed because it was too small a group to be meaningful in analysis.")

st.success("✓ Dataset is now fully clean — 0 missing values remaining.")

# ── Section 3: Visualizations ─────────────────────────────────────
st.header("3. Visualizations & Analysis")

# Chart 1 — Class Balance
st.subheader("Chart 1 — Stroke Class Balance")
st.write("This chart shows how many patients had a stroke vs did not. We expect a big imbalance.")

fig, ax = plt.subplots(figsize=(6, 4))
colors = ['steelblue', 'tomato']
sns.countplot(x='stroke', data=df, palette=colors, ax=ax)
ax.set_xticklabels(['No Stroke (0)', 'Stroke (1)'], fontsize=12)
ax.set_title('How Many Patients Had a Stroke?', fontsize=14, pad=12)
ax.set_ylabel('Number of Patients')
ax.set_xlabel('')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height()):,}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.tight_layout()
st.pyplot(fig)
st.markdown("**Finding:** Only **4.9%** of patients had a stroke. The dataset is heavily imbalanced.")

st.markdown("---")

# Chart 2 — Age vs Stroke
st.subheader("Chart 2 — Age vs Stroke Risk")
st.write("Boxplot comparing the age distribution of stroke vs non-stroke patients.")

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(x='stroke', y='age', data=df, palette=colors, ax=ax)
ax.set_xticklabels(['No Stroke', 'Stroke'], fontsize=12)
ax.set_title('Does Age Affect Stroke Risk?', fontsize=14, pad=12)
ax.set_ylabel('Age (years)')
ax.set_xlabel('')
plt.tight_layout()
st.pyplot(fig)

avg_no = round(df[df['stroke']==0]['age'].mean(), 1)
avg_yes = round(df[df['stroke']==1]['age'].mean(), 1)
col1, col2 = st.columns(2)
col1.metric("Avg Age — No Stroke", f"{avg_no} years")
col2.metric("Avg Age — Stroke", f"{avg_yes} years")
st.markdown(f"**Finding:** Stroke patients are on average **{avg_yes - avg_no:.0f} years older** than non-stroke patients. Age is the strongest risk factor.")

st.markdown("---")

# Chart 3 — Glucose vs Stroke
st.subheader("Chart 3 — Glucose Level vs Stroke Risk")
st.write("Comparing average blood glucose levels between stroke and non-stroke patients.")

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(x='stroke', y='avg_glucose_level', data=df, palette=colors, ax=ax)
ax.set_xticklabels(['No Stroke', 'Stroke'], fontsize=12)
ax.set_title('Average Glucose Level vs Stroke Risk', fontsize=14, pad=12)
ax.set_ylabel('Avg Glucose Level (mg/dL)')
ax.set_xlabel('')
plt.tight_layout()
st.pyplot(fig)

g_no  = round(df[df['stroke']==0]['avg_glucose_level'].mean(), 1)
g_yes = round(df[df['stroke']==1]['avg_glucose_level'].mean(), 1)
col1, col2 = st.columns(2)
col1.metric("Avg Glucose — No Stroke", g_no)
col2.metric("Avg Glucose — Stroke", g_yes)
st.markdown("**Finding:** Stroke patients have **higher average glucose levels**, suggesting a link between high blood sugar and stroke risk.")

st.markdown("---")

# Chart 4 — Hypertension & Heart Disease
st.subheader("Chart 4 — Hypertension & Heart Disease vs Stroke")
st.write("Comparing stroke rates in patients with and without hypertension or heart disease.")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.countplot(x='hypertension', hue='stroke', data=df,
              palette=colors, ax=axes[0])
axes[0].set_xticklabels(['No Hypertension', 'Has Hypertension'], fontsize=11)
axes[0].set_title('Hypertension vs Stroke', fontsize=13)
axes[0].legend(['No Stroke', 'Stroke'])
axes[0].set_xlabel('')

sns.countplot(x='heart_disease', hue='stroke', data=df,
              palette=colors, ax=axes[1])
axes[1].set_xticklabels(['No Heart Disease', 'Has Heart Disease'], fontsize=11)
axes[1].set_title('Heart Disease vs Stroke', fontsize=13)
axes[1].legend(['No Stroke', 'Stroke'])
axes[1].set_xlabel('')

plt.tight_layout()
st.pyplot(fig)
st.markdown("**Finding:** Patients with **hypertension** and **heart disease** both show a noticeably higher proportion of strokes.")

st.markdown("---")

# Chart 5 — Smoking Status
st.subheader("Chart 5 — Smoking Status vs Stroke")
st.write("Comparing stroke occurrence across different smoking categories.")

fig, ax = plt.subplots(figsize=(9, 5))
sns.countplot(x='smoking_status', hue='stroke', data=df,
              palette=colors, ax=ax)
ax.set_title('Smoking Status vs Stroke', fontsize=14, pad=12)
ax.set_xlabel('Smoking Status', fontsize=12)
ax.set_ylabel('Number of Patients')
ax.legend(['No Stroke', 'Stroke'])
plt.tight_layout()
st.pyplot(fig)
st.markdown("**Finding:** The 'formerly smoked' group shows elevated stroke risk compared to 'never smoked' when adjusted for group size.")

st.markdown("---")

# Chart 6 — Correlation Heatmap
st.subheader("Chart 6 — Correlation Heatmap")
st.write("Shows which features are most strongly correlated with stroke occurrence.")

df_encoded = df.copy()
df_encoded['gender']         = df_encoded['gender'].map({'Male': 1, 'Female': 0})
df_encoded['ever_married']   = df_encoded['ever_married'].map({'Yes': 1, 'No': 0})
df_encoded['residence_type'] = df_encoded['residence_type'].map({'Urban': 1, 'Rural': 0})
df_encoded['work_type']      = df_encoded['work_type'].astype('category').cat.codes
df_encoded['smoking_status'] = df_encoded['smoking_status'].astype('category').cat.codes

fig, ax = plt.subplots(figsize=(11, 7))
sns.heatmap(df_encoded.drop('id', axis=1).corr(),
            annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, square=True, ax=ax)
ax.set_title('Correlation Heatmap — All Features vs Stroke', fontsize=14, pad=12)
plt.tight_layout()
st.pyplot(fig)
st.markdown("**Finding:** `age`, `hypertension`, `heart_disease`, and `avg_glucose_level` show the strongest positive correlation with stroke.")

# ── Section 4: Key Findings ───────────────────────────────────────
st.markdown("---")
st.header("4. Key Findings & Conclusion")

st.markdown("""
| # | Finding | Detail |
|---|---------|--------|
| 1 | **Class Imbalance** | Only 4.9% of patients had a stroke (249 out of 5,110) |
| 2 | **Age is #1 risk factor** | Stroke patients avg age ~68 vs non-stroke avg ~43 years |
| 3 | **High glucose = higher risk** | Stroke patients show significantly higher glucose levels |
| 4 | **Hypertension increases risk** | Higher stroke proportion in hypertensive patients |
| 5 | **Heart disease increases risk** | Cardiovascular health is strongly linked to stroke |
| 6 | **Smoking has some effect** | Formerly smoked group shows elevated proportional stroke risk |
""")

st.markdown("""
### Conclusion
This EDA reveals that **age** is the single strongest predictor of stroke in this dataset,
followed by **glucose levels**, **hypertension**, and **heart disease**.
The dataset has a severe class imbalance (95% non-stroke vs 5% stroke)
which is an important consideration for any future predictive modeling.
""")

st.success("✅ EDA Complete — Student ID: 70177766")
st.caption("Dataset: Stroke Prediction | Source: Kaggle | Tools: Python, Pandas, Matplotlib, Seaborn, Streamlit")
