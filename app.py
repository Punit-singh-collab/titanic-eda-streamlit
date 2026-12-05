import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Titanic Data Analysis",
    page_icon="🚢",
    layout="wide",
)

@st.cache_data
def load_and_clean_data(impute_age: bool = True, drop_embarked_na: bool = True):
    data = sns.load_dataset("titanic")
    if impute_age:
        data["age"] = data["age"].fillna(data["age"].mean())
    if drop_embarked_na:
        data = data.dropna(subset=["embarked"]).copy()
    return data

st.title("🚢 Titanic Data Analysis Dashboard")
st.markdown("Interactive univariate exploration of **Age**, **Fare**, and **Embarked** from the Seaborn Titanic dataset.")

# Sidebar controls
st.sidebar.header("Preprocessing & Plot Options")
impute_age = st.sidebar.checkbox("Fill missing 'age' with mean", value=True)
drop_embarked_na = st.sidebar.checkbox("Drop rows with missing 'embarked'", value=True)

df = load_and_clean_data(impute_age=impute_age, drop_embarked_na=drop_embarked_na)

# Optional filters
classes = sorted(df["class"].dropna().unique().tolist())
selected_classes = st.sidebar.multiselect("Filter by Passenger Class", options=classes, default=classes)
if selected_classes:
    filtered_df = df[df["class"].isin(selected_classes)]
else:
    filtered_df = df

bins = st.sidebar.slider("Histogram Bins (Age & Fare)", min_value=10, max_value=50, value=20, step=5)
hist_color = st.sidebar.color_picker("Axes-Level Histogram Color", value="#FFC0CB")

# Top KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Passengers (Rows)", f"{len(filtered_df):,}")
col2.metric("Mean Age", f"{filtered_df['age'].mean():.2f}")
col3.metric("Median Fare", f"{filtered_df['fare'].median():.2f}")
col4.metric("Survival Rate", f"{filtered_df['survived'].mean() * 100:.1f}%")

st.divider()

# Tabs for each univariate section in your notebook
tab_overview, tab_age, tab_fare, tab_embarked = st.tabs([
    "Dataset Overview",
    "Age Analysis",
    "Fare Analysis",
    "Embarked Analysis",
])

with tab_overview:
    st.subheader("First 10 Rows")
    st.dataframe(filtered_df.head(10), use_container_width=True)
    st.subheader("Columns")
    st.write(list(filtered_df.columns))

with tab_age:
    st.subheader("Age — Univariate Analysis")
    age_series = filtered_df["age"].dropna()
    age_iqr = age_series.quantile(0.75) - age_series.quantile(0.25)
    age_skew = age_series.skew()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Count", f"{age_series.shape[0]}")
    m2.metric("IQR (Q3 - Q1)", f"{age_iqr:.3f}")
    m3.metric("Skewness", f"{age_skew:.4f}")
    m4.metric("Nulls in Filtered View", f"{filtered_df['age'].isna().sum()}")

    st.text(age_series.describe().to_string())

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Histogram + KDE (`sns.histplot`)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=age_series, bins=bins, kde=True, color=hist_color, ax=ax)
        ax.set_title("Age Distribution")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("**Boxplot (`plt.boxplot` & `sns.boxplot`)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=age_series, ax=ax)
        ax.set_title("Age Boxplot")
        st.pyplot(fig)
        plt.close(fig)

with tab_fare:
    st.subheader("Fare — Univariate Analysis")
    fare_series = filtered_df["fare"].dropna()
    # Matching your notebook's quantile calculation while also showing fare IQR
    age_q_iqr = filtered_df["age"].quantile(0.75) - filtered_df["age"].quantile(0.25)
    fare_iqr = fare_series.quantile(0.75) - fare_series.quantile(0.25)
    fare_skew = fare_series.skew()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Count", f"{fare_series.shape[0]}")
    m2.metric("Fare IQR", f"{fare_iqr:.3f}")
    m3.metric("Notebook `iqr` (Age)", f"{age_q_iqr:.3f}")
    m4.metric("Fare Skewness", f"{fare_skew:.4f}")

    st.text(fare_series.describe().to_string())

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Histogram + KDE (`sns.histplot`)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=fare_series, bins=bins, kde=True, color=hist_color, ax=ax)
        ax.set_title("Fare Distribution")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("**Boxplot (`sns.boxplot`)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=fare_series, ax=ax)
        ax.set_title("Fare Boxplot")
        st.pyplot(fig)
        plt.close(fig)

with tab_embarked:
    st.subheader("Embarked — Univariate Analysis")
    emb_counts = filtered_df["embarked"].value_counts()

    m1, m2 = st.columns(2)
    m1.metric("Missing 'embarked' (Filtered)", f"{filtered_df['embarked'].isnull().sum()}")
    m2.metric("Unique Ports", f"{emb_counts.shape[0]}")

    st.text(emb_counts.to_string())

    fig, ax = plt.subplots(figsize=(6, 4))
    emb_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("embarked")
    ax.set_ylabel("Count")
    ax.set_title("Passenger Count by Embarkation Port")
    st.pyplot(fig)
    plt.close(fig)
