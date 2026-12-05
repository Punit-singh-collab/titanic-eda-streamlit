# titanic-eda-streamlit
titanic-eda-streamlit
# Titanic Data Analysis Dashboard

An interactive Streamlit web application for exploratory data analysis (EDA) of the Seaborn **Titanic** dataset, with a focus on univariate exploration of **Age**, **Fare**, and **Embarked**[cite: 11].

## Live Demo

- **Streamlit App:** https://titanic-eda-app-eavc7cynrcuobdgwt9ztyv.streamlit.app/

## Project Overview

This dashboard lets users interactively inspect summary statistics, data cleaning options, passenger class filters, and distribution plots across four tabs:

- **Dataset Overview:** View the first 10 rows of the filtered dataset and inspect all column names[cite: 11].
- **Age Analysis:** Examine passenger count, interquartile range (`IQR`), skewness, summary statistics (`describe()`), a histogram with KDE (`sns.histplot`), and a boxplot (`sns.boxplot`)[cite: 11].
- **Fare Analysis:** Explore fare count, fare `IQR`, age `IQR` reference, skewness, summary statistics, histogram with KDE, and boxplot[cite: 11].
- **Embarked Analysis:** Check missing embarkation counts, unique embarkation ports (`S`, `C`, `Q`), value counts, and a bar chart of passenger counts by port[cite: 8, 11].

## Preprocessing & Interactive Controls

- **Age Imputation Toggle:** Option to fill missing `age` values with the column mean (177 missing values filled in the full dataset)[cite: 11].
- **Embarked Missing Rows Toggle:** Option to drop rows with missing `embarked` values (reducing the dataset from 891 to 889 rows when enabled)[cite: 11].
- **Passenger Class Filter:** Filter data by one or more passenger classes (`First`, `Second`, `Third`)[cite: 2, 11].
- **Plot Customization:** Adjust histogram bin counts (`10` to `50`) and pick a custom color for axes-level histograms[cite: 11].
- **Top KPI Summary:** Displays passenger row count, mean age, median fare, and survival rate percentage[cite: 11].

## Tech Stack & Dependencies

- **Python**
- **Streamlit**
- **Pandas & NumPy**
- **Seaborn & Matplotlib**[cite: 11]

## Project Structure

- `app.py` — Main Streamlit dashboard application[cite: 11].
- `requirements.txt` — Python dependencies required for deployment.
- `README.md` — Project documentation and live app link.
