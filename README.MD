# Bank Customer Churn Analysis - Exploratory Data Analysis (EDA)

## Project Overview

This project performs Exploratory Data Analysis (EDA) on a bank customer churn dataset to identify factors that influence customer attrition.

The objective is to understand customer behavior, discover patterns related to churn, and generate business insights that can help banks improve customer retention strategies.

---

## Dataset Information

The dataset contains information about bank customers, including:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card Ownership
- Active Membership Status
- Estimated Salary
- Customer Churn Status (Exited)

Target Variable:

- Exited
  - 0 = Customer Stayed
  - 1 = Customer Left the Bank

---

## Data Cleaning

### Missing Value Practice

The original dataset contained no missing values.

For learning purposes, artificial missing values were introduced into the following columns:

- Age
- Gender

These missing values were then handled using:

- Mean Imputation for Age
- Mode Imputation for Gender

This was done to practice common data preprocessing techniques used in real-world projects.

### Removed Columns

The following columns were removed because they do not contribute to churn prediction:

- RowNumber
- CustomerId
- Surname

---

## Exploratory Data Analysis

### Univariate Analysis

Performed analysis on individual features to understand:

- Data distribution
- Category frequency
- Skewness
- Outliers
- Customer composition

Methods used:

- Count Plots
- Histograms
- KDE Plots

---

### Bivariate Analysis

Analyzed relationships between customer attributes and churn status.

Methods used:

- Count Plots with Hue
- Box Plots
- Cross-tabulation
- Churn Percentage Analysis

---

### Correlation Analysis

A correlation matrix and heatmap were generated to understand linear relationships among numerical variables.

---

## Key Findings

### 1. Age is strongly associated with churn

- Churned customers are generally older than non-churned customers.
- Customers above approximately 40 years show higher churn tendencies.

### 2. Geography impacts customer churn

Churn Rates:

- France: ~16%
- Spain: ~17%
- Germany: ~32%

Germany exhibits the highest customer churn rate.

### 3. Active customers are more likely to stay

Inactive customers churn significantly more frequently than active customers.

### 4. Balance influences churn

Customers maintaining higher account balances tend to churn more often than customers with lower balances.

### 5. Number of Products is an important factor

Churn Rate by Number of Products:

- 1 Product → 27.7%
- 2 Products → 7.6%
- 3 Products → 82.7%
- 4 Products → 100% (small sample size)

Customers with exactly two products show the strongest retention.

### 6. Weak Predictors

The following features showed little relationship with churn:

- Credit Score
- Tenure
- Estimated Salary
- Credit Card Ownership

---

## Business Recommendations

1. Develop retention programs for older customers.
2. Investigate the high churn rate among customers in Germany.
3. Increase engagement initiatives for inactive customers.
4. Analyze customers holding three or more products to understand unusually high churn behavior.
5. Encourage customers with one product to adopt a second product, as this group demonstrates stronger retention.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

---

## Learning Outcomes

Through this project, I practiced:

- Data Cleaning
- Missing Value Treatment
- Univariate Analysis
- Bivariate Analysis
- Correlation Analysis
- Customer Churn Interpretation
- Business Insight Generation

---

## Future Work

- Feature Engineering
- Data Encoding
- Machine Learning Models
- Churn Prediction System
- Model Evaluation and Feature Importance Analysis
