#!/usr/bin/env python
# coding: utf-8

# In[30]:


import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

import seaborn as sns

import statistics



print("Library imported")
import warnings
warnings.filterwarnings('ignore')


# In[31]:


df = pd.read_csv("https://raw.githubusercontent.com/pik1989/EDA/refs/heads/main/Data/Churn_Modelling.csv")

# Artificially introducing missing values to practice
# missing-value detection and imputation techniques.


df.loc[9946:, 'Gender'] = np.nan

df.loc[9700:,"Age"] = np.nan


# In[32]:


df.head()


# In[33]:


df.shape


# In[34]:


df.info()


# In[35]:


print("Number of duplicate rows:", df.duplicated().sum())



# In[36]:


# === MISSING VALUE HANDLING (For Practice) ===

print("Missing Values Before Treatment:")
print(df.isnull().sum())


# In[37]:


# Method 1: Drop columns with missing values
updated_df1 = df.dropna(axis=1)

# Method 2: Drop rows with missing values
updated_df2 = df.dropna(axis=0)

# Method 3: Fill with Mean / Median / Mode (Recommended for this case)
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])

print("\nMissing Values After Final Treatment:")
print(df.isnull().sum())


# In[38]:


updated_df1.info()


# In[39]:


# === DROP UNNECESSARY COLUMNS ===
df.drop(columns=["RowNumber", "CustomerId", "Surname"], inplace=True)

print("Columns after dropping irrelevant features:")
print(df.columns.tolist())
print("\nShape of dataframe:", df.shape)


# In[40]:


# === CHECK FOR DUPLICATE ROWS ===
print("Number of duplicate rows:", df.duplicated().sum())

# Optional: Remove duplicates if any
# df = df.drop_duplicates().reset_index(drop=True)

# === FINAL DATA SUMMARY ===
print("\n=== Dataset Shape after cleaning ===")
print("Rows and Columns:", df.shape)

print("\n=== Columns in final dataset ===")
print(df.columns.tolist())

print("\n=== Data Types ===")
print(df.dtypes)


# In[41]:


df.head()


# In[42]:


df.nunique()


# In[43]:


df.describe().T


# In[44]:


df["Geography"].value_counts()


# In[45]:


df["Gender"].value_counts()


# In[46]:


df["Geography"].value_counts().plot(kind="bar")


# In[47]:


# Target Variable - Churn Rate
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='Exited', palette='tab10')
plt.title('Churn Distribution')
plt.legend(["0== Non Exit","1==Exit"])
plt.ylabel('Number of Customers')
plt.show()

print("Churn Rate:")
print(df['Exited'].value_counts(normalize=True) * 100)


# In[48]:


churn_by_gender = pd.crosstab(df["HasCrCard"],df["Exited"],normalize="index") * 100

churn_by_gender.round(2)


# In[49]:


cat_cols = ["Geography","Gender","HasCrCard","IsActiveMember"]


# In[50]:


for cols in cat_cols:
    plt.figure(figsize=(6,5))
    sns.countplot(x=df[cols],palette="Set2")


# In[51]:


for cols in cat_cols:
    plt.figure(figsize=(8,4))
    sns.countplot(data=df, x=df[cols], hue="Exited",palette="magma")


# In[53]:


# === NUMERICAL FEATURE DISTRIBUTION ===

numerical_cols = [
    'CreditScore',
    'Age',
    'Tenure',
    'Balance',
    'NumOfProducts',
    'EstimatedSalary'
]

fig, axes = plt.subplots(2, 3, figsize=(15,8))

axes = axes.flatten()

for i, col in enumerate(numerical_cols):
    sns.histplot(
        data=df,
        x=col,
        kde=True,
        ax=axes[i]
    )

    axes[i].set_title(f'{col} Distribution')

plt.tight_layout()
plt.show()


# In[74]:


df["NumOfProducts"].value_counts()


# In[73]:


pd.crosstab(
    df["NumOfProducts"],
    df["Exited"],
    normalize="index"
) * 100


# In[55]:


numerical_cols


# In[56]:


import seaborn as sns
import matplotlib.pyplot as plt

# List of numerical columns
num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']

# Create subplots (better than one-by-one)
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()   # Flatten to 1D for easy looping

for i, col in enumerate(num_cols):
    sns.boxplot(data=df, x='Exited', y=col, ax=axes[i], palette='Set2')
    axes[i].set_title(f'{col} vs Churn', fontsize=14)
    axes[i].set_xlabel('Exited (0 = Stayed, 1 = Churned)')

plt.tight_layout()
plt.show()


# In[ ]:





# In[57]:


import matplotlib.pyplot as plt
import seaborn as sns

# Create a 2x2 grid framework for charts
fig, axes = plt.subplots(2, 2, figsize=(10, 7))

# 1. Geography Distribution
sns.countplot(data=df, x='Geography', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Customer Distribution by Country')

# 2. Gender Distribution
sns.countplot(data=df, x='Gender', ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Customer Distribution by Gender')

# 3. Credit Card Ownership Distribution 
sns.countplot(data=df, x='HasCrCard', ax=axes[1, 0], palette='Set2')
axes[1, 0].set_title('Do Customers Have a Credit Card? (0=No, 1=Yes)')

# 4. Active Membership Distribution
sns.countplot(data=df, x='IsActiveMember', ax=axes[1, 1], palette='Set2')
axes[1, 1].set_title('Are Customers Active Members? (0=No, 1=Yes)')

plt.tight_layout()
plt.show()


# In[58]:


# === ANALYSIS OF NumOfProducts (Bimodal) ===
print("=== Churn Rate by Number of Products ===")
print(df.groupby('NumOfProducts')['Exited'].mean().round(4)*100)

sns.countplot(data=df, x='NumOfProducts', hue='Exited', palette='Set2')
plt.title('Churn by Number of Products')
plt.show()


# In[59]:


df.groupby('Exited')[['Age', 'Balance', 'CreditScore', 'EstimatedSalary']].mean().round(2)


# In[60]:


sns.boxplot(data=df, x="Exited", y = "Age",palette ="Set2") 

plt.title('Age Distribution by Churn Status')


# In[61]:


df["Exited"].value_counts()


# In[62]:


sns.kdeplot(data=df, x='Balance', hue='Exited', fill=True, palette='Set2', common_norm=False, alpha=0.5)


# In[63]:


# Create a cross-tabulation table normalized by country row
pd.crosstab(df['Geography'], df['Exited'], normalize='index') * 100


# In[64]:


pd.crosstab(df['Gender'], df['Exited'], normalize='index') * 100


# In[65]:


df.corr(numeric_only=True)


# In[78]:


exits = df.loc[df["Exited"]==1]



# In[67]:


sns.histplot(x="Gender",hue="Geography",data=exits,multiple="dodge")


# In[71]:


sns.kdeplot(df["Age"][df["Exited"]==1],color="Red",shade=True,label="Churn")
sns.kdeplot(df["Age"][df["Exited"]==0],color="Blue",shade=True,label="Non Churn")
plt.title("Customer Chruned by Age")
plt.legend(["Churn", "No Churn"])


# In[80]:


pd.crosstab(
    df['Geography'],
    df['Exited'],
    normalize='index'
)*100


# In[81]:


pd.crosstab(
    df['IsActiveMember'],
    df['Exited'],
    normalize='index'
)*100


# In[82]:


pd.crosstab(
    df['NumOfProducts'],
    df['Exited'],
    normalize='index'
)*100


# #Types of Analysis
# #Univariate analysis: Both categorical and numerical data but mostly used for categorical data because it gives more insights
# 
# #ivariate analysis: can be donw with numerical or with both combination of numerical and categorical columns

# #France Churn ratio: exited: 810, non -existed: 4204  percentages of existed: 16.15% from 10000
# #Spain Churn ratio: exited: 413, non -existed: 2064  percentages of existed: 18.97%
# #Germany Churn ratio: exited: 814, non -existed: 1695  percentages of existed: 32.44%
# 
# #Male : 

# #France = 5014: 0's =  4204, 1's : 810: exited == 16.15%
# #Spain = 2477: 0's = 2064, 1's = 413: exited == 16.67%
# #Germany= 2509: 0's : 1695, 1's = 814 : exited == 32.44%

# #Correlation Range : -1 to 1
# 
# +1--> Positive Correlation
# -1--> Negative Correaltion
# 0--> No Correlation

# #Derived Matrics:
#                     #It is used to create a new variable from the existing variable to get a insightful information from the data by analyzing the data
#                     #Feature Encoding

# In[75]:


df.corr(numeric_only=True)


# In[76]:


plt.figure(figsize=(10,5))
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm",linewidths=2,fmt=".2f")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




