# EDA on public data set -1
import pandas as pd

# Load dataset
df = pd.read_csv(r'C:\Users\puroh\Downloads\Titanic-Dataset.csv')

# Fill missing Age with median
df["Age"].fillna(df["Age"].median(), inplace=True)

# Basic info
print(df.shape)
print(df.info())

# Descriptive statistics
print(df.describe())

# Central tendency
print(df["Age"].mean())
print(df["Age"].median())
print(df["Age"].mode()[0])

# Dispersion
print(df["Age"].max() - df["Age"].min())
print(df["Age"].var())
print(df["Age"].std())

# Survival count and percentage
print(df["Survived"].value_counts())
print(df["Survived"].value_counts(normalize=True) * 100)

# Gender-wise survival
print(df.groupby("Sex")["Survived"].mean())

# Class-wise survival
print(df.groupby("Pclass")["Survived"].mean())

# Correlation
print(df.corr(numeric_only=True))

# Outlier detection using IQR (Age)
Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["Age"] < lower) | (df["Age"] > upper)]
print(outliers.shape[0])
