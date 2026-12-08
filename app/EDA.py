
import pandas as pd
from pathlib import Path
import numpy as np

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
file = BASE_DIR / "data" / "raw" / "Synthetic_Finance_Marketing.csv"
df = pd.read_csv(file)

# Display data
print(df)

print("--------------------------------------------------------------------")

# 1. Numerical distribution
print("\nNumerical Distribution:")
print(df.describe())

# 2. Categorical distribution
print("\nCategorical Distribution:")
print(df.describe(include=["object", "str"]))

# 3. Each column distribution
for col in df.columns:
    print("\nDistribution of:", col)
    print(df[col].value_counts(dropna=False))

# 4. Data types
print("\nData Types:")
print(df.dtypes)

# 5. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

print("--------------------------------------------------------------------")

# 7. Correlation between numerical columns
correlation = df.select_dtypes(include=np.number).corr()

print("\nCorrelation Between Numerical Columns:")
print(correlation)

print("--------------------------------------------------------------------")


# Relationship between categorical columns

categorical_columns = df.select_dtypes(
    include=["object", "str"]
).columns

# Exclude Client_ID
categorical_columns = categorical_columns.drop("Client_ID", errors="ignore")

for col1 in categorical_columns:
    for col2 in categorical_columns:

        if col1 != col2:
            print("\nRelationship:", col1, "and", col2)

            print(pd.crosstab(
                df[col1],
                df[col2]
            ))


print("--------------------------------------------------------------------")

# 9. Find categorical columns
cat_cols = df.select_dtypes(include=["object", "str"]).columns

# Check missing values
print("\nCategorical Missing Values:")
print(df[cat_cols].isnull().sum())

# 10. Apply Mode only to columns having missing values
for col in cat_cols:

    if df[col].isnull().any():

        mode_value = df[col].mode()[0]

        df[col] = df[col].fillna(mode_value)

        print(f"{col} filled with Mode: {mode_value}")

# 11. Verify missing values
print("\nAfter filling:")
print(df[cat_cols].isnull().sum())

print("--------------------------------------------------------------------")
