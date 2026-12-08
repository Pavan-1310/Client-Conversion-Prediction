import pandas as pd
from pathlib import Path
from sklearn.preprocessing import OrdinalEncoder
import numpy as np


# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
file = BASE_DIR / "data" / "raw" / "Synthetic_Finance_Marketing.csv"
df = pd.read_csv(file)

# Display data
print(df)

print("------------------------------------------------------------------------------------------")

# Apply One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=["Source_of_Wealth"],
    dtype=int
)

# Display encoded data
print("One-Hot Encoded Data:")
print(df.head())


# Drop Client_ID column
df = df.drop(columns=["Client_ID"])

print("----------------------------------------------------------------")

# Calculate skewness
skew_value = df["Total_AUM"].skew()

print("Skewness of Total_AUM:", skew_value)

# Calculate skewness
skewness = df["Philanthropy_YTD"].skew()

print("Skewness:", skewness)

#Select two numerical columns
columns = ["Total_AUM", "Liquid_Cash"]

print("----------------------------------------------------------------")

#  Select two numerical columns
columns = ["Total_AUM", "Liquid_Cash"]

#  Check original skewness
print("Original Skewness:")
print(df[columns].skew())

#  Apply transformations based on skewness
for col in columns:

    skew_value = df[col].skew()

    print(f"\nColumn: {col}")
    print("Skewness:", skew_value)

    if skew_value > 1.0:

        # Log transformation for positive skewness
        df[col] = np.log1p(df[col])

        print("Log transformation applied")

    elif skew_value < -1.0:

        # Yeo-Johnson handles negative skewness
        from sklearn.preprocessing import PowerTransformer

        transformer = PowerTransformer(
            method="yeo-johnson",
            standardize=False
        )

        df[col] = transformer.fit_transform(df[[col]]).ravel()

        print("Yeo-Johnson transformation applied")

    else:
        print("No transformation required")

#  Check skewness after transformation
print("\nSkewness After Transformation:")
print(df[columns].skew())

print("----------------------------------------------------------------")

# Calculate median
median_value = df["Liquid_Cash"].median()

# Fill missing values with median
df["Liquid_Cash"] = df["Liquid_Cash"].fillna(median_value)


print("----------------------------------------------------------------")

# Apply Ordinal Encoding
encoder = OrdinalEncoder(
    categories=[[1, 2, 3, 4, 5]]
)

df[["Risk_Score"]] = encoder.fit_transform(df[["Risk_Score"]])

# Display encoded values
print("Ordinal Encoded Risk Score:")
print(df[["Risk_Score"]].head(10))

print("----------------------------------------------------------------")

# Move Liquid_Cash column to the last position
column = df.pop("Target_Conversion")
df["Target_Conversion"] = column

# Display updated columns and values
print("\nUpdated Dataset:")
print(df.head(10))

print("----------------------------------------------------------------")


# 1. Remove duplicates
df = df.drop_duplicates()

# 2. Fill missing values using Forward Fill
df[["Age", "Liquid_Cash"]] = df[["Age", "Liquid_Cash"]].ffill()

# 3. Fill Content_Engagement NaN with Mode
mode_value = df["Content_Engagement"].mode()[0]

df["Content_Engagement"] = df["Content_Engagement"].fillna(mode_value)

print("Missing values filled with:", mode_value)

# 4. Encode only existing categories
df["Content_Engagement"] = df["Content_Engagement"].map({
    "Low": 0,
    "Medium": 1,
    "High": 2
})

# 5. Verify
print("\nContent Engagement Values:")
print(df["Content_Engagement"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicates:")
print(df.duplicated().sum())

# 6. Save as a new CSV file
df.to_csv("encodingdat.csv", index=False)

print("\nEncoding Dataset Saved Successfully!")