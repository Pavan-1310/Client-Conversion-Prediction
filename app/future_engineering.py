import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler


# 1. Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Input and output paths
INPUT_FILE = BASE_DIR / "data" / "processed" / "encodingdat_2.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

# 3. Read dataset
if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(df)

print("-------------------------------------------------------------------------------------")

# created five columns and added to the originalcsv file

#  Cash_To_AUM
df["Cash_To_AUM"] = (
    df["Liquid_Cash"] / df["Total_AUM"].replace(0, np.nan)
)

#  Wealth_Segment
q1 = df["Total_AUM"].quantile(0.25)
q3 = df["Total_AUM"].quantile(0.75)

df["Wealth_Segment"] = np.select(
    [
        df["Total_AUM"].notna() & (df["Total_AUM"] <= q1),
        df["Total_AUM"].notna() & (df["Total_AUM"] <= q3)
    ],
    ["Low", "Medium"],
    default="High"
)

df.loc[df["Total_AUM"].isna(), "Wealth_Segment"] = np.nan

#  Age_Group
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 39, 49, 59, np.inf],
    labels=["Young", "Adult", "Middle_Aged", "Senior"],
    include_lowest=True
)

#  Philanthropy Ratio
df["Philanthropy_Ratio"] = (
    df["Philanthropy_YTD"] / df["Total_AUM"].replace(0, np.nan)
)

q1_ph = df["Philanthropy_Ratio"].quantile(0.25)
q3_ph = df["Philanthropy_Ratio"].quantile(0.75)

df["Philanthropy"] = np.select(
    [
        df["Philanthropy_Ratio"].notna() & (df["Philanthropy_Ratio"] <= q1_ph),
        df["Philanthropy_Ratio"].notna() & (df["Philanthropy_Ratio"] <= q3_ph)
    ],
    ["Low", "Medium"],
    default="High"
)

df.loc[df["Philanthropy_Ratio"].isna(), "Philanthropy"] = np.nan

# Remove temporary column
df = df.drop(columns=["Philanthropy_Ratio"])

#  ESG Allocation
q1_esg = df["ESG_Alloc_Pct"].quantile(0.25)
q3_esg = df["ESG_Alloc_Pct"].quantile(0.75)

df["ESG_Allocation"] = np.select(
    [
        df["ESG_Alloc_Pct"].notna() & (df["ESG_Alloc_Pct"] <= q1_esg),
        df["ESG_Alloc_Pct"].notna() & (df["ESG_Alloc_Pct"] <= q3_esg)
    ],
    ["Low", "Medium"],
    default="High"
)

df.loc[df["ESG_Alloc_Pct"].isna(), "ESG_Allocation"] = np.nan
print("-------------------------------------------------------------------------------------")


print("-------------------------------------------------------------------------------------")

#  Encode categorical columns
encoding_maps = {
    "Wealth_Segment": {
        "Low": 0, "Medium": 1, "High": 2
    },
    "Age_Group": {
        "Young": 0, "Adult": 1, "Middle_Aged": 2, "Senior": 3
    },
    "Philanthropy": {
        "Low": 0, "Medium": 1, "High": 2
    },
    "ESG_Allocation": {
        "Low": 0, "Medium": 1, "High": 2
    }
}

for column, mapping in encoding_maps.items():
    df[column] = df[column].map(mapping).astype("Int64")

# 10. Arrange new columns at the end
last_columns = [
    "Cash_To_AUM",
    "Wealth_Segment",
    "Age_Group",
    "Philanthropy",
    "ESG_Allocation",
    "Target_Conversion"
]

other_columns = [
    col for col in df.columns if col not in last_columns
]

df = df[other_columns + last_columns]

# 11. Display newly created columns
print("\nNewly Created and Encoded Columns:")
print(df[last_columns].head(10))

# 12. Verify encoded values
print("\nEncoded Values:")

for column in encoding_maps:
    print(column, ":", sorted(df[column].dropna().unique()))

# 13. Check data types
print("\nData Types:")
print(df[last_columns].dtypes)

# 14. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 15. Create output folder
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# 16. Save final dataset
df.to_csv(OUTPUT_FILE, index=False)

# 17. Read saved CSV to verify
final_df = pd.read_csv(OUTPUT_FILE)

print("\nFeature Engineering Completed Successfully!")
print("Original Shape:", len(df))
print("Final Dataset Shape:", final_df.shape)
print("Total Columns:", len(final_df.columns))
print("Saved File:", OUTPUT_FILE)

print("\nSaved CSV Preview:")
print(final_df.head())

print("\nDuplicate Records:", final_df.duplicated().sum())
print("\nSaved CSV Null Values:")
print(final_df.isnull().sum())

print("\nCSV file saved and verified successfully!")

print("---------------------------------------------------------------------------------------")

# Select required numerical columns
columns_to_standardize = [
    "Age",
    "Total_AUM",
    "Liquid_Cash",
    "Risk_Score",
    "ESG_Alloc_Pct",
    "Philanthropy_YTD",
    "Cash_To_AUM"
]

# Apply standardization
scaler = StandardScaler()
df[columns_to_standardize] = scaler.fit_transform(
    df[columns_to_standardize]
)

# Save as a new CSV file
df.to_csv(
    "standardized_feature_engineered_data.csv",
    index=False
)

print("Standardization completed successfully!")
