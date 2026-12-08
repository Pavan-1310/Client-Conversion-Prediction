import pandas as pd
import numpy as np
from pathlib import Path

#  Get the project directory dynamically
BASE_DIR = Path(__file__).resolve().parent.parent

#  Input and output file paths
INPUT_FILE = BASE_DIR / "data" / "processed" / "encodingdat_2.csv"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

#  Read the dataset
df = pd.read_csv(INPUT_FILE)

print("--------------------------------------------------------------------------------------")
print("Original Dataset Shape:", df.shape)

#  Cash_To_AUM
# Liquid Cash / Total AUM
df["Cash_To_AUM"] = (
    df["Liquid_Cash"] / df["Total_AUM"].replace(0, np.nan)
)

#  Wealth_Segment
# Create categories based on Total_AUM
q1 = df["Total_AUM"].quantile(0.25)
q3 = df["Total_AUM"].quantile(0.75)

df["Wealth_Segment"] = pd.cut(
    df["Total_AUM"],
    bins=[-np.inf, q1, q3, np.inf],
    labels=["Low", "Medium", "High"]
)

#  Age_Group
# Categorize clients based on age
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[0, 39, 49, 59, np.inf],
    labels=["Young", "Adult", "Middle_Aged", "Senior"]
)

#  Philanthropy
# Calculate philanthropy contribution compared to total wealth
df["Philanthropy_Ratio"] = (
    df["Philanthropy_YTD"] / df["Total_AUM"].replace(0, np.nan)
)

q1_ph = df["Philanthropy_Ratio"].quantile(0.25)
q3_ph = df["Philanthropy_Ratio"].quantile(0.75)

df["Philanthropy"] = pd.cut(
    df["Philanthropy_Ratio"],
    bins=[-np.inf, q1_ph, q3_ph, np.inf],
    labels=["Low", "Medium", "High"]
)

# Remove temporary calculation column
# Corrected: Removed inplace=True
df = df.drop(columns=["Philanthropy_Ratio"])

#  ESG_Allocation
# Create categories based on ESG allocation percentage
q1_esg = df["ESG_Alloc_Pct"].quantile(0.25)
q3_esg = df["ESG_Alloc_Pct"].quantile(0.75)

df["ESG_Allocation"] = pd.cut(
    df["ESG_Alloc_Pct"],
    bins=[-np.inf, q1_esg, q3_esg, np.inf],
    labels=["Low", "Medium", "High"]
)

#  Display newly created columns
new_columns = [
    "Cash_To_AUM",
    "Wealth_Segment",
    "Age_Group",
    "Philanthropy",
    "ESG_Allocation"
]

print("\nFive Newly Created Columns:")
print(df[new_columns].head(10))



#  Check missing values
print("\nMissing Values in New Columns:")
print(df[new_columns].isnull().sum())

#  Save the updated dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

#  Verify saved dataset
final_df = pd.read_csv(OUTPUT_FILE)

print("\nFeature Engineering Completed Successfully!")

print("Final Dataset Shape:", final_df.shape)

print("Total Columns:", len(final_df.columns))

print("Saved File:", OUTPUT_FILE)
