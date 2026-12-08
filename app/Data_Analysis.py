import pandas as pd
from pathlib import Path

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
file = BASE_DIR / "data" / "raw" / "Synthetic_Finance_Marketing.csv"
df = pd.read_csv(file)

# Display data
print(df)

print("------------------------------------------------------------------------------------------")

#different types of dimentions for data set
print(df.shape)          # Rows and columns
print(df.ndim)           # Number of dimensions
print(df.shape[0])       # Number of rows
print(df.shape[1])       # Number of columns
print(df.size)           # Total number of elements

print("------------------------------------------------------------------------------------------")

#different data types 
print(df.dtypes)

print("------------------------------------------------------------------------------------------")

# calculate dataset numerical values

print(df.describe())

# Count
print(df.count())

# Sum
print(df.sum(numeric_only=True))

# Mean
print(df.mean(numeric_only=True))

# Median
print(df.median(numeric_only=True))

# Mode
print(df.mode())

# Minimum
print(df.min(numeric_only=True))

# Maximum
print(df.max(numeric_only=True))

print("------------------------------------------------------------------------------------------")

# Find null values in every column
print(df.isnull().sum())

print("------------------------------------------------------------------------------------------")

print("Total Duplicate Rows:")
print(df.duplicated().sum())

print("------------------------------------------------------------------------------------------")

#check duplicate values every column
for col in df.columns:
    print("\nColumn:", col)
    print(df.loc[df[col].duplicated(keep=False), col])

print("------------------------------------------------------------------------------------------")

#unique values in every column
for col in df.columns:
    print("\nColumn:", col)
    print(df[col].unique())


print("------------------------------------------------------------------------------------------")

# numnerical values in columns
print(df.select_dtypes(include="number"))

print("------------------------------------------------------------------------------------------")

#distribution 
df["Content_Engagement"] = df["Content_Engagement"].map({
    "Low": 0,
    "Medium": 1,
    "High": 2
}).fillna(3).astype(int)

# Display encoded data
print("\nEncoded Data:")
print(df[["Content_Engagement"]])


"""# Save processed dataset
output_path = BASE_DIR / "data" / "processed" / "encodingdata.csv"

df.to_csv(output_path, index=False)

print("Encoded dataset saved successfully!")"""