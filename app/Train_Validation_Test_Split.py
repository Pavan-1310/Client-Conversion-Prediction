import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path



# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load feature-engineered dataset
file_path = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

df = pd.read_csv(file_path)

print("------------------------------------------------------------------------")

# Split 70% for training and 30% for remaining data
train_data, temp_data = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    shuffle=True
)

# Split remaining 30% into validation and testing
validation_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

print("----------------------------------------------------------------------------")

# Save separate CSV files
train_data.to_csv("train_data.csv", index=False)

validation_data.to_csv(
    "validation_data.csv", index=False
)

test_data.to_csv("test_data.csv", index=False)

# Combine all datasets into one CSV
train_data["Dataset_Type"] = "Training"
validation_data["Dataset_Type"] = "Validation"
test_data["Dataset_Type"] = "Testing"

combined_data = pd.concat(
    [train_data, validation_data, test_data],
    ignore_index=True
)

combined_data.to_csv(
    "random_split_dataset_70_15_15.csv",
    index=False
)

print("----------------------------------------------------------------------------")

# Display split details
print("Random splitting completed successfully!")

print("Training rows:", len(train_data))
print("Validation rows:", len(validation_data))
print("Testing rows:", len(test_data))

print("Total rows:", len(df))

print("----------------------------------------------------------------------------")
