# XGBoost
# XGBoost builds multiple decision trees sequentially. Each new tree tries to correct the prediction errors made by previous trees to improve the final result.

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

# --------------------------------------------------
# 1. Load Feature Engineered Dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

df = pd.read_csv(INPUT_PATH)

print("Original Dataset Shape:", df.shape)

# --------------------------------------------------
# 2. Remove Duplicate Records
# --------------------------------------------------

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# --------------------------------------------------
# 3. Separate Features and Target
# --------------------------------------------------

X = df.drop("Target_Conversion", axis=1)
y = df["Target_Conversion"]

# Handle any remaining missing values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True))

# --------------------------------------------------
# 4. Training and Testing Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 5. Calculate Class Imbalance
# --------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_weight = negative_count / positive_count

# --------------------------------------------------
# 6. Define XGBoost Classifier
# --------------------------------------------------

xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
    scale_pos_weight=scale_weight
)

# --------------------------------------------------
# 7. Hyperparameter Tuning
# --------------------------------------------------

param_grid = {
    "n_estimators": [5, 10, 15, 20],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.2],
    "reg_lambda": [1, 5, 10]
}

random_search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_grid,
    n_iter=30,
    scoring="roc_auc",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("\nXGBoost Hyperparameter Tuning Started...")

random_search.fit(X_train, y_train)

# --------------------------------------------------
# 8. Best Model
# --------------------------------------------------

best_model = random_search.best_estimator_

print("\nBest XGBoost Parameters:")
print(random_search.best_params_)

# --------------------------------------------------
# 9. Predictions on Tested Data
# --------------------------------------------------

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 10. Evaluation Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

# --------------------------------------------------
# 11. Display Results
# --------------------------------------------------

print("\n========================================")
print("       XGBOOST TEST DATA RESULTS")
print("========================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nBest Cross-Validation ROC-AUC:",
      round(random_search.best_score_, 4))

print("\nXGBoost Model Evaluation Completed Successfully!")


print("--------------------------------------------------------------------------------")

# increasing matrixes


import pandas as pd
import numpy as np

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Project Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "XGBoost_Dataset.csv"
)

# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

df = df.drop_duplicates()

print("After Removing Duplicates:", df.shape)

# Remove ID column if available
if "Client_ID" in df.columns:
    df.drop(columns=["Client_ID"], inplace=True)

# Separate features and target
X = df.drop(columns=["Target_Conversion"])
y = df["Target_Conversion"]

# Check target values
if y.isna().any() or set(y.unique()) != {0, 1}:
    raise ValueError(
        "Target_Conversion must contain only 0 and 1 "
        "with no missing values."
    )

# --------------------------------------------------
# 3. Identify Numerical and Categorical Columns
# --------------------------------------------------

numeric_columns = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# --------------------------------------------------
# 4. Split Training and Testing Data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split training data for validation
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nTraining Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 5. Calculate Class Imbalance
# --------------------------------------------------

negative = (y_fit == 0).sum()
positive = (y_fit == 1).sum()

scale_weight = negative / positive

# --------------------------------------------------
# 6. XGBoost Model
# --------------------------------------------------

xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=1,
    scale_pos_weight=scale_weight
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", xgb)
])

# --------------------------------------------------
# 7. Hyperparameter Tuning
# --------------------------------------------------

param_grid = {
    "model__n_estimators": [5, 10, 15, 20],
    "model__max_depth": [3, 4, 5, 6, 7],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5],
    "model__gamma": [0, 0.1, 0.2],
    "model__reg_lambda": [1, 2, 5],
    "model__reg_alpha": [0, 0.1, 0.5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=30,
    scoring="roc_auc",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

print("\nXGBoost Hyperparameter Tuning Started...")

random_search.fit(X_fit, y_fit)

best_model = random_search.best_estimator_

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest CV ROC-AUC:")
print(random_search.best_score_)

# --------------------------------------------------
# 8. Optimize Classification Threshold
# Using Validation Data Only
# --------------------------------------------------

val_prob = best_model.predict_proba(X_val)[:, 1]

best_threshold = 0.50
best_mean_score = -1

for threshold in np.arange(0.10, 0.91, 0.01):

    val_pred = (val_prob >= threshold).astype(int)

    acc = accuracy_score(y_val, val_pred)

    prec = precision_score(
        y_val, val_pred, zero_division=0
    )

    rec = recall_score(
        y_val, val_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    mean_score = np.mean([acc, prec, rec, f1])

    if mean_score > best_mean_score:
        best_mean_score = mean_score
        best_threshold = threshold

print("\nOptimized Threshold:", best_threshold)

# --------------------------------------------------
# 9. Train Best Model on Full Training Data
# --------------------------------------------------

best_model.fit(X_train, y_train)

# --------------------------------------------------
# 10. Testing Predictions
# --------------------------------------------------

y_prob = best_model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= best_threshold).astype(int)

# --------------------------------------------------
# 11. Calculate Testing Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

print("\n========== XGBOOST TESTING RESULTS ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

# --------------------------------------------------
# 12. Classification Report
# --------------------------------------------------

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 13. Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# --------------------------------------------------
# 14. Create One CSV with All Results
# --------------------------------------------------

# Testing predictions
prediction_results = pd.DataFrame({
    "Record_Type": "Testing_Prediction",
    "Actual_Target": y_test.to_numpy(),
    "Predicted_Target": y_pred,
    "Conversion_Probability": y_prob,
    "Metric": None,
    "Score": np.nan
})

# Evaluation metrics
metric_results = pd.DataFrame({
    "Record_Type": ["Evaluation_Metric"] * 5,
    "Actual_Target": [np.nan] * 5,
    "Predicted_Target": [np.nan] * 5,
    "Conversion_Probability": [np.nan] * 5,
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ]
})

# Confusion matrix results
confusion_results = pd.DataFrame({
    "Record_Type": ["Confusion_Matrix"] * 4,
    "Actual_Target": [0, 0, 1, 1],
    "Predicted_Target": [0, 1, 0, 1],
    "Conversion_Probability": [np.nan] * 4,
    "Metric": [
        "True Negative",
        "False Positive",
        "False Negative",
        "True Positive"
    ],
    "Score": [
        cm[0, 0],
        cm[0, 1],
        cm[1, 0],
        cm[1, 1]
    ]
})

# Combine everything into one CSV
final_results = pd.concat(
    [
        prediction_results,
        metric_results,
        confusion_results
    ],
    ignore_index=True
)

final_results.to_csv(OUTPUT_FILE, index=False)

print("XGBoost Dataset Saved Successfully!")
print("File:", OUTPUT_FILE)

print("---------------------------------------------------------------------------------------")

# CatBoost
#CatBoost builds multiple decision trees sequentially. Each new tree learns from the errors made by previous trees to improve prediction performance.

import pandas as pd
import numpy as np

from pathlib import Path

from catboost import CatBoostClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Load Feature Engineered Dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# --------------------------------------------------
# 2. Remove Duplicate Records
# --------------------------------------------------

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# --------------------------------------------------
# 3. Separate Features and Target
# --------------------------------------------------

X = df.drop("Target_Conversion", axis=1)
y = df["Target_Conversion"]

# Identify categorical columns if any
categorical_columns = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# Convert categorical values to strings
for col in categorical_columns:
    X[col] = X[col].fillna("Missing").astype(str)

# Handle any remaining missing numerical values
numerical_columns = X.select_dtypes(
    include=np.number
).columns

X[numerical_columns] = X[numerical_columns].replace(
    [np.inf, -np.inf], np.nan
)

X[numerical_columns] = X[numerical_columns].fillna(
    X[numerical_columns].median()
)

# --------------------------------------------------
# 4. Split Training and Testing Data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 5. Split Training Data into Training and Validation
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# --------------------------------------------------
# 6. Define CatBoost Classifier
# --------------------------------------------------

cat_model = CatBoostClassifier(
    iterations=1500,
    learning_rate=0.03,
    depth=6,
    loss_function="Logloss",
    eval_metric="AUC",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=100,
    early_stopping_rounds=100,
    allow_writing_files=False
)

# --------------------------------------------------
# 7. Train CatBoost Model
# --------------------------------------------------

print("\nCatBoost Model Training Started...")

cat_model.fit(
    X_fit,
    y_fit,
    cat_features=categorical_columns,
    eval_set=(X_val, y_val),
    use_best_model=True
)

print("\nCatBoost Model Training Completed!")

# --------------------------------------------------
# 8. Predict Testing Data
# --------------------------------------------------

y_pred = cat_model.predict(X_test)

y_probability = cat_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 9. Calculate Testing Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

# --------------------------------------------------
# 10. Display Testing Results
# --------------------------------------------------

print("\n======================================")
print(" CATBOOST TESTING DATA PERFORMANCE")
print("======================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")
print(f"ROC-AUC   : {roc_auc * 100:.2f}%")

# --------------------------------------------------
# 11. Confusion Matrix
# --------------------------------------------------

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------------------------
# 12. Classification Report
# --------------------------------------------------

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nCatBoost Testing Evaluation Completed!")

print("-------------------------------------------------------------")

# increase matrix values


import pandas as pd
import numpy as np

from pathlib import Path

from catboost import CatBoostClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve
)


# --------------------------------------------------
# 1. Define Project Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "feature_engineered_data.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "CatBoost_dataset.csv"
)


# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

df = df.drop_duplicates().copy()

print("Dataset Shape After Removing Duplicates:", df.shape)

if "Target_Conversion" not in df.columns:
    raise ValueError("Target_Conversion column not found!")

if df["Target_Conversion"].isna().any():
    raise ValueError("Target_Conversion contains missing values!")

# Preserve original dataset for final CSV
output_df = df.copy()

# Remove Client_ID from model features only
model_df = df.drop(columns=["Client_ID"], errors="ignore").copy()

# Separate features and target
X = model_df.drop(columns=["Target_Conversion"])
y = model_df["Target_Conversion"].astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError(
        "Target_Conversion must contain both 0 and 1."
    )

# Encode categorical columns
X = pd.get_dummies(
    X,
    dummy_na=True,
    dtype=int
)

# Replace infinity values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove completely empty columns
X = X.dropna(axis=1, how="all")

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")

print("\nFeatures After Encoding:", X.shape)


# --------------------------------------------------
# 3. Train and Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# --------------------------------------------------
# 4. Training and Validation Split
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nModel Fitting Data:", X_fit.shape)
print("Validation Data:", X_val.shape)


# --------------------------------------------------
# 5. Define CatBoost Model
# --------------------------------------------------

# CatBoost handles class imbalance internally.
# This also avoids the class_weights cloning error.

cat_model = CatBoostClassifier(
    loss_function="Logloss",
    eval_metric="AUC",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=0,
    allow_writing_files=False,
    thread_count=-1
)


# --------------------------------------------------
# 6. Hyperparameter Tuning
# --------------------------------------------------

param_grid = {
    "iterations": [5, 10, 15, 20],
    "depth": [4, 5, 6, 7, 8],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7, 9],
    "random_strength": [0.1, 0.5, 1, 2],
    "border_count": [64, 128, 254]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=cat_model,
    param_distributions=param_grid,
    n_iter=30,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)

print("\nCatBoost Hyperparameter Tuning Started...")

random_search.fit(X_fit, y_fit)

print("\nBest Parameters:")

for parameter, value in random_search.best_params_.items():
    print(parameter, ":", value)

print(
    "\nBest Cross Validation ROC-AUC:",
    round(random_search.best_score_, 4)
)


# --------------------------------------------------
# 7. Find Best Classification Threshold
# --------------------------------------------------

best_model = random_search.best_estimator_

val_probabilities = best_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_probabilities)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1] + recall_values[:-1] + 1e-10
    )
)

best_threshold = thresholds[np.argmax(f1_values)]

print("\nBest Classification Threshold:", best_threshold)


# --------------------------------------------------
# 8. Train Final CatBoost Model
# --------------------------------------------------

final_model = CatBoostClassifier(
    **random_search.best_params_,
    loss_function="Logloss",
    eval_metric="AUC",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=0,
    allow_writing_files=False,
    thread_count=-1
)

# Train using the complete 80% training dataset
final_model.fit(X_train, y_train)

print("\nFinal CatBoost Model Training Completed!")


# --------------------------------------------------
# 9. Generate Predictions
# --------------------------------------------------

train_prob = final_model.predict_proba(X_train)[:, 1]

test_prob = final_model.predict_proba(X_test)[:, 1]

val_pred = (
    val_probabilities >= best_threshold
).astype(int)

train_pred = (
    train_prob >= best_threshold
).astype(int)

test_pred = (
    test_prob >= best_threshold
).astype(int)


# --------------------------------------------------
# 10. Evaluation Function
# --------------------------------------------------

def evaluate_model(actual, predicted, probabilities):

    return {
        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "F1_Score": f1_score(
            actual,
            predicted,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            actual,
            probabilities
        )
    }


# Calculate all metrics
train_results = evaluate_model(
    y_train,
    train_pred,
    train_prob
)

validation_results = evaluate_model(
    y_val,
    val_pred,
    val_probabilities
)

test_results = evaluate_model(
    y_test,
    test_pred,
    test_prob
)


# --------------------------------------------------
# 11. Display Training Results
# --------------------------------------------------

print("\n==========================================")
print("       CATBOOST TRAINING RESULTS")
print("==========================================")

for metric, value in train_results.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 12. Display Validation Results
# --------------------------------------------------

print("\n==========================================")
print("      CATBOOST VALIDATION RESULTS")
print("==========================================")

for metric, value in validation_results.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 13. Display Testing Results
# --------------------------------------------------

print("\n==========================================")
print("       CATBOOST TESTING RESULTS")
print("==========================================")

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")

print("\nBest Classification Threshold:", best_threshold)


# --------------------------------------------------
# 14. Predict Entire Dataset
# --------------------------------------------------

all_probabilities = final_model.predict_proba(X)[:, 1]

all_predictions = (
    all_probabilities >= best_threshold
).astype(int)


# --------------------------------------------------
# 15. Dataset Split Information
# --------------------------------------------------

output_df["Dataset_Split"] = "Training"

output_df.loc[X_test.index, "Dataset_Split"] = "Testing"

# Mark validation records separately for reference.
# These records are also included in final model training.

output_df["Threshold_Validation_Set"] = 0

output_df.loc[X_val.index, "Threshold_Validation_Set"] = 1


# --------------------------------------------------
# 16. Save Predictions
# --------------------------------------------------

output_df["Predicted_Conversion"] = all_predictions

output_df["Prediction_Probability"] = all_probabilities


# --------------------------------------------------
# 17. Save All Evaluation Metrics
# --------------------------------------------------

for metric, value in train_results.items():
    output_df["Train_" + metric] = value

for metric, value in validation_results.items():
    output_df["Validation_" + metric] = value

for metric, value in test_results.items():
    output_df["Test_" + metric] = value


# Save threshold and best CV score
output_df["Best_Threshold"] = best_threshold

output_df["Best_CV_ROC_AUC"] = random_search.best_score_


# Save best hyperparameters
for parameter, value in random_search.best_params_.items():
    output_df["Best_" + parameter] = value


# --------------------------------------------------
# 18. Save ONE CSV File
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 19. Final Output
# --------------------------------------------------

print("\n==========================================")
print("   CATBOOST PROCESS COMPLETED SUCCESSFULLY")
print("==========================================")

print("\nOriginal Dataset Shape:", df.shape)

print("\nFinal Dataset Shape:", output_df.shape)

print("\nAll Evaluation Results Saved!")

print("\nOutput CSV File:")

print(OUTPUT_FILE)

print("\n CatBoost CSV file has been created.")


print("-------------------------------------------------------------------------------")

# LightGBM
#LightGBM builds multiple decision trees one after another.Each new tree tries to correct the errors made by the previous trees.


import pandas as pd
import numpy as np

from pathlib import Path

from lightgbm import LGBMClassifier, early_stopping, log_evaluation

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Load Feature Engineered Dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.csv"
)

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# --------------------------------------------------
# 2. Remove Duplicate Records
# --------------------------------------------------

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# --------------------------------------------------
# 3. Separate Features and Target
# --------------------------------------------------

X = df.drop("Target_Conversion", axis=1)
y = df["Target_Conversion"]

# Identify categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

# Convert categorical columns into category dtype
for col in categorical_columns:
    X[col] = X[col].astype("category")

# Handle infinity values
X = X.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# 4. Split Training and Testing Data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 5. Split Training Data into Fit and Validation
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# --------------------------------------------------
# 6. Define LightGBM Classifier
# --------------------------------------------------

lgbm_model = LGBMClassifier(
    boosting_type="gbdt",
    objective="binary",
    n_estimators=50,
    learning_rate=0.03,
    max_depth=-1,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)


# --------------------------------------------------
# 7. Train LightGBM Model
# --------------------------------------------------

print("\nLightGBM Model Training Started...")

lgbm_model.fit(
    X_fit,
    y_fit,
    eval_X=X_val,
    eval_y=y_val,
    eval_metric="auc",
    categorical_feature=categorical_columns,
    callbacks=[
        early_stopping(stopping_rounds=100),
        log_evaluation(period=100)
    ]
)

print("\nLightGBM Model Training Completed!")

# --------------------------------------------------
# 8. Predict Testing Data
# --------------------------------------------------

y_pred = lgbm_model.predict(X_test)

y_probability = lgbm_model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 9. Calculate Testing Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

# --------------------------------------------------
# 10. Display Testing Results
# --------------------------------------------------

print("\n======================================")
print(" LIGHTGBM TESTING DATA PERFORMANCE")
print("======================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")
print(f"ROC-AUC   : {roc_auc * 100:.2f}%")

# --------------------------------------------------
# 11. Confusion Matrix
# --------------------------------------------------

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

# --------------------------------------------------
# 12. Classification Report
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nLightGBM Testing Evaluation Completed!")

print("---------------------------------------------------------------------------------------------------")

# increasing matrix

import pandas as pd
import numpy as np

from pathlib import Path

from lightgbm import LGBMClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "LightGBM_dataset.csv"
)

df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# 2. Remove Duplicates

df = df.drop_duplicates().copy()

print("Dataset Shape After Removing Duplicates:", df.shape)

# 3. Separate Features and Target

X = df.drop("Target_Conversion", axis=1).copy()
y = df["Target_Conversion"].copy()

# Convert categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

for col in categorical_columns:
    X[col] = (
        X[col]
        .fillna("Missing")
        .astype("category")
    )

# Handle infinity values
X = X.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# 4. Training and Testing Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# --------------------------------------------------
# 5. Training and Validation Split
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# --------------------------------------------------
# 6. Define LightGBM Model
# --------------------------------------------------

lgbm_model = LGBMClassifier(
    objective="binary",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# --------------------------------------------------
# 7. Hyperparameter Search Space
# --------------------------------------------------

param_grid = {
    "n_estimators": [5, 10, 15, 20],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
    "num_leaves": [15, 20, 31, 40, 50, 63],
    "max_depth": [-1, 5, 7, 9, 12],
    "min_child_samples": [10, 15, 20, 30, 40, 50],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "subsample_freq": [1],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.01, 0.1, 0.5, 1.0],
    "reg_lambda": [0.01, 0.1, 0.5, 1.0, 2.0]
}

# --------------------------------------------------
# 8. Stratified Cross Validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=lgbm_model,
    param_distributions=param_grid,
    n_iter=30,
    scoring="roc_auc",
    cv=cv,
    verbose=1,
    random_state=42,
    n_jobs=-1,
    refit=True
)

# --------------------------------------------------
# 9. Hyperparameter Tuning
# --------------------------------------------------

print("\nLightGBM Hyperparameter Tuning Started...")

random_search.fit(
    X_fit,
    y_fit
)

print("\nHyperparameter Tuning Completed!")

print("\nBest Parameters:")
print(random_search.best_params_)

print(
    "\nBest Cross Validation ROC-AUC:",
    round(random_search.best_score_ * 100, 2), "%"
)

# --------------------------------------------------
# 10. Validation Threshold Optimization
# --------------------------------------------------

best_model = random_search.best_estimator_

val_probability = best_model.predict_proba(X_val)[:, 1]

best_threshold = 0.50
best_f1 = -1

for threshold in np.arange(0.20, 0.81, 0.01):

    val_pred = (
        val_probability >= threshold
    ).astype(int)

    current_f1 = f1_score(
        y_val,
        val_pred,
        zero_division=0
    )

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_threshold = threshold

print("\nBest Validation Threshold:", round(best_threshold, 2))
print("Best Validation F1 Score:", round(best_f1 * 100, 2), "%")

# --------------------------------------------------
# 11. Train Final Model on Complete Training Data
# --------------------------------------------------

print("\nFinal LightGBM Model Training Started...")

final_model = LGBMClassifier(
    **random_search.best_params_,
    objective="binary",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

final_model.fit(
    X_train,
    y_train
)

print("\nFinal LightGBM Model Training Completed!")

# --------------------------------------------------
# 12. Testing Data Predictions
# --------------------------------------------------

y_probability = final_model.predict_proba(X_test)[:, 1]

y_pred = (
    y_probability >= best_threshold
).astype(int)

# --------------------------------------------------
# 13. Calculate Testing Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

# --------------------------------------------------
# 14. Display Testing Results
# --------------------------------------------------

print("\n==========================================")
print(" LIGHTGBM TESTING DATA PERFORMANCE")
print("==========================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")
print(f"ROC-AUC   : {roc_auc * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# --------------------------------------------------
# 15. Prepare One Complete Results Dataset
# --------------------------------------------------

results_df = df.copy()

results_df["Dataset_Split"] = "Training"

results_df.loc[
    X_test.index,
    "Dataset_Split"
] = "Testing"

results_df["Predicted_Conversion"] = np.nan

results_df["Conversion_Probability"] = np.nan

# Store predictions only for testing records
results_df.loc[
    X_test.index,
    "Predicted_Conversion"
] = y_pred

results_df.loc[
    X_test.index,
    "Conversion_Probability"
] = y_probability

# --------------------------------------------------
# 16. Add All Evaluation Metrics to Same CSV
# --------------------------------------------------

results_df["Accuracy"] = accuracy

results_df["Precision"] = precision

results_df["Recall"] = recall

results_df["F1_Score"] = f1

results_df["ROC_AUC"] = roc_auc

results_df["Best_Threshold"] = best_threshold

results_df["Best_CV_ROC_AUC"] = random_search.best_score_

# --------------------------------------------------
# 17. Save Only One CSV File
# --------------------------------------------------

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==========================================")
print(" LIGHTGBM RESULTS SAVED SUCCESSFULLY")
print("==========================================")

print("Output File:", OUTPUT_FILE)

print("Total Records Saved:", len(results_df))

print("\n LightGBM Results Saved in One CSV File!")

print("-------------------------------------------------------------------------")