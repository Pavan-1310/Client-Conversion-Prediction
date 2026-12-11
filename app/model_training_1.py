import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load feature-engineered dataset
file_path = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

df = pd.read_csv(file_path)

print("---------------------------------------------------------------------------------")

#model training

#Logistic Regression classification and evaluate the model using these five metrics:

#  Separate Features and Target
# X(Independent Variables) and y(Dependent Variable)

X = df.drop(columns=["Target_Conversion"])
y = df["Target_Conversion"]


# 3. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


#  Create Pipeline
#A Pipeline combines multiple machine learning operations into one workflow.

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000))
])


#  Hyperparameter Tuning
# Hyperparameter tuning is the process of testing different model settings to find a combination that gives the best validation performance.

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"],
    "model__class_weight": [None, "balanced"]
}


#  GridSearchCV
# It automatically tests different combinations of hyperparameters and identifies the combination with the highest cross-validation ROC-AUC score.
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
    refit=True
)

grid_search.fit(X_train, y_train)


#  Best Model

best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation ROC-AUC:")
print(grid_search.best_score_)


#  Predictions on Training Dataset

y_train_pred = best_model.predict(X_train)

y_train_prob = best_model.predict_proba(X_train)[:, 1]


#  Calculate Training Metrics

train_accuracy = accuracy_score(y_train, y_train_pred)

train_precision = precision_score(
    y_train, y_train_pred, zero_division=0
)

train_recall = recall_score(
    y_train, y_train_pred, zero_division=0
)

train_f1 = f1_score(
    y_train, y_train_pred, zero_division=0
)

train_roc_auc = roc_auc_score(
    y_train, y_train_prob
)


#  Display Training Results

print("\n========== TRAINING DATASET RESULTS ==========")

print("Accuracy  :", train_accuracy)
print("Precision :", train_precision)
print("Recall    :", train_recall)
print("F1-Score  :", train_f1)
print("ROC-AUC   :", train_roc_auc)


#  Confusion Matrix
#Confusion Matrix is a table that compares actual values with predicted values.

print("\nConfusion Matrix:")
print(confusion_matrix(y_train, y_train_pred))


#  Classification Report
#provides a detailed evaluation for each class.

print("\nClassification Report:")
print(classification_report(y_train, y_train_pred))


#  Test Dataset Evaluation

y_test_pred = best_model.predict(X_test)

y_test_prob = best_model.predict_proba(X_test)[:, 1]

print("\n========== TEST DATASET RESULTS ==========")

print("Accuracy  :", accuracy_score(y_test, y_test_pred))

print("Precision :", precision_score(
    y_test, y_test_pred, zero_division=0
))

print("Recall    :", recall_score(
    y_test, y_test_pred, zero_division=0
))

print("F1-Score  :", f1_score(
    y_test, y_test_pred, zero_division=0
))

print("ROC-AUC   :", roc_auc_score(
    y_test, y_test_prob
))

print("----------------------------------------------------------------------------------------------")

# increasing the matrixes

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# 1. Load Dataset

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

output_path = BASE_DIR / "data" / "processed" / "logistic_regression_results.csv"

df = pd.read_csv(input_path)


# 2. Remove Duplicates

df = df.drop_duplicates()

# Separate X and y

X = df.drop(
    columns=["Target_Conversion", "Client_ID"],
    errors="ignore"
)

y = df["Target_Conversion"]

# Check target values

if y.isnull().any():
    raise ValueError("Target_Conversion contains missing values.")

if set(y.unique()) != {0, 1}:
    raise ValueError("Target_Conversion must contain both 0 and 1.")

# 3. Identify Columns

numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# 4. Numerical Preprocessing

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 5. Categorical Preprocessing

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 6. Combine Preprocessing

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# 7. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 8. Create Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=3000))
])

# 9. Hyperparameter Tuning

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"],
    "model__class_weight": [None, "balanced"]
}

# 10. GridSearchCV

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True
)

grid_search.fit(X_train, y_train)

# 11. Best Model

best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print(
    "\nBest Cross Validation ROC-AUC:",
    round(grid_search.best_score_ * 100, 2), "%"
)

# 12. Evaluation Function

def evaluate_model(X_data, y_actual, dataset_name):

    y_pred = best_model.predict(X_data)

    y_prob = best_model.predict_proba(X_data)[:, 1]

    accuracy = accuracy_score(y_actual, y_pred) * 100

    precision = precision_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    recall = recall_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    f1 = f1_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    roc_auc = roc_auc_score(
        y_actual, y_prob
    ) * 100

    print(f"\n========== {dataset_name} RESULTS ==========")

    print(f"Accuracy  : {accuracy:.2f}%")
    print(f"Precision : {precision:.2f}%")
    print(f"Recall    : {recall:.2f}%")
    print(f"F1-Score  : {f1:.2f}%")
    print(f"ROC-AUC   : {roc_auc:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_actual, y_pred))

    return {
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    }

# 13. Training Evaluation

train_results = evaluate_model(
    X_train,
    y_train,
    "Training"
)

# 14. Testing Evaluation

test_results = evaluate_model(
    X_test,
    y_test,
    "Testing"
)

# 15. Save Results in New CSV

results_df = pd.DataFrame([
    train_results,
    test_results
])

# Add best model information

results_df["Best_C"] = grid_search.best_params_["model__C"]

results_df["Best_Solver"] = grid_search.best_params_["model__solver"]

results_df["Best_Class_Weight"] = str(
    grid_search.best_params_["model__class_weight"]
)

results_df["Best_CV_ROC_AUC"] = grid_search.best_score_ * 100

# Save CSV file

results_df.to_csv(output_path, index=False)

print("\nResults saved successfully!")
print("File Location:", output_path)

print("\nSaved Logistic Regression Results:")
print(results_df)

print("-------------------------------------------------------------------------------------")

#Random Forest.

# Random Forest is a supervised machine learning algorithm used for both Classification and Regression problems.
#It works by creating multiple Decision Trees and combining their results to make one final prediction.

# RANDOM FOREST CLASSIFICATION AND MODEL EVALUATION

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

#  Load Dataset

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.csv"
)

output_path = (
    BASE_DIR / "data" / "processed" /
    "random_forest_results.csv"
)

df = pd.read_csv(input_path)

print("Original Dataset Shape:", df.shape)

#  Remove Duplicates

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

#  Separate Features and Target

X = df.drop(
    columns=["Target_Conversion", "Client_ID"],
    errors="ignore"
)

y = df["Target_Conversion"]

# Check Target Values

if y.isnull().any():
    raise ValueError("Target_Conversion contains missing values.")

if set(y.unique()) != {0, 1}:
    raise ValueError("Target_Conversion must contain both 0 and 1.")

#  Numerical Preprocessing

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

#  Categorical Preprocessing

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

#  Combine Preprocessing

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

#  Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

#  Create Random Forest Pipeline

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

print("------------------------------------------------------------------------------------------")


# --------------------------------------------------
# 1. HYPERPARAMETER TUNING
# --------------------------------------------------

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

param_grid = {
    "model__n_estimators": [5, 10, 15, 20, 25],
    "model__max_depth": [None, 10, 15, 20, 25, 30, 40],
    "model__min_samples_split": [2, 3, 5, 8, 10, 15],
    "model__min_samples_leaf": [1, 2, 3, 4, 5],
    "model__max_features": ["sqrt", "log2", 0.5, 0.7],
    "model__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],
    "model__criterion": ["gini", "entropy", "log_loss"]
}

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=80,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    random_state=42,
    refit=True,
    verbose=1
)

print("\nRandom Forest Hyperparameter Tuning Started...")

random_search.fit(X_fit, y_fit)

best_model = random_search.best_estimator_

# --------------------------------------------------
# 2. RANGE DISTANCE FUNCTION
# --------------------------------------------------

def range_distance(value, lower, upper):

    if value < lower:
        return lower - value

    elif value > upper:
        return value - upper

    return 0.0

# --------------------------------------------------
# 3. OPTIMIZE CLASSIFICATION THRESHOLD
# --------------------------------------------------

val_prob = best_model.predict_proba(X_val)[:, 1]

best_threshold = 0.50
best_score = float("inf")

for threshold in np.arange(0.05, 0.96, 0.005):

    val_pred = (val_prob >= threshold).astype(int)

    accuracy = accuracy_score(y_val, val_pred)
    precision = precision_score(
        y_val, val_pred, zero_division=0
    )
    recall = recall_score(
        y_val, val_pred, zero_division=0
    )
    f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    score = (
        range_distance(accuracy, 0.80, 0.85) * 1.0
        + range_distance(precision, 0.80, 0.85) * 2.0
        + range_distance(recall, 0.70, 0.75) * 1.0
        + range_distance(f1, 0.70, 0.75) * 1.0
    )

    if score < best_score:
        best_score = score
        best_threshold = threshold

print("\nBest Classification Threshold:",
      round(best_threshold, 3))

# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(X_data, y_actual, dataset_name):

    y_prob = best_model.predict_proba(X_data)[:, 1]

    y_pred = (
        y_prob >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_actual, y_pred
    ) * 100

    precision = precision_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    recall = recall_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    f1 = f1_score(
        y_actual, y_pred, zero_division=0
    ) * 100

    roc_auc = roc_auc_score(
        y_actual, y_prob
    ) * 100

    print(f"\n========== {dataset_name} RESULTS ==========")

    print(f"Accuracy  : {accuracy:.2f}%")
    print(f"Precision : {precision:.2f}%")
    print(f"Recall    : {recall:.2f}%")
    print(f"F1-Score  : {f1:.2f}%")
    print(f"ROC-AUC   : {roc_auc:.2f}%")

    return {
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc
    }

# --------------------------------------------------
# 5. TRAINING DATASET EVALUATION
# --------------------------------------------------

train_results = evaluate_model(
    X_fit,
    y_fit,
    "Training"
)

# --------------------------------------------------
# 6. TESTING DATASET EVALUATION
# --------------------------------------------------

test_results = evaluate_model(
    X_test,
    y_test,
    "Testing"
)

# --------------------------------------------------
# 7. SAVE ONLY FIVE METRICS
# --------------------------------------------------

results_df = pd.DataFrame([
    train_results,
    test_results
])

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nRandom Forest Results Saved Successfully!")

print("\nFile Location:")
print(output_path)

print("\nSaved Five Metrics:")
print(results_df.to_string(index=False))

print("\nRandom Forest Classification Completed!")


print("------------------------------------------------------------------------")

# extra trees
# It is based on multiple Decision Trees. Instead of depending on a single decision tree, it creates many decision trees and combines their predictions to produce the final result.

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "feature_engineered_data.csv"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "extra_trees_test_predictions.csv"

# 2. Load Dataset
df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# 3. Remove Duplicates
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# 4. Separate Features and Target
X = df.drop("Target_Conversion", axis=1)
y = df["Target_Conversion"]

# Ensure features are numeric
X = X.select_dtypes(include=[np.number])

# Handle missing and infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# 5. Train-Test Split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 6. Define Extra Trees Classifier
et = ExtraTreesClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# 7. Hyperparameter Tuning
param_grid = {
    "n_estimators": [5, 6, 7, 10],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
    "criterion": ["gini", "entropy"]
}

random_search = RandomizedSearchCV(
    estimator=et,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=2
)

print("\nExtra Trees Hyperparameter Tuning Started...")

# Fit using training data only
random_search.fit(X_train, y_train)

# 8. Best Model
best_model = random_search.best_estimator_

print("\nBest Parameters:")
print(random_search.best_params_)

# 9. Predictions on Testing Data
y_pred = best_model.predict(X_test)

# Probability predictions for ROC-AUC
y_prob = best_model.predict_proba(X_test)[:, 1]

# 10. Testing Data Evaluation Metrics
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

# 11. Display Results
print("\n========== EXTRA TREES TESTING RESULTS ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print('----------------------------------------------------------------')

#increse matrxes

import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "feature_engineered_data.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "extra_trees_dataset.csv"
)

METRICS_FILE = (
    BASE_DIR / "data" / "processed" /
    "extra_trees_metrics.csv"
)

# 2. Load Dataset
df = pd.read_csv(INPUT_FILE)

print("Original Dataset Shape:", df.shape)

# 3. Remove Duplicates
df = df.drop_duplicates().copy()

print("Dataset Shape After Removing Duplicates:", df.shape)

# 4. Separate Features and Target
X = df.drop("Target_Conversion", axis=1)
y = df["Target_Conversion"]

# Keep numeric features
X = X.select_dtypes(include=[np.number])

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# 5. Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 6. Split Training Data into Fit and Validation
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("Model Training Data:", X_fit.shape)
print("Validation Data:", X_val.shape)

# 7. Create Extra Trees Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", ExtraTreesClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

# 8. Hyperparameter Search
param_grid = {
    "classifier__n_estimators": [
         5, 6, 7, 10
    ],

    "classifier__max_depth": [
        None, 10, 20, 30, 40
    ],

    "classifier__min_samples_split": [
        2, 3, 5, 8, 10
    ],

    "classifier__min_samples_leaf": [
        1, 2, 3, 4
    ],

    "classifier__max_features": [
        "sqrt", "log2", 0.7, 0.9
    ],

    "classifier__criterion": [
        "gini", "entropy"
    ],

    "classifier__class_weight": [
        None, "balanced", "balanced_subsample"
    ],

    "classifier__bootstrap": [
        True, False
    ]
}

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    scoring="roc_auc",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    refit=True
)

# 9. Train Model
print("\nExtra Trees Hyperparameter Tuning Started...")

random_search.fit(X_fit, y_fit)

best_model = random_search.best_estimator_

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross Validation ROC-AUC:",
      random_search.best_score_)

# 10. Optimize Classification Threshold
val_prob = best_model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.01)

best_threshold = 0.50
best_f1 = -1

for threshold in thresholds:

    val_pred = (val_prob >= threshold).astype(int)

    score = f1_score(
        y_val,
        val_pred,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nBest Classification Threshold:", best_threshold)
print("Validation F1-Score:", best_f1)

# 11. Predict Testing Data
test_prob = best_model.predict_proba(X_test)[:, 1]

y_pred = (
    test_prob >= best_threshold
).astype(int)

# 12. Calculate Testing Metrics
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
    y_test, test_prob
)

# 13. Display Results
print(" EXTRA TREES TESTING RESULTS")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))


# 14. Save Testing Dataset and Evaluation Results

test_results = X_test.copy()

test_results["Actual_Target"] = y_test.values
test_results["Predicted_Target"] = y_pred
test_results["Prediction_Probability"] = test_prob

# Add evaluation metrics to every testing record
test_results["Accuracy"] = accuracy
test_results["Precision"] = precision
test_results["Recall"] = recall
test_results["F1_Score"] = f1
test_results["ROC_AUC"] = roc_auc

test_results["Best_Threshold"] = best_threshold

# Save everything into ONE CSV file
test_results.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nCSV FILE SAVED SUCCESSFULLY!")

print("Result File:", OUTPUT_FILE)

print("\nExtra Trees Model Completed Successfully!")

print("----------------------------------------------------------------------------------------------")

