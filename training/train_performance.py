import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor


# PATHS

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

MODEL_DIR = "models"
EVALUATION_DIR = "evaluation"


# TARGET

TARGET = "Future_SGPA"


# FEATURES FOR ACADEMIC PERFORMANCE

FEATURES = [
    "Semester",
    "Age",
    "Gender",
    "Program",
    "Income_Level",
    "Admission_Score",

    "Attendance_Pct",
    "LMS_Logins",
    "Avg_Session_Min",
    "Resource_Views",
    "Video_Watch_Pct",
    "Quiz_Attempts",
    "Assignment_Submission_Pct",
    "Forum_Posts",

    "Internal_Marks",
    "Lab_Marks",
    "Assessment_Score",
    "Assignment_Score",
    "Weekly_Study_Hours",

    "SGPA",
    "CGPA",
    "Credits",
    "Previous_Backlogs",
    "Current_Backlogs",
    "Failed_Subjects",

    "Engagement_Score",
    "Engagement_Level",

    "Academic_Average",
    "Learning_Activity",
    "Total_Backlog_Burden"
]


# LOAD DATA

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)


# CHECK REQUIRED COLUMNS

required_columns = FEATURES + [TARGET]

missing_train = [
    col for col in required_columns
    if col not in train_df.columns
]

missing_test = [
    col for col in required_columns
    if col not in test_df.columns
]

if missing_train:
    raise ValueError(
        f"Missing columns in train dataset: {missing_train}"
    )

if missing_test:
    raise ValueError(
        f"Missing columns in test dataset: {missing_test}"
    )


# X AND Y

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]


# NUMERICAL AND CATEGORICAL FEATURES

categorical_features = [
    "Gender",
    "Program",
    "Income_Level",
    "Engagement_Level"
]

numeric_features = [
    col
    for col in FEATURES
    if col not in categorical_features
]


# PREPROCESSING

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# RANDOM FOREST
rf_model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", rf_model)
    ]
)


print("\nTraining Random Forest...")

rf_pipeline.fit(
    X_train,
    y_train
)

rf_predictions = rf_pipeline.predict(X_test)


# XGBOOST

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)


xgb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", xgb_model)
    ]
)


print("\nTraining XGBoost...")

xgb_pipeline.fit(
    X_train,
    y_train
)

xgb_predictions = xgb_pipeline.predict(X_test)


# ENSEMBLE: RANDOM FOREST + XGBOOST

ensemble_model = VotingRegressor(
    estimators=[
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1
            )
        ),
        (
            "xgboost",
            XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


ensemble_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", ensemble_model)
    ]
)


print("\nTraining RF + XGBoost Ensemble...")

ensemble_pipeline.fit(
    X_train,
    y_train
)

ensemble_predictions = ensemble_pipeline.predict(X_test)


# EVALUATION FUNCTION

def evaluate_model(name, y_true, predictions):

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = mean_squared_error(
        y_true,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_true,
        predictions
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# EVALUATE ALL MODELS

results = []

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)

results.append(
    evaluate_model(
        "XGBoost",
        y_test,
        xgb_predictions
    )
)

results.append(
    evaluate_model(
        "RF + XGBoost Ensemble",
        y_test,
        ensemble_predictions
    )
)


# SAVE RESULTS

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    EVALUATION_DIR,
    exist_ok=True
)


results_df = pd.DataFrame(results)

results_path = os.path.join(
    EVALUATION_DIR,
    "performance_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

# SAVE MODELS

joblib.dump(
    rf_pipeline,
    os.path.join(
        MODEL_DIR,
        "performance_rf.pkl"
    )
)

joblib.dump(
    xgb_pipeline,
    os.path.join(
        MODEL_DIR,
        "performance_xgb.pkl"
    )
)

joblib.dump(
    ensemble_pipeline,
    os.path.join(
        MODEL_DIR,
        "performance_ensemble.pkl"
    )
)


# SAVE TEST PREDICTIONS

prediction_df = test_df[
    ["Student_ID", "Semester", TARGET]
].copy()

prediction_df["RF_Predicted_SGPA"] = rf_predictions
prediction_df["XGB_Predicted_SGPA"] = xgb_predictions
prediction_df["Ensemble_Predicted_SGPA"] = ensemble_predictions

prediction_path = os.path.join(
    EVALUATION_DIR,
    "performance_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)


# DISPLAY RESULTS

print("ACADEMIC PERFORMANCE TRAINING COMPLETE")

print("\nModel Comparison:")
print(results_df)

print("\nSaved models:")
print("models/performance_rf.pkl")
print("models/performance_xgb.pkl")
print("models/performance_ensemble.pkl")

print("\nSaved evaluation files:")
print("evaluation/performance_results.csv")
print("evaluation/performance_predictions.csv")