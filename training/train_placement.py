
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBRegressor


# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

MODEL_DIR = "models"
EVALUATION_DIR = "evaluation"

TARGET = "Placement_Probability"

RANDOM_STATE = 42

# Columns that must not be used as prediction inputs
LEAKAGE_COLUMNS = [
    "Placement_Status",
    "Placement_Readiness",
    "Package",
    "Package_Range",
    "Placed",
    "Placement_Result",
    "Company_Name",
    "Offer_Status",
    "Placement_Probability"
]

ID_COLUMNS = [
    "Student_ID",
    "Student ID",
    "student_id",
    "ID"
]


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    return train_df, test_df


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_data(train_df, test_df):

    if TARGET not in train_df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found in training data. "
            f"Available columns: {train_df.columns.tolist()}"
        )

    if TARGET not in test_df.columns:
        raise ValueError(
            f"Target column '{TARGET}' not found in testing data."
        )

    # Target must be numeric for regression
    y_train = pd.to_numeric(train_df[TARGET], errors="coerce")
    y_test = pd.to_numeric(test_df[TARGET], errors="coerce")

    train_valid = y_train.notna()
    test_valid = y_test.notna()

    train_df = train_df.loc[train_valid].copy()
    test_df = test_df.loc[test_valid].copy()

    y_train = y_train.loc[train_valid]
    y_test = y_test.loc[test_valid]

    # Exclude target, outcome and identifier columns
    columns_to_remove = set(LEAKAGE_COLUMNS + ID_COLUMNS)

    X_train = train_df.drop(
        columns=[c for c in columns_to_remove if c in train_df.columns],
        errors="ignore"
    )

    X_test = test_df.drop(
        columns=[c for c in columns_to_remove if c in test_df.columns],
        errors="ignore"
    )

    # Keep only common feature columns
    common_columns = [
        col for col in X_train.columns
        if col in X_test.columns
    ]

    X_train = X_train[common_columns]
    X_test = X_test[common_columns]

    if X_train.empty:
        raise ValueError("No usable features found for placement prediction.")

    return X_train, X_test, y_train, y_test


# ==========================================
# BUILD PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor(X_train):

    numerical_columns = X_train.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numerical_columns:
        transformers.append(
            ("num", numerical_pipeline, numerical_columns)
        )

    if categorical_columns:
        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    return preprocessor


# ==========================================
# BUILD PLACEMENT MODEL
# ==========================================

def build_model(X_train):

    preprocessor = build_preprocessor(X_train)

    random_forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    xgboost = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    ensemble = VotingRegressor([
        ("random_forest", random_forest),
        ("xgboost", xgboost)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", ensemble)
    ])

    return model


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions) if len(y_test) > 1 else np.nan

    results = {
        "Model": "Placement Ensemble",
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

    print("\nPLACEMENT MODEL RESULTS")
    print("-----------------------")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    return results, predictions


# ==========================================
# SAVE MODEL AND RESULTS
# ==========================================

def save_outputs(model, results, predictions, y_test):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVALUATION_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        "placement_pipeline.joblib"
    )

    joblib.dump(model, model_path)

    results_path = os.path.join(
        EVALUATION_DIR,
        "placement_results.csv"
    )

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    predictions_df = pd.DataFrame({
        "Actual Placement Probability": y_test.values,
        "Predicted Placement Probability": predictions
    })

    predictions_path = os.path.join(
        EVALUATION_DIR,
        "placement_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nModel saved:", model_path)
    print("Results saved:", results_path)
    print("Predictions saved:", predictions_path)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Starting Placement Agent Training...")

    train_df, test_df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(
        train_df,
        test_df
    )

    print("\nTraining features:", X_train.shape)
    print("Testing features:", X_test.shape)

    model = build_model(X_train)

    print("\nTraining Placement Ensemble Model...")

    model.fit(X_train, y_train)

    print("Training completed!")

    results, predictions = evaluate_model(
        model,
        X_test,
        y_test
    )

    save_outputs(
        model,
        results,
        predictions,
        y_test
    )

    print("\nPlacement Agent completed successfully!")


if __name__ == "__main__":
    main()
