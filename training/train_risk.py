
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from xgboost import XGBClassifier


# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

MODEL_DIR = "models"
EVALUATION_DIR = "evaluation"

TARGETS = [
    "Backlog_Risk",
    "High_Risk_Flag"
]

ID_COLUMNS = [
    "Student_ID",
    "Student ID",
    "student_id",
    "ID"
]

LEAKAGE_COLUMNS = [
    "Future_SGPA",
    "Placement_Probability",
    "Placement_Status",
    "Placement_Readiness",
    "High_Risk_Flag",
    "Backlog_Risk"
]

RANDOM_STATE = 42


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    return train_df, test_df


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data(train_df, test_df, target):

    if target not in train_df.columns:
        raise ValueError(f"Target not found: {target}")

    if target not in test_df.columns:
        raise ValueError(f"Target not found in test data: {target}")

    y_train = train_df[target]
    y_test = test_df[target]

    train_valid = y_train.notna()
    test_valid = y_test.notna()

    train_df = train_df.loc[train_valid].copy()
    test_df = test_df.loc[test_valid].copy()

    y_train = y_train.loc[train_valid]
    y_test = y_test.loc[test_valid]

    excluded_columns = set(
        ID_COLUMNS + LEAKAGE_COLUMNS
    )

    X_train = train_df.drop(
        columns=[
            col for col in excluded_columns
            if col in train_df.columns
        ],
        errors="ignore"
    )

    X_test = test_df.drop(
        columns=[
            col for col in excluded_columns
            if col in test_df.columns
        ],
        errors="ignore"
    )

    common_columns = [
        col for col in X_train.columns
        if col in X_test.columns
    ]

    X_train = X_train[common_columns]
    X_test = X_test[common_columns]

    if X_train.empty:
        raise ValueError("No usable features available.")

    # Encode target labels consistently
    encoder = LabelEncoder()

    y_train = encoder.fit_transform(y_train.astype(str))

    unknown_labels = set(y_test.astype(str)) - set(encoder.classes_)

    if unknown_labels:
        raise ValueError(
            f"Test data contains unseen target labels: {unknown_labels}"
        )

    y_test = encoder.transform(y_test.astype(str))

    return X_train, X_test, y_train, y_test, encoder


# ==========================================
# PREPROCESSOR
# ==========================================

def build_preprocessor(X_train):

    numeric_columns = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_columns:
        transformers.append(
            ("num", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(transformers=transformers)


# ==========================================
# BUILD RISK MODEL
# ==========================================

def build_model(X_train):

    preprocessor = build_preprocessor(X_train)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[
            ("random_forest", rf),
            ("xgboost", xgb)
        ],
        voting="soft"
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", ensemble)
    ])


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test, encoder):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        )
    }

    try:
        if len(encoder.classes_) == 2:
            results["ROC AUC"] = roc_auc_score(
                y_test, probabilities[:, 1]
            )
        else:
            results["ROC AUC"] = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="weighted"
            )
    except ValueError:
        results["ROC AUC"] = np.nan

    print("\nRISK MODEL RESULTS")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(len(encoder.classes_)),
            target_names=[str(c) for c in encoder.classes_],
            zero_division=0
        )
    )

    return results, predictions


# ==========================================
# SAVE OUTPUTS
# ==========================================

def save_outputs(model, results, predictions, y_test, target, encoder):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVALUATION_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        f"{target.lower()}_pipeline.joblib"
    )

    joblib.dump({
        "model": model,
        "label_encoder": encoder,
        "target": target
    }, model_path)

    results_path = os.path.join(
        EVALUATION_DIR,
        f"{target.lower()}_results.csv"
    )

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    predictions_path = os.path.join(
        EVALUATION_DIR,
        f"{target.lower()}_predictions.csv"
    )

    pd.DataFrame({
        "Actual": encoder.inverse_transform(y_test),
        "Predicted": encoder.inverse_transform(predictions)
    }).to_csv(predictions_path, index=False)

    print("\nModel saved:", model_path)
    print("Results saved:", results_path)
    print("Predictions saved:", predictions_path)


# ==========================================
# TRAIN ONE RISK MODEL
# ==========================================

def train_target(train_df, test_df, target):

    print("\n" + "=" * 50)
    print("Training Risk Target:", target)
    print("=" * 50)

    X_train, X_test, y_train, y_test, encoder = prepare_data(
        train_df, test_df, target
    )

    print("Training features:", X_train.shape)

    if len(np.unique(y_train)) < 2:
        raise ValueError(f"{target} has fewer than two training classes.")

    model = build_model(X_train)

    model.fit(X_train, y_train)

    results, predictions = evaluate_model(
        model, X_test, y_test, encoder
    )

    save_outputs(
        model,
        results,
        predictions,
        y_test,
        target,
        encoder
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("Starting Academic Risk Agent...")

    train_df, test_df = load_data()

    for target in TARGETS:
        train_target(train_df, test_df, target)

    print("\nAcademic Risk Agent completed successfully!")


if __name__ == "__main__":
    main()
