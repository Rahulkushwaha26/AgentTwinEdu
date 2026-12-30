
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
    classification_report,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)
from xgboost import XGBClassifier


# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

MODEL_DIR = "models"
EVALUATION_DIR = "evaluation"

TARGET = "Engagement_Level"

RANDOM_STATE = 42


# Columns excluded to prevent target leakage
EXCLUDED_COLUMNS = [
    "Engagement_Level",
    "Engagement_Score",
    "Learning_Activity",
    "Future_SGPA",
    "Backlog_Risk",
    "High_Risk_Flag",
    "Placement_Probability",
    "Placement_Readiness",
    "Placement_Status",
    "Student_ID"
]


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"Training file missing: {TRAIN_PATH}")

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Testing file missing: {TEST_PATH}")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    return train_df, test_df


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data(train_df, test_df):

    if TARGET not in train_df.columns:
        raise ValueError(f"Target column not found: {TARGET}")

    if TARGET not in test_df.columns:
        raise ValueError(f"Target column not found in test data: {TARGET}")

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    train_valid = y_train.notna()
    test_valid = y_test.notna()

    train_df = train_df.loc[train_valid].copy()
    test_df = test_df.loc[test_valid].copy()

    y_train = y_train.loc[train_valid].astype(str)
    y_test = y_test.loc[test_valid].astype(str)

    excluded = [
        col for col in EXCLUDED_COLUMNS
        if col in train_df.columns
    ]

    X_train = train_df.drop(columns=excluded)

    X_test = test_df.drop(
        columns=[
            col for col in EXCLUDED_COLUMNS
            if col in test_df.columns
        ]
    )

    common_columns = [
        col for col in X_train.columns
        if col in X_test.columns
    ]

    X_train = X_train[common_columns]
    X_test = X_test[common_columns]

    if X_train.empty:
        raise ValueError("No usable behaviour features found.")

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(y_train)

    unknown_labels = set(y_test) - set(encoder.classes_)

    if unknown_labels:
        raise ValueError(
            f"Unknown test labels: {unknown_labels}"
        )

    y_test = encoder.transform(y_test)

    print("\nEngagement Classes:", encoder.classes_)
    print("Training class distribution:")
    print(pd.Series(encoder.inverse_transform(y_train)).value_counts())

    return X_train, X_test, y_train, y_test, encoder


# ==========================================
# PREPROCESSING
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
# BUILD BEHAVIOUR MODEL
# ==========================================

def build_model(X_train, y_train):

    number_of_classes = len(np.unique(y_train))

    if number_of_classes < 2:
        raise ValueError("At least two engagement classes are required.")

    preprocessor = build_preprocessor(X_train)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    xgb_params = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "eval_metric": "logloss"
    }

    if number_of_classes == 2:
        xgb_params["objective"] = "binary:logistic"
    else:
        xgb_params["objective"] = "multi:softprob"
        xgb_params["num_class"] = number_of_classes
        xgb_params["eval_metric"] = "mlogloss"

    xgb = XGBClassifier(**xgb_params)

    ensemble = VotingClassifier(
        estimators=[
            ("random_forest", rf),
            ("xgboost", xgb)
        ],
        voting="soft"
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", ensemble)
    ])

    return model


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test, encoder):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),
        "F1_Score": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )
    }

    try:
        if len(encoder.classes_) == 2:
            results["ROC_AUC"] = roc_auc_score(
                y_test,
                probabilities[:, 1]
            )
        else:
            results["ROC_AUC"] = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="weighted"
            )
    except ValueError:
        results["ROC_AUC"] = np.nan

    print("\nBEHAVIOUR AGENT RESULTS")
    print("-" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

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
# SAVE MODEL AND RESULTS
# ==========================================

def save_outputs(model, results, predictions, y_test, encoder):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(EVALUATION_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        "behaviour_pipeline.joblib"
    )

    joblib.dump({
        "model": model,
        "label_encoder": encoder,
        "target": TARGET
    }, model_path)

    results_path = os.path.join(
        EVALUATION_DIR,
        "behaviour_results.csv"
    )

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    predictions_path = os.path.join(
        EVALUATION_DIR,
        "behaviour_predictions.csv"
    )

    predictions_df = pd.DataFrame({
        "Actual": encoder.inverse_transform(y_test),
        "Predicted": encoder.inverse_transform(predictions)
    })

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print("\nSaved model:", model_path)
    print("Saved metrics:", results_path)
    print("Saved predictions:", predictions_path)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("Starting Behaviour Agent Training...")

    train_df, test_df = load_data()

    X_train, X_test, y_train, y_test, encoder = prepare_data(
        train_df,
        test_df
    )

    print("\nTraining features:", X_train.shape)
    print("Testing features:", X_test.shape)

    model = build_model(X_train, y_train)

    print("\nTraining Behaviour Ensemble Model...")

    model.fit(X_train, y_train)

    print("Training completed!")

    results, predictions = evaluate_model(
        model,
        X_test,
        y_test,
        encoder
    )

    save_outputs(
        model,
        results,
        predictions,
        y_test,
        encoder
    )

    print("\nBehaviour Agent completed successfully!")


if __name__ == "__main__":
    main()
    