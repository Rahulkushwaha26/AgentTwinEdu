
import argparse
import re
import joblib
import shap
import lime.lime_tabular
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "placement_pipeline.joblib"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"

OUTPUT_DIR = BASE_DIR / "explainability" / "outputs"

ID_COLUMN = "Student_ID"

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
# LOAD RESOURCES
# ==========================================

def load_resources():

    for path in [MODEL_PATH, TRAIN_PATH, TEST_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    model = joblib.load(MODEL_PATH)
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("Placement model loaded.")
    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    return model, train_df, test_df


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_features(model, train_df, test_df):

    preprocessor = model.named_steps["preprocessor"]

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "Trained preprocessor does not contain feature_names_in_."
        )

    feature_names = list(preprocessor.feature_names_in_)

    missing_train = [
        col for col in feature_names if col not in train_df.columns
    ]

    missing_test = [
        col for col in feature_names if col not in test_df.columns
    ]

    if missing_train or missing_test:
        raise ValueError(
            f"Missing training features: {missing_train}; "
            f"missing testing features: {missing_test}"
        )

    return (
        train_df.reindex(columns=feature_names),
        test_df.reindex(columns=feature_names)
    )


# ==========================================
# FIND SELECTED STUDENT
# ==========================================

def get_student(test_df, student_id):

    if ID_COLUMN not in test_df.columns:
        raise ValueError(f"{ID_COLUMN} column missing from test dataset.")

    matching = test_df[
        test_df[ID_COLUMN].astype(str) == str(student_id)
    ]

    if matching.empty:
        raise ValueError(
            f"Student ID {student_id} not found in test.csv"
        )

    return matching.iloc[[0]].copy()


# ==========================================
# TRANSFORM FEATURES
# ==========================================

def transform_data(model, X_train, X_student):

    preprocessor = model.named_steps["preprocessor"]

    train_transformed = preprocessor.transform(X_train)
    student_transformed = preprocessor.transform(X_student)

    if hasattr(train_transformed, "toarray"):
        train_transformed = train_transformed.toarray()

    if hasattr(student_transformed, "toarray"):
        student_transformed = student_transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()

    X_train_transformed = pd.DataFrame(
        train_transformed,
        columns=feature_names
    )

    X_student_transformed = pd.DataFrame(
        student_transformed,
        columns=feature_names
    )

    return X_train_transformed, X_student_transformed


# ==========================================
# SHAP INDIVIDUAL EXPLANATION
# ==========================================

def run_shap(model, X_student, student_output_dir):

    print("\nGenerating individual SHAP explanations...")

    ensemble = model.named_steps["regressor"]

    estimator_names = ["random_forest", "xgboost"]

    for name, estimator in zip(
        estimator_names,
        ensemble.estimators_
    ):

        print("Explaining:", name)

        explainer = shap.TreeExplainer(estimator)

        shap_values = explainer.shap_values(X_student)

        values = np.asarray(shap_values)

        # Regression output should have one SHAP value per feature.
        if values.ndim == 3:
            values = values[0]

        values = values.reshape(-1)

        base_value = np.asarray(explainer.expected_value).reshape(-1)[0]

        feature_values = X_student.iloc[0].values

        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=feature_values,
            feature_names=X_student.columns.tolist()
        )

        # Individual waterfall plot
        plt.figure(figsize=(12, 8))

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        plot_path = (
            student_output_dir / f"shap_{name}_student.png"
        )

        plt.savefig(
            plot_path,
            bbox_inches="tight",
            dpi=250
        )

        plt.close()

        # Individual contribution CSV
        importance_df = pd.DataFrame({
            "Feature": X_student.columns,
            "Feature_Value": feature_values,
            "SHAP_Contribution": values,
            "Absolute_Contribution": np.abs(values)
        }).sort_values(
            "Absolute_Contribution",
            ascending=False
        )

        csv_path = (
            student_output_dir / f"shap_{name}_student.csv"
        )

        importance_df.to_csv(csv_path, index=False)

        print("SHAP plot saved:", plot_path)
        print("SHAP values saved:", csv_path)


# ==========================================
# LIME INDIVIDUAL EXPLANATION
# ==========================================

def run_lime(
    model,
    X_train_transformed,
    X_student_transformed,
    student_output_dir
):

    print("\nGenerating individual LIME explanation...")

    ensemble = model.named_steps["regressor"]

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_transformed.values,
        feature_names=X_train_transformed.columns.tolist(),
        mode="regression",
        discretize_continuous=True,
        random_state=42
    )

    student_data = X_student_transformed.iloc[0].values

    explanation = explainer.explain_instance(
        data_row=student_data,
        predict_fn=ensemble.predict,
        num_features=15,
        num_samples=3000
    )

    html_path = (
        student_output_dir / "placement_lime_explanation.html"
    )

    explanation.save_to_file(str(html_path))

    lime_df = pd.DataFrame(
        explanation.as_list(),
        columns=["Feature", "LIME_Contribution"]
    )

    csv_path = (
        student_output_dir / "placement_lime_explanation.csv"
    )

    lime_df.to_csv(csv_path, index=False)

    print("LIME HTML saved:", html_path)
    print("LIME CSV saved:", csv_path)


# ==========================================
# GENERATE STUDENT EXPLANATION
# ==========================================

def explain_student(student_id):

    print("\n====================================")
    print("AgentTwinEdu Individual Explainability")
    print("Student ID:", student_id)
    print("====================================")

    model, train_df, test_df = load_resources()

    X_train, X_test = prepare_features(
        model,
        train_df,
        test_df
    )

    student = get_student(test_df, student_id)

    X_student = student.reindex(columns=X_train.columns)

    X_train_transformed, X_student_transformed = transform_data(
        model,
        X_train,
        X_student
    )

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(student_id)
    )

    student_output_dir = OUTPUT_DIR / f"student_{safe_id}"
    student_output_dir.mkdir(parents=True, exist_ok=True)

    ensemble = model.named_steps["regressor"]

    prediction = float(ensemble.predict(
        X_student_transformed
    )[0])

    run_shap(
        model,
        X_student_transformed,
        student_output_dir
    )

    run_lime(
        model,
        X_train_transformed,
        X_student_transformed,
        student_output_dir
    )

    print("\n====================================")
    print("INDIVIDUAL EXPLANATION COMPLETED")
    print("====================================")
    print("Student ID:", student_id)
    print("Placement raw prediction:", prediction)
    print("Output directory:", student_output_dir)

    return {
        "student_id": str(student_id),
        "placement_prediction_raw": prediction,
        "output_directory": str(student_output_dir)
    }


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate individual SHAP and LIME explanations"
    )

    parser.add_argument(
        "--student-id",
        required=True,
        help="Student ID available in processed test.csv"
    )

    args = parser.parse_args()

    explain_student(args.student_id)
