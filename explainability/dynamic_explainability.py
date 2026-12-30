
import json
import hashlib
import warnings
from pathlib import Path

import joblib
import shap
import lime.lime_tabular
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data/processed/train.csv"
TEST_PATH = BASE_DIR / "data/processed/test.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "explainability" / "outputs" / "dynamic"

BACKGROUND_SIZE = 100
LIME_SAMPLES = 2000
TOP_FEATURES = 10

AGENT_CONFIG = {
    "academic": {
        "model": "performance_ensemble.pkl",
        "target": "Future_SGPA",
        "task": "regression"
    },
    "placement": {
        "model": "placement_pipeline.joblib",
        "target": "Placement_Probability",
        "task": "regression"
    },
    "backlog_risk": {
        "model": "backlog_risk_pipeline.joblib",
        "target": "Backlog_Risk",
        "task": "classification"
    },
    "high_risk": {
        "model": "high_risk_flag_pipeline.joblib",
        "target": "High_Risk_Flag",
        "task": "classification"
    },
    "behaviour": {
        "model": "behaviour_pipeline.joblib",
        "target": "Engagement_Level",
        "task": "classification"
    }
}


# ==========================================
# LOAD DATA
# ==========================================

def load_datasets():

    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("Train or test dataset not found.")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    return train, test


# ==========================================
# FIND STUDENT
# ==========================================

def get_student(student_id, semester=None):

    train, test = load_datasets()

    for split, dataframe in [
        ("train", train),
        ("test", test)
    ]:

        matching = dataframe[
            dataframe["Student_ID"].astype(str)
            == str(student_id)
        ]

        if semester is not None:
            matching = matching[
                pd.to_numeric(
                    matching["Semester"], errors="coerce"
                ) == int(semester)
            ]

        if not matching.empty:

            matching = matching.sort_values("Semester")

            return matching.iloc[[0]].copy(), split

    raise ValueError(
        f"Student {student_id}, semester {semester} not found."
    )


# ==========================================
# LOAD MODEL
# ==========================================

def load_agent_model(agent):

    config = AGENT_CONFIG[agent]

    model_path = MODEL_DIR / config["model"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    saved = joblib.load(model_path)

    encoder = None

    if isinstance(saved, dict):

        model = saved["model"]
        encoder = saved.get("label_encoder")

    else:
        model = saved

    return model, encoder, config


# ==========================================
# GET PIPELINE COMPONENTS
# ==========================================

def get_components(model):

    if not hasattr(model, "named_steps"):
        raise ValueError("Expected a sklearn Pipeline.")

    preprocessor = model.named_steps.get("preprocessor")

    if preprocessor is None:
        raise ValueError("Model preprocessor not found.")

    estimator = None

    for step_name in ["regressor", "classifier", "model"]:

        if step_name in model.named_steps:
            estimator = model.named_steps[step_name]
            break

    if estimator is None:
        raise ValueError("Final model estimator not found.")

    return preprocessor, estimator


# ==========================================
# PREPARE FEATURES
# ==========================================

def prepare_features(model, student, train_df):

    preprocessor, estimator = get_components(model)

    if not hasattr(preprocessor, "feature_names_in_"):
        raise ValueError(
            "Preprocessor feature names are unavailable."
        )

    feature_names = list(preprocessor.feature_names_in_)

    missing = [
        feature for feature in feature_names
        if feature not in student.columns
    ]

    if missing:
        raise ValueError(
            f"Student data is missing model features: {missing}"
        )

    X_student = student.reindex(columns=feature_names)
    X_train = train_df.reindex(columns=feature_names)

    X_train = X_train.sample(
        min(BACKGROUND_SIZE, len(X_train)),
        random_state=42
    )

    transformed_train = preprocessor.transform(X_train)
    transformed_student = preprocessor.transform(X_student)

    if hasattr(transformed_train, "toarray"):
        transformed_train = transformed_train.toarray()

    if hasattr(transformed_student, "toarray"):
        transformed_student = transformed_student.toarray()

    names = preprocessor.get_feature_names_out()

    X_train_transformed = pd.DataFrame(
        transformed_train,
        columns=names
    )

    X_student_transformed = pd.DataFrame(
        transformed_student,
        columns=names
    )

    return (
        X_train,
        X_student,
        X_train_transformed,
        X_student_transformed,
        estimator
    )


# ==========================================
# GET ENSEMBLE ESTIMATORS
# ==========================================

def get_base_estimators(estimator):

    if hasattr(estimator, "estimators_"):

        fitted = estimator.estimators_

        if isinstance(fitted, list):
            names = [
                name for name, _ in estimator.estimators
            ]

            return list(zip(names, fitted))

    return [("model", estimator)]


# ==========================================
# NORMALIZE SHAP VALUES
# ==========================================

def normalize_shap_values(values, class_index=0):

    if isinstance(values, list):
        values = values[class_index]

    values = np.asarray(values)

    if values.ndim == 3:
        values = values[0, :, class_index]

    elif values.ndim == 2:
        values = values[0]

    return values.reshape(-1)


# ==========================================
# SHAP EXPLANATION
# ==========================================

def generate_shap(
    estimator,
    X_background,
    X_student,
    output_dir,
    task,
    predicted_class=0
):

    results = []

    for name, base_model in get_base_estimators(estimator):

        explainer = shap.TreeExplainer(base_model)

        shap_values = explainer.shap_values(X_student)

        values = normalize_shap_values(
            shap_values,
            predicted_class
        )

        base_values = np.asarray(
            explainer.expected_value
        ).reshape(-1)

        if task == "classification" and len(base_values) > 1:
            base_value = float(base_values[predicted_class])
        else:
            base_value = float(base_values[0])

        explanation = shap.Explanation(
            values=values,
            base_values=base_value,
            data=X_student.iloc[0].values,
            feature_names=X_student.columns.tolist()
        )

        plt.figure(figsize=(11, 7))

        shap.plots.waterfall(
            explanation,
            max_display=TOP_FEATURES,
            show=False
        )

        plt.tight_layout()

        plot_path = output_dir / f"shap_{name}.png"

        plt.savefig(
            plot_path,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close()

        feature_df = pd.DataFrame({
            "Feature": X_student.columns,
            "Feature_Value": X_student.iloc[0].values,
            "SHAP_Contribution": values,
            "Absolute_Contribution": np.abs(values)
        }).sort_values(
            "Absolute_Contribution",
            ascending=False
        )

        csv_path = output_dir / f"shap_{name}.csv"

        feature_df.to_csv(csv_path, index=False)

        results.append({
            "model": name,
            "plot": str(plot_path),
            "csv": str(csv_path),
            "top_features": feature_df.head(TOP_FEATURES).to_dict(
                orient="records"
            )
        })

    return results



# ==========================================
# LIME EXPLANATION
# ==========================================

def generate_lime(
    estimator,
    X_background,
    X_student,
    output_dir,
    task,
    predicted_class=0,
    encoder=None
):

    feature_names = X_student.columns.tolist()

    if task == "regression":

        predict_function = estimator.predict
        mode = "regression"
        class_names = None

    else:

        predict_function = estimator.predict_proba
        mode = "classification"

        if encoder is not None and hasattr(estimator, "classes_"):

            class_names = [
                str(
                    encoder.inverse_transform([int(value)])[0]
                )
                for value in estimator.classes_
            ]

        elif hasattr(estimator, "classes_"):

            class_names = [
                str(value)
                for value in estimator.classes_
            ]

        else:

            class_names = None

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_background.values,
        feature_names=feature_names,
        mode=mode,
        class_names=class_names,
        discretize_continuous=True,
        random_state=42
    )

    if task == "classification":

        explanation = explainer.explain_instance(
            data_row=X_student.iloc[0].values,
            predict_fn=predict_function,
            labels=(predicted_class,),
            num_features=TOP_FEATURES,
            num_samples=LIME_SAMPLES
        )

        lime_features = explanation.as_list(
            label=predicted_class
        )

    else:

        explanation = explainer.explain_instance(
            data_row=X_student.iloc[0].values,
            predict_fn=predict_function,
            num_features=TOP_FEATURES,
            num_samples=LIME_SAMPLES
        )

        lime_features = explanation.as_list()

    html_path = output_dir / "lime_explanation.html"

    explanation.save_to_file(str(html_path))

    lime_df = pd.DataFrame(
        lime_features,
        columns=["Feature", "LIME_Contribution"]
    )

    csv_path = output_dir / "lime_explanation.csv"

    lime_df.to_csv(csv_path, index=False)

    return {
        "html": str(html_path),
        "csv": str(csv_path),
        "features": lime_df.to_dict(orient="records")
    }

# ==========================================
# MAIN DYNAMIC ENGINE
# ==========================================

def explain_student(student_id, semester=None):

    student, split = get_student(
        student_id,
        semester
    )

    train_df, test_df = load_datasets()

    results = {
        "student_id": str(student_id),
        "semester": int(student.iloc[0]["Semester"]),
        "dataset_split": split,
        "agents": {}
    }

    for agent, config in AGENT_CONFIG.items():

        print(f"\nGenerating explanation: {agent}")

        try:

            model, encoder, config = load_agent_model(agent)

            (
                X_train,
                X_student,
                X_train_transformed,
                X_student_transformed,
                estimator
            ) = prepare_features(
                model,
                student,
                train_df
            )

            prediction = model.predict(X_student)[0]

            predicted_class = 0

            if config["task"] == "classification":

                if hasattr(estimator, "classes_"):
                    predicted_class = int(
                        np.where(
                            estimator.classes_ == prediction
                        )[0][0]
                    )

                if encoder is not None:
                    prediction_label = str(
                        encoder.inverse_transform(
                            [int(prediction)]
                        )[0]
                    )
                else:
                    prediction_label = str(prediction)

                prediction_output = prediction_label

            else:
                prediction_output = float(prediction)

            safe_id = str(student_id).replace("/", "_")

            output_dir = (
                OUTPUT_DIR
                / f"student_{safe_id}"
                / f"semester_{results['semester']}"
                / agent
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            shap_results = generate_shap(
                estimator,
                X_train_transformed,
                X_student_transformed,
                output_dir,
                config["task"],
                predicted_class
            )

            lime_results = generate_lime(
                estimator,
                X_train_transformed,
                X_student_transformed,
                output_dir,
                config["task"],
                predicted_class=predicted_class,
                encoder=encoder
            )

            results["agents"][agent] = {
                "status": "success",
                "prediction": prediction_output,
                "shap": shap_results,
                "lime": lime_results
            }

        except Exception as error:

            results["agents"][agent] = {
                "status": "error",
                "message": str(error)
            }

            print(f"Error in {agent}: {error}")

    report_dir = (
        OUTPUT_DIR
        / f"student_{student_id}"
        / f"semester_{results['semester']}"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = report_dir / "explainability_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, default=str)

    results["report_path"] = str(report_path)

    return results


# ==========================================
# COMMAND LINE
# ==========================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--student-id",
        required=True
    )

    parser.add_argument(
        "--semester",
        type=int,
        default=None
    )

    args = parser.parse_args()

    output = explain_student(
        args.student_id,
        args.semester
    )

    print(json.dumps(output, indent=2, default=str))
