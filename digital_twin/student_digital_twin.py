
import os
import re
import json
import argparse
import joblib
import pandas as pd
import numpy as np

from agents import (
    AcademicAgent,
    PlacementAgent,
    RiskAgent,
    BehaviourAgent,
)


# ==========================================
# CONFIGURATION
# ==========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "digital_twin" / "outputs"

PERFORMANCE_FEATURES = [
    "Semester", "Age", "Gender", "Program", "Income_Level",
    "Admission_Score", "Attendance_Pct", "LMS_Logins",
    "Avg_Session_Min", "Resource_Views", "Video_Watch_Pct",
    "Quiz_Attempts", "Assignment_Submission_Pct", "Forum_Posts",
    "Internal_Marks", "Lab_Marks", "Assessment_Score",
    "Assignment_Score", "Weekly_Study_Hours", "SGPA", "CGPA",
    "Credits", "Previous_Backlogs", "Current_Backlogs",
    "Failed_Subjects", "Engagement_Score", "Engagement_Level",
    "Academic_Average", "Learning_Activity",
    "Total_Backlog_Burden"
]


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def to_python(value):
    """Convert NumPy/Pandas values into JSON-safe values."""

    if isinstance(value, dict):
        return {str(k): to_python(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_python(v) for v in value]

    if isinstance(value, np.ndarray):
        return [to_python(v) for v in value.tolist()]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if pd.isna(value):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)

def load_student(student_id, semester=None):

    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "Training or testing dataset not found."
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if "Student_ID" not in train_df.columns or "Student_ID" not in test_df.columns:
        raise ValueError("Student_ID column missing from dataset.")

    # Search both datasets
    train_matches = train_df[
        train_df["Student_ID"].astype(str) == str(student_id)
    ].copy()

    test_matches = test_df[
        test_df["Student_ID"].astype(str) == str(student_id)
    ].copy()

    if not train_matches.empty:
        matching_rows = train_matches
        dataset_split = "train"
    elif not test_matches.empty:
        matching_rows = test_matches
        dataset_split = "test"
    else:
        raise ValueError(
            f"Student ID {student_id} not found in train.csv or test.csv."
        )

    if semester is not None:
        matching_rows = matching_rows[
            matching_rows["Semester"].astype(str) == str(semester)
        ]

        if matching_rows.empty:
            raise ValueError(
                f"Semester {semester} not found for Student ID {student_id}."
            )
    else:
        # If semester is not supplied, select the latest available semester.
        latest_semester = matching_rows["Semester"].max()

        matching_rows = matching_rows[
            matching_rows["Semester"] == latest_semester
        ]

    student = matching_rows.iloc[[0]].copy()
    student.attrs["dataset_split"] = dataset_split

    return student

def load_model(filename):

    path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


def get_pipeline_features(model):

    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    preprocessor = model.named_steps.get("preprocessor")

    if preprocessor is not None and hasattr(
        preprocessor, "feature_names_in_"
    ):
        return list(preprocessor.feature_names_in_)

    raise ValueError(
        "Could not retrieve trained feature names from pipeline."
    )


# ==========================================
# ACADEMIC PERFORMANCE AGENT
# ==========================================

def predict_academic_performance(student):

    model = load_model("performance_ensemble.pkl")

    X = student.reindex(columns=PERFORMANCE_FEATURES)

    prediction = model.predict(X)[0]

    return {
        "predicted_future_sgpa": float(prediction),
        "model": "RF + XGBoost Ensemble"
    }


# ==========================================
# PLACEMENT AGENT
# ==========================================

def predict_placement(student):

    model = load_model("placement_pipeline.joblib")

    features = get_pipeline_features(model)

    X = student.reindex(columns=features)

    prediction = model.predict(X)[0]

    return {
        "placement_probability_raw": float(prediction),
        "model": "RF + XGBoost Voting Regressor",
        "note": "Raw prediction; verify target scale before displaying as percentage."
    }


# ==========================================
# ACADEMIC RISK AGENT
# ==========================================

def predict_risk(student, model_filename):

    saved_data = load_model(model_filename)

    model = saved_data["model"]
    encoder = saved_data["label_encoder"]

    features = get_pipeline_features(model)

    X = student.reindex(columns=features)

    prediction = model.predict(X)[0]

    original_label = encoder.inverse_transform(
        np.array([prediction], dtype=int)
    )[0]

    probabilities = model.predict_proba(X)[0]

    classes = encoder.inverse_transform(
        np.arange(len(encoder.classes_))
    )

    probability_map = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }

    return {
        "predicted_class": str(original_label),
        "class_probabilities": probability_map
    }


# ==========================================
# BEHAVIOUR AGENT
# ==========================================

def predict_behaviour(student):

    saved_data = load_model("behaviour_pipeline.joblib")

    model = saved_data["model"]
    encoder = saved_data["label_encoder"]

    features = get_pipeline_features(model)

    X = student.reindex(columns=features)

    prediction = model.predict(X)[0]

    original_label = encoder.inverse_transform(
        np.array([prediction], dtype=int)
    )[0]

    probabilities = model.predict_proba(X)[0]

    classes = encoder.inverse_transform(
        np.arange(len(encoder.classes_))
    )

    probability_map = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }

    return {
        "engagement_level": str(original_label),
        "class_probabilities": probability_map
    }


# ==========================================
# STUDENT DIGITAL TWIN
# ==========================================

def generate_student_twin(student_id, semester=None):

    print("\nGenerating Student Digital Twin...")
    print("Student ID:", student_id)

    student = load_student(student_id, semester)

    twin = {
        "student_id": str(student_id),

        "student_profile": {
            "semester": student.iloc[0].get("Semester"),
            "program": student.iloc[0].get("Program"),
            "attendance_pct": student.iloc[0].get("Attendance_Pct"),
            "current_sgpa": student.iloc[0].get("SGPA"),
            "cgpa": student.iloc[0].get("CGPA"),
            "dataset_split": student.attrs.get("dataset_split", "unknown")
        },

        "predictions": {}
    }

    # Each task-specific agent delegates to the already-trained model logic.
    # The predictor functions and their output schemas remain unchanged.
    print("\\nRunning Academic Performance Agent...")
    twin["predictions"]["academic_performance"] = AcademicAgent().run(
        student, predict_academic_performance
    )

    print("Running Placement Agent...")
    twin["predictions"]["placement"] = PlacementAgent().run(
        student, predict_placement
    )

    print("Running Backlog Risk Agent...")
    twin["predictions"]["backlog_risk"] = RiskAgent().run(
        student, predict_risk, "backlog_risk_pipeline.joblib"
    )

    print("Running High Risk Agent...")
    twin["predictions"]["high_risk"] = RiskAgent().run(
        student, predict_risk, "high_risk_flag_pipeline.joblib"
    )

    print("Running Behaviour Agent...")
    twin["predictions"]["behaviour"] = BehaviourAgent().run(
        student, predict_behaviour
    )

    # Convert all values into JSON-compatible types
    twin = to_python(twin)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(student_id))

    output_path = os.path.join(
        OUTPUT_DIR,
        f"student_{safe_id}_twin.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(twin, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("STUDENT DIGITAL TWIN GENERATED SUCCESSFULLY")
    print("=" * 50)

    print("\nOutput:", output_path)

    print("\nPredictions:")
    print(json.dumps(twin["predictions"], indent=4))

    return twin


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate Student Digital Twin"
    )

    parser.add_argument(
        "--student-id",
        required=True,
        help="Student ID from processed test dataset"
    )

    parser.add_argument(
        "--semester",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="Semester number (1 to 4). Defaults to latest semester."
    )

    args = parser.parse_args()

    generate_student_twin(args.student_id, args.semester)
