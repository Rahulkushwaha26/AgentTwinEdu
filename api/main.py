import subprocess
import sys
import shutil

from pathlib import Path
from typing import Optional

import pandas as pd

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks

from digital_twin.student_digital_twin import (
    generate_student_twin
)
from agents import ExplainabilityAgent, RecommendationAgent
from recommendations.recommendation_engine import load_student_twin


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AgentTwinEdu API",
    description="AI Twins for Smarter Learning",
    version="1.1.0"
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def normalize_student_id(value):

    value = str(value).strip()

    try:
        numeric_value = float(value)

        if numeric_value.is_integer():
            return str(int(numeric_value))

    except (ValueError, TypeError):
        pass

    return value


def get_student_data(student_id, semester=None):

    normalized_id = normalize_student_id(student_id)

    datasets = []

    # Search both datasets
    for file_path, split_name in [
        (TRAIN_PATH, "train"),
        (TEST_PATH, "test")
    ]:

        if not file_path.exists():
            continue

        try:
            df = pd.read_csv(file_path)

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read {file_path.name}: {error}"
            )

        if "Student_ID" not in df.columns:
            raise HTTPException(
                status_code=500,
                detail=f"Student_ID column missing in {file_path.name}"
            )

        matching_rows = df[
            df["Student_ID"].apply(normalize_student_id)
            == normalized_id
        ].copy()

        if not matching_rows.empty:

            matching_rows["Dataset_Split"] = split_name

            datasets.append(matching_rows)

    if not datasets:

        raise HTTPException(
            status_code=404,
            detail=f"Student ID {student_id} not found in train.csv or test.csv."
        )

    # Combine matching records
    matching_rows = pd.concat(
        datasets,
        ignore_index=True
    )

    # Select semester
    if semester is not None:

        matching_rows = matching_rows[
            pd.to_numeric(
                matching_rows["Semester"],
                errors="coerce"
            ) == semester
        ]

        if matching_rows.empty:

            raise HTTPException(
                status_code=404,
                detail=(
                    f"Student ID {student_id} does not have "
                    f"a record for Semester {semester}."
                )
            )

    else:

        matching_rows["Semester"] = pd.to_numeric(
            matching_rows["Semester"],
            errors="coerce"
        )

        latest_semester = matching_rows["Semester"].max()

        matching_rows = matching_rows[
            matching_rows["Semester"] == latest_semester
        ]

    # Prefer train record if duplicate exists
    matching_rows["_split_order"] = (
        matching_rows["Dataset_Split"]
        .map({"train": 0, "test": 1})
    )

    matching_rows = matching_rows.sort_values(
        "_split_order"
    )

    student = matching_rows.iloc[0].drop(
        labels=["_split_order"]
    )

    return student


def get_existing_twin(student_id, semester=None):

    twin = load_student_twin(str(student_id))

    if twin is None:
        return None

    profile = twin.get("student_profile", {})

    twin_semester = profile.get("semester")

    if semester is not None:

        try:
            if int(twin_semester) != int(semester):
                return None

        except (ValueError, TypeError):
            return None

    return twin


def create_twin(student_id, semester):

    try:

        return generate_student_twin(
            str(student_id),
            semester=semester
        )

    except TypeError as error:

        raise HTTPException(
            status_code=500,
            detail=(
                "Your student_digital_twin.py must support "
                "generate_student_twin(student_id, semester=None). "
                f"Please update that function. Details: {error}"
            )
        )


def generate_explanations(student_id, semester):

    normalized_id = normalize_student_id(student_id)

    output_dir = (
        BASE_DIR
        / "explainability"
        / "outputs"
        / "dynamic"
        / f"student_{normalized_id}"
        / f"semester_{semester}"
    )

    # Remove previous explanations for this student/semester
    if output_dir.exists():
        shutil.rmtree(output_dir)

    try:

        result = ExplainabilityAgent().run(
            normalized_id,
            int(semester)
        )

        agents = result.get("agents", {})

        successful_agents = [
            name for name, data in agents.items()
            if data.get("status") == "success"
        ]

        failed_agents = {
            name: data.get("message", "Unknown error")
            for name, data in agents.items()
            if data.get("status") != "success"
        }

        return {
            "status": (
                "completed"
                if len(successful_agents) == len(agents)
                and len(agents) > 0
                else "partial"
            ),
            "successful_agents": successful_agents,
            "failed_agents": failed_agents,
            "report_path": result.get("report_path")
        }

    except Exception as error:

        raise RuntimeError(
            f"SHAP/LIME generation failed: {str(error)}"
        )


# ==========================================
# BACKGROUND EXPLAINABILITY JOBS
# ==========================================

EXPLAINABILITY_JOBS = {}


def run_explainability_background(student_id, semester):

    key = f"{normalize_student_id(student_id)}_{int(semester)}"

    EXPLAINABILITY_JOBS[key] = {
        "status": "running",
        "message": "SHAP and LIME explanations are being generated.",
        "successful_agents": [],
        "failed_agents": {}
    }

    try:

        result = generate_explanations(
            student_id,
            semester
        )

        EXPLAINABILITY_JOBS[key] = {
            **result,
            "message": "Explainability generation finished."
        }

    except Exception as error:

        EXPLAINABILITY_JOBS[key] = {
            "status": "failed",
            "message": str(error),
            "successful_agents": [],
            "failed_agents": {
                "explainability": str(error)
            }
        }

# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to AgentTwinEdu API",
        "status": "Running",
        "version": "1.1.0"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "AgentTwinEdu"
    }


# ==========================================
# GET STUDENT PROFILE
# ==========================================

@app.get("/student/{student_id}")
def student_profile(
    student_id: str,
    semester: Optional[int] = Query(
        default=None,
        ge=1,
        le=4
    )
):

    student = get_student_data(
        student_id,
        semester
    )

    return {
        "student_id": str(student_id),
        "dataset_split": student.get("Dataset_Split"),
        "profile": {
            "semester": student.get("Semester"),
            "program": student.get("Program"),
            "attendance_pct": student.get("Attendance_Pct"),
            "current_sgpa": student.get("SGPA"),
            "cgpa": student.get("CGPA"),
            "current_backlogs": student.get("Current_Backlogs")
        }
    }


# ==========================================
# GENERATE STUDENT DIGITAL TWIN
# ==========================================

@app.post("/student/{student_id}/twin")
def create_student_twin(
    student_id: str,
    semester: Optional[int] = Query(
        default=None,
        ge=1,
        le=4
    )
):

    # Validate student and semester first
    get_student_data(student_id, semester)

    try:

        twin = create_twin(
            student_id,
            semester
        )

        return {
            "message": "Student Digital Twin generated successfully",
            "student_twin": twin
        }

    except HTTPException:
        raise

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Twin generation failed: {str(error)}"
        )


# ==========================================
# GET EXISTING DIGITAL TWIN
# ==========================================

@app.get("/student/{student_id}/twin")
def get_student_twin(
    student_id: str,
    semester: Optional[int] = Query(
        default=None,
        ge=1,
        le=4
    )
):

    twin = get_existing_twin(
        student_id,
        semester
    )

    if twin is None:

        raise HTTPException(
            status_code=404,
            detail=(
                "Digital Twin not found for the requested semester. "
                "Generate it first."
            )
        )

    return twin


# ==========================================
# GENERATE RECOMMENDATIONS
# ==========================================

@app.get("/student/{student_id}/recommendations")
def student_recommendations(
    student_id: str,
    semester: Optional[int] = Query(
        default=None,
        ge=1,
        le=4
    )
):

    student = get_student_data(
        student_id,
        semester
    )

    twin = get_existing_twin(
        student_id,
        semester
    )

    recommendations = RecommendationAgent().run(
        student,
        twin
    )

    return {
        "student_id": str(student_id),
        "semester": student.get("Semester"),
        "dataset_split": student.get("Dataset_Split"),
        "twin_integrated": twin is not None,
        "total_recommendations": len(recommendations),
        "recommendations": recommendations
    }

# ==========================================
# CHECK EXPLAINABILITY STATUS
# ==========================================

@app.get("/student/{student_id}/explainability")
def get_explainability_status(
    student_id: str,
    semester: int = Query(ge=1, le=4)
):

    key = f"{normalize_student_id(student_id)}_{semester}"

    return EXPLAINABILITY_JOBS.get(
        key,
        {
            "status": "not_started",
            "message": "Explainability generation has not started.",
            "successful_agents": [],
            "failed_agents": {}
        }
    )



# ==========================================
# GENERATE TWIN + RECOMMENDATIONS
# EXPLAINABILITY RUNS IN BACKGROUND
# ==========================================

@app.post("/student/{student_id}/analyze")
def analyze_student(
    student_id: str,
    background_tasks: BackgroundTasks,
    semester: Optional[int] = Query(
        default=None,
        ge=1,
        le=4
    )
):

    # Step 1: Find student
    student = get_student_data(
        student_id,
        semester
    )

    selected_semester = int(student["Semester"])

    try:

        # Step 2: Generate Digital Twin
        twin = create_twin(
            student_id,
            selected_semester
        )

        # Step 3: Generate Recommendations
        recommendations = RecommendationAgent().run(
            student,
            twin
        )

        # Step 4: Schedule explainability in background
        normalized_id = normalize_student_id(student_id)

        job_key = f"{normalized_id}_{selected_semester}"

        EXPLAINABILITY_JOBS[job_key] = {
            "status": "pending",
            "message": "Explainability job is waiting to start.",
            "successful_agents": [],
            "failed_agents": {}
        }

        background_tasks.add_task(
            run_explainability_background,
            normalized_id,
            selected_semester
        )

        # Step 5: Return dashboard data immediately
        return {
            "message": "Student analysis generated successfully",
            "student_id": normalized_id,
            "semester": selected_semester,
            "dataset_split": student.get("Dataset_Split"),
            "student_twin": twin,
            "recommendations": recommendations,
            "explainability": {
                "status": "pending",
                "message": "SHAP and LIME explanations are generating in the background."
            }
        }

    except HTTPException:
        raise

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Student analysis failed: {str(error)}"
        )