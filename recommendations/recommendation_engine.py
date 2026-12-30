
import pandas as pd
from pathlib import Path
import json
import re

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "test.csv"

TWIN_DIR = BASE_DIR / "digital_twin" / "outputs"

OUTPUT_DIR = BASE_DIR / "recommendations" / "outputs"

OUTPUT_PATH = OUTPUT_DIR / "student_recommendations.csv"


# ==========================================
# LOAD STUDENT DIGITAL TWIN
# ==========================================

def load_student_twin(student_id):

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(student_id))

    twin_path = TWIN_DIR / f"student_{safe_id}_twin.json"

    if not twin_path.exists():
        return None

    try:
        with open(twin_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        print(f"Warning: Could not load Twin for {student_id}: {error}")
        return None


# ==========================================
# RECOMMENDATION ENGINE
# ==========================================

def generate_recommendations(student, twin=None):

    recommendations = []

    def add(priority, category, issue, action):
        recommendations.append({
            "Priority": priority,
            "Category": category,
            "Identified_Issue": issue,
            "Recommended_Action": action
        })

    # --------------------------------------
    # ACADEMIC PERFORMANCE
    # --------------------------------------

    attendance = student.get("Attendance_Pct", 100)

    if pd.notna(attendance) and attendance < 75:
        add(
            "High", "Academic",
            "Low attendance",
            "Improve class attendance and maintain at least 75% attendance."
        )

    assignment = student.get("Assignment_Submission_Pct", 100)

    if pd.notna(assignment) and assignment < 75:
        add(
            "High", "Academic",
            "Low assignment submission",
            "Complete pending assignments and follow a weekly submission schedule."
        )

    study_hours = student.get("Weekly_Study_Hours", 0)

    if pd.notna(study_hours) and study_hours < 10:
        add(
            "Medium", "Academic",
            "Insufficient study hours",
            "Create a daily study timetable and gradually increase focused study time."
        )

    internal_marks = student.get("Internal_Marks", 100)

    if pd.notna(internal_marks) and internal_marks < 40:
        add(
            "High", "Academic",
            "Low internal marks",
            "Revise core subjects, practice previous questions and seek faculty guidance."
        )

    # --------------------------------------
    # BACKLOG RISK - RULE BASED
    # --------------------------------------

    backlogs = student.get("Current_Backlogs", 0)

    if pd.notna(backlogs) and backlogs > 0:
        add(
            "High", "Backlog",
            "Current backlogs detected",
            "Prepare a subject-wise recovery plan and prioritize backlog examinations."
        )

    failed_subjects = student.get("Failed_Subjects", 0)

    if pd.notna(failed_subjects) and failed_subjects > 0:
        add(
            "High", "Backlog",
            "Failed subjects detected",
            "Identify difficult topics and schedule weekly doubt-clearing sessions."
        )

    # --------------------------------------
    # PLACEMENT PREPARATION
    # --------------------------------------

    aptitude = student.get("Aptitude_Score", 100)

    if pd.notna(aptitude) and aptitude < 60:
        add(
            "Medium", "Placement",
            "Aptitude skills need improvement",
            "Practice quantitative aptitude, logical reasoning and verbal ability regularly."
        )

    coding = student.get("Coding_Score", 100)

    if pd.notna(coding) and coding < 60:
        add(
            "High", "Placement",
            "Coding skills need improvement",
            "Practice programming problems and implement small coding projects."
        )

    dsa = student.get("DSA_Score", 100)

    if pd.notna(dsa) and dsa < 60:
        add(
            "High", "Placement",
            "DSA skills need improvement",
            "Study arrays, strings, linked lists, trees, graphs and problem-solving patterns."
        )

    communication = student.get("Communication_Score", 100)

    if pd.notna(communication) and communication < 60:
        add(
            "Medium", "Placement",
            "Communication skills need improvement",
            "Practice mock interviews, group discussions and spoken communication."
        )

    projects = student.get("Projects_Count", 0)

    if pd.notna(projects) and projects < 2:
        add(
            "Medium", "Placement",
            "Limited project experience",
            "Build at least two practical projects and document them in a portfolio."
        )

    internship = student.get("Internship", 0)

    if pd.notna(internship) and str(internship).strip().lower() in [
        "no", "false", "0", "none"
    ]:
        add(
            "Medium", "Placement",
            "No internship experience recorded",
            "Explore relevant internships and practical industry training opportunities."
        )

    # --------------------------------------
    # LEARNING BEHAVIOUR - RULE BASED
    # --------------------------------------

    lms_logins = student.get("LMS_Logins", 100)

    if pd.notna(lms_logins) and lms_logins < 5:
        add(
            "Medium", "Learning Behaviour",
            "Low LMS activity",
            "Use the Learning Management System regularly to access study resources."
        )

    video_watch = student.get("Video_Watch_Pct", 100)

    if pd.notna(video_watch) and video_watch < 40:
        add(
            "Low", "Learning Behaviour",
            "Low educational video engagement",
            "Follow relevant lecture videos and complete the recommended learning material."
        )

    # ======================================
    # AI DIGITAL TWIN-BASED RECOMMENDATIONS
    # ======================================

    if twin is not None:

        predictions = twin.get("predictions", {})

        # ----------------------------------
        # AI BACKLOG RISK PREDICTION
        # ----------------------------------

        backlog_prediction = predictions.get("backlog_risk", {})

        backlog_class = str(
            backlog_prediction.get("predicted_class", "")
        ).strip().lower()

        if backlog_class == "high":
            add(
                "High",
                "AI Academic Risk",
                "AI model predicts high backlog risk",
                "Follow an immediate academic recovery plan, prioritize difficult subjects and attend regular doubt-clearing sessions."
            )

        elif backlog_class == "medium":
            add(
                "Medium",
                "AI Academic Risk",
                "AI model predicts medium backlog risk",
                "Monitor academic progress weekly and strengthen preparation in weak subjects."
            )

        # ----------------------------------
        # AI HIGH RISK PREDICTION
        # ----------------------------------

        high_risk_prediction = predictions.get("high_risk", {})

        high_risk_class = str(
            high_risk_prediction.get("predicted_class", "")
        ).strip().lower()

        if high_risk_class in ["1", "true", "yes", "high"]:
            add(
                "High",
                "AI Academic Risk",
                "AI model identifies student as high risk",
                "Arrange personalized academic mentoring and monitor attendance, assessments and backlog progress regularly."
            )

        # ----------------------------------
        # AI BEHAVIOUR PREDICTION
        # ----------------------------------

        behaviour_prediction = predictions.get("behaviour", {})

        engagement_level = str(
            behaviour_prediction.get("engagement_level", "")
        ).strip().lower()

        if engagement_level == "low":
            add(
                "High",
                "AI Learning Behaviour",
                "AI model predicts low learning engagement",
                "Create a personalized learning schedule, increase LMS participation and complete short weekly learning goals."
            )

        elif engagement_level == "medium":
            add(
                "Medium",
                "AI Learning Behaviour",
                "AI model predicts medium learning engagement",
                "Improve learning consistency through regular LMS activity, quizzes and structured study sessions."
            )

        # ----------------------------------
        # AI ACADEMIC PERFORMANCE
        # ----------------------------------

        performance_prediction = predictions.get(
            "academic_performance", {}
        )

        predicted_sgpa = performance_prediction.get(
            "predicted_future_sgpa"
        )

        # Prediction is included as context in output.
        # No arbitrary SGPA threshold is assumed here.

    # --------------------------------------
    # GENERAL RECOMMENDATION
    # --------------------------------------

    if not recommendations:
        add(
            "Low",
            "General",
            "No major issues detected by current rules or available AI predictions",
            "Continue consistent learning, regular assessments and placement preparation."
        )

    return recommendations


# ==========================================
# PROCESS ALL STUDENTS
# ==========================================

def main():

    print("\nStarting AgentTwinEdu Recommendation Agent...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    all_recommendations = []

    twin_count = 0

    for index, student in df.iterrows():

        student_id = student.get("Student_ID", index + 1)

        # Load corresponding Student Digital Twin
        twin = load_student_twin(student_id)

        if twin is not None:
            twin_count += 1

        # Generate combined recommendations
        recommendations = generate_recommendations(
            student,
            twin
        )

        for recommendation in recommendations:

            recommendation["Student_ID"] = student_id

            if twin is not None:
                recommendation["Twin_Integrated"] = True
            else:
                recommendation["Twin_Integrated"] = False

            all_recommendations.append(recommendation)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result_df = pd.DataFrame(all_recommendations)

    result_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 50)
    print("RECOMMENDATION GENERATION COMPLETED")
    print("=" * 50)

    print("Students processed:", len(df))
    print("Digital Twins integrated:", twin_count)
    print("Rule-based only students:", len(df) - twin_count)
    print("Recommendations generated:", len(result_df))

    print("Output saved:", OUTPUT_PATH)

    print("\nSample Recommendations:")

    if not result_df.empty:
        print(result_df.head(10).to_string(index=False))
    else:
        print("No recommendations generated.")

    return result_df


if __name__ == "__main__":
    main()
