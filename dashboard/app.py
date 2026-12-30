
import streamlit as st
import streamlit.components.v1 as components
import requests
import pandas as pd
import json
import re
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

API_URL = "http://127.0.0.1:8000"
BASE_DIR = Path(__file__).resolve().parent.parent
EXPLAINABILITY_DIR = BASE_DIR / "explainability" / "outputs"

st.set_page_config(
    page_title="AgentTwinEdu | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# THEME
# =====================================================
st.markdown("""
<style>

/* =================================
   1. MAIN DASHBOARD
================================= */

.stApp {
    background: #F6F9F6 !important;
    color: #263F33 !important;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #075638 !important;
    font-weight: 750 !important;
}

p, label {
    color: #526B5D;
}

/* =================================
   2. SIDEBAR
================================= */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #075333 0%,
        #063F2D 55%,
        #052F25 100%
    ) !important;
    border-right: 1px solid #0A6743;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #E0F0E5 !important;
}

/* Sidebar inputs */

section[data-testid="stSidebar"] input {
    background: #FFFFFF !important;
    color: #173D2C !important;
    border: 1px solid #B9D7C4 !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border-radius: 10px !important;
    border: 1px solid #B9D7C4 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #173D2C !important;
}

/* =================================
   3. HERO SECTION
================================= */

.hero {
    background: linear-gradient(
        110deg,
        #D5F0DA,
        #E8F6E9,
        #C6EACD
    ) !important;
    border: 1px solid #B8DFC2;
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 22px;
}

.hero h2 {
    color: #064D32 !important;
    margin: 0 0 10px 0;
}

.hero p {
    color: #315B43 !important;
    font-size: 1.08rem;
}

/* =================================
   4. METRIC CARDS
================================= */

div[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #D8E8DC !important;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(15, 75, 45, 0.08);
}

[data-testid="stMetricLabel"] {
    color: #526E5D !important;
}

[data-testid="stMetricValue"] {
    color: #075638 !important;
    font-weight: 800 !important;
}

/* =================================
   5. BUTTONS
================================= */

.stButton > button {
    background: linear-gradient(
        90deg,
        #159653,
        #087A45
    ) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 0.65rem 1rem !important;
    font-weight: 700 !important;
}

.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #075B37 !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(0, 90, 48, 0.2);
}

/* Sidebar button */

section[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(
        90deg,
        #20B765,
        #07934F
    ) !important;
    color: #FFFFFF !important;
    border: 1px solid #42D17D !important;
    min-height: 48px;
}

/* Download button */

.stDownloadButton > button {
    background: #E5F4E9 !important;
    color: #075638 !important;
    border: 1px solid #A9D5B6 !important;
    border-radius: 10px !important;
}

.stDownloadButton > button p,
.stDownloadButton > button span {
    color: #075638 !important;
}

/* =================================
   6. INPUT FIELDS
================================= */

.stTextInput input,
.stNumberInput input {
    background: #FFFFFF !important;
    color: #173D2C !important;
    border: 1px solid #BBD4C2 !important;
    border-radius: 9px !important;
}

/* =================================
   7. TABS
================================= */

div[data-testid="stTabs"] button {
    color: #476553 !important;
    font-weight: 650 !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #087A45 !important;
    border-bottom: 3px solid #159653 !important;
}

/* =================================
   8. EXPANDERS
================================= */

div[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #D5E6D9 !important;
    border-radius: 13px;
}

div[data-testid="stExpander"] summary {
    color: #14583A !important;
    font-weight: 600;
}

/* =================================
   9. FACTOR CARDS
================================= */

.factor-card {
    background: #FFFFFF !important;
    border: 1px solid #D7E7DB;
    border-radius: 13px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 3px 10px rgba(15, 75, 45, 0.05);
}

.factor-name {
    color: #075638;
    font-size: 1rem;
    font-weight: 750;
}

.factor-detail {
    color: #63796B;
    font-size: .88rem;
    margin-top: 5px;
}

.positive {
    color: #138747;
    font-weight: 700;
}

.negative {
    color: #C05243;
    font-weight: 700;
}

.neutral {
    color: #65776B;
    font-weight: 600;
}

/* =================================
   10. IMPORTANT: ALERT BOX FIX
================================= */

/* Outer alert container */

div[data-testid="stAlert"] {
    background: #E8F4EC !important;
    background-color: #E8F4EC !important;
    border: 1px solid #B9DCC4 !important;
    border-radius: 13px !important;
    padding: 16px !important;
    box-shadow: none !important;
    color: #24543A !important;
}

/* Inner alert containers - remove dark backgrounds */

div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] > div > div,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* All alert text */

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
    color: #24543A !important;
    font-weight: 500 !important;
}

/* Alert icon */

div[data-testid="stAlert"] svg {
    color: #27834D !important;
}

/* =================================
   11. DIVIDERS
================================= */

hr {
    border-color: #D5E4D9 !important;
}

/* =================================
   12. SCROLLBAR
================================= */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-thumb {
    background: #A9CBB3;
    border-radius: 10px;
}

::-webkit-scrollbar-track {
    background: #F1F6F2;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# API FUNCTIONS
# =====================================================

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )
        return response.status_code == 200
    except requests.RequestException:
        return False

def analyze_student(student_id, semester):
    try:
        with st.spinner(
            f"Generating analysis for Student {student_id}, Semester {semester}... "
            "Please wait."
        ):
            response = requests.post(
                f"{API_URL}/student/{student_id}/analyze",
                params={"semester": semester},
                timeout=(10,60)
            )

        if response.status_code == 200:
            st.success("Student analysis generated successfully!")
            return response.json()

        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        st.error(f"API Error ({response.status_code}): {detail}")

    except requests.exceptions.ConnectTimeout:
        st.error(
            "FastAPI connection timeout. Check whether the backend is running."
        )

    except requests.exceptions.ReadTimeout:
        st.error(
            "Analysis is taking too long. Check the FastAPI terminal "
            "for the exact processing status."
        )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. Make sure the backend is running "
            "at http://127.0.0.1:8000"
        )

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

    except Exception as error:
        st.error(f"Unexpected error: {error}")

    return None

def get_explainability_status(student_id, semester):

    try:

        response = requests.get(
            f"{API_URL}/student/{student_id}/explainability",
            params={"semester": semester},
            timeout=10
        )

        if response.status_code == 200:
            return response.json()

        st.error(
            f"Could not fetch explainability status: {response.text}"
        )

    except requests.RequestException as error:

        st.error(
            f"Explainability status request failed: {error}"
        )

    return None


# =====================================================
# GENERAL HELPERS
# =====================================================

def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def readable_feature(feature):
    feature = str(feature)

    match = re.search(
        r"(?:num__|cat__)(.*?)(?=\s*(?:<=|>=|<|>|$))",
        feature
    )

    if match:
        feature = match.group(1)

    feature = feature.replace("num__", "")
    feature = feature.replace("cat__", "")
    feature = feature.replace("_", " ")

    return feature.strip().title()


# =====================================================
# EXPLAINABILITY REPORT
# =====================================================

AGENT_TITLES = {
    "academic": "Academic Performance Agent",
    "placement": "Placement Agent",
    "backlog_risk": "Backlog Risk Agent",
    "high_risk": "Academic Risk Agent",
    "behaviour": "Learning Behaviour Agent"
}

REGRESSION_AGENTS = ["academic", "placement"]


def load_explainability_report(student_id, semester):

    report_path = (
        EXPLAINABILITY_DIR
        / "dynamic"
        / f"student_{student_id}"
        / f"semester_{semester}"
        / "explainability_report.json"
    )

    if not report_path.exists():
        return None

    try:
        with open(report_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):
        return None


# =====================================================
# STUDENT-FRIENDLY PREDICTION TEXT
# =====================================================

def format_agent_prediction(agent, prediction):

    if prediction is None:
        return "Prediction information is unavailable."

    if agent == "academic":
        try:
            return (
                f"The AI model estimates your future SGPA "
                f"to be {float(prediction):.2f}."
            )
        except (ValueError, TypeError):
            return f"Estimated future SGPA: {prediction}"

    if agent == "placement":
        try:
            return (
                f"The placement model generated a raw score "
                f"of {float(prediction):.4f}. "
                "This is a model output, not a placement percentage."
            )
        except (ValueError, TypeError):
            return f"Placement model output: {prediction}"

    if agent == "backlog_risk":
        return f"The model's predicted backlog category is '{prediction}'."

    if agent == "high_risk":
        return f"The model's predicted academic risk category is '{prediction}'."

    if agent == "behaviour":
        return (
            f"The model's predicted learning engagement category "
            f"is '{prediction}'."
        )

    return f"Model prediction: {prediction}"


# =====================================================
# SHAP FEATURE COLLECTION
# =====================================================

def collect_shap_factors(agent_data):

    shap_results = agent_data.get("shap", [])
    feature_summary = {}

    for model_result in shap_results:

        model_name = model_result.get("model", "Model")
        features = model_result.get("top_features", [])

        for rank, item in enumerate(features, start=1):

            feature = item.get("Feature")

            contribution = safe_float(
                item.get("SHAP_Contribution")
            )

            absolute = safe_float(
                item.get("Absolute_Contribution")
            )

            if not feature or contribution is None:
                continue

            if absolute is None:
                absolute = abs(contribution)

            if feature not in feature_summary:
                feature_summary[feature] = {
                    "count": 0,
                    "rank_total": 0,
                    "absolute_total": 0,
                    "directions": [],
                    "models": []
                }

            record = feature_summary[feature]

            record["count"] += 1
            record["rank_total"] += rank
            record["absolute_total"] += absolute

            record["directions"].append(
                1 if contribution > 0 else
                -1 if contribution < 0 else 0
            )

            record["models"].append(model_name)

    sorted_features = sorted(
        feature_summary.items(),
        key=lambda item: (
            -item[1]["count"],
            item[1]["rank_total"] / item[1]["count"],
            -item[1]["absolute_total"] / item[1]["count"]
        )
    )

    return sorted_features


# =====================================================
# STUDENT-FRIENDLY EXPLANATION DISPLAY
# =====================================================

def show_student_friendly_explanations(report):

    st.subheader("💡 Your AI Explanation in Simple Words")

    st.write(
        "This section explains what the AI models predicted "
        "and which student-related factors influenced their outputs."
    )

    agents = report.get("agents", {})

    if not agents:
        st.info("No agent explanation details are available.")
        return

    for agent, agent_data in agents.items():

        title = AGENT_TITLES.get(
            agent,
            agent.replace("_", " ").title()
        )

        with st.container(border=True):

            st.markdown(f"### 🤖 {title}")

            if agent_data.get("status") != "success":

                st.warning(
                    "The explanation for this module "
                    "could not be generated."
                )

                st.caption(
                    agent_data.get(
                        "message",
                        "No additional error details available."
                    )
                )

                continue

            prediction = agent_data.get("prediction")

            st.markdown("**1. What did the AI predict?**")

            st.write(
                format_agent_prediction(agent, prediction)
            )

            st.markdown(
                "**2. Which factors influenced the prediction?**"
            )

            factors = collect_shap_factors(agent_data)

            if not factors:

                st.info(
                    "The model prediction is available, "
                    "but feature-level explanations are unavailable."
                )

                continue

            if agent in REGRESSION_AGENTS:

                upward = []
                downward = []
                mixed = []

                for feature, details in factors:

                    directions = details["directions"]

                    if not directions:
                        mixed.append(feature)

                    elif all(value > 0 for value in directions):
                        upward.append(feature)

                    elif all(value < 0 for value in directions):
                        downward.append(feature)

                    else:
                        mixed.append(feature)

                if upward:

                    st.markdown(
                        "🟢 **Factors that raised the model's estimate**"
                    )

                    for feature in upward[:4]:
                        st.write(f"• {readable_feature(feature)}")

                if downward:

                    st.markdown(
                        "🟠 **Factors that lowered the model's estimate**"
                    )

                    for feature in downward[:4]:
                        st.write(f"• {readable_feature(feature)}")

                if mixed:

                    st.markdown("**Other influential factors**")

                    for feature in mixed[:4]:
                        st.write(f"• {readable_feature(feature)}")

            else:

                st.write(
                    "These inputs were among the most influential "
                    "when the AI selected its predicted category:"
                )

                for feature, details in factors[:5]:
                    st.write(f"• {readable_feature(feature)}")

                st.caption(
                    "These factors influence the model's predicted category. "
                    "Their contribution does not automatically mean "
                    "that a factor is good or bad."
                )

            st.caption(
                "These explanations describe how the model used the "
                "available data. They do not prove cause and effect."
            )


# =====================================================
# TECHNICAL SHAP & LIME DISPLAY
# IMPORTANT: NO EXPANDER INSIDE THIS FUNCTION
# =====================================================

def show_dynamic_explanations(student_id, semester):

    student_folder = (
        EXPLAINABILITY_DIR
        / "dynamic"
        / f"student_{student_id}"
        / f"semester_{semester}"
    )

    if not student_folder.exists():

        st.warning(
            "Technical explanations are not available for this student "
            "and semester. Generate Student Analysis first."
        )

        return

    agent_folders = sorted(
        folder
        for folder in student_folder.iterdir()
        if folder.is_dir()
    )

    if not agent_folders:
        st.warning("No agent explanation folders were generated.")
        return

    for agent_folder in agent_folders:

        agent_name = agent_folder.name.replace("_", " ").title()

        st.markdown(f"### 🤖 {agent_name}")

        # -----------------------------
        # SHAP
        # -----------------------------

        st.markdown("#### SHAP Explanation")

        shap_images = list(
            agent_folder.glob("*shap*.png")
        )

        shap_csvs = list(
            agent_folder.glob("*shap*.csv")
        )

        if shap_images:

            for image_path in shap_images:

                st.image(
                    str(image_path),
                    caption=image_path.stem.replace("_", " ").title(),
                    use_container_width=True
                )

        else:
            st.info("SHAP graph is not available.")

        if shap_csvs:

            for csv_path in shap_csvs:

                try:

                    df = pd.read_csv(csv_path)

                    if "Absolute_Contribution" in df.columns:

                        df["Absolute_Contribution"] = pd.to_numeric(
                            df["Absolute_Contribution"],
                            errors="coerce"
                        )

                        df = df.sort_values(
                            "Absolute_Contribution",
                            ascending=False
                        )

                    st.caption(
                        f"SHAP feature contributions: {csv_path.name}"
                    )

                    st.dataframe(
                        df.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as error:

                    st.warning(
                        f"Could not read SHAP file: {error}"
                    )

        else:
            st.info("SHAP contribution data is not available.")

        st.divider()

        # -----------------------------
        # LIME
        # -----------------------------

        st.markdown("#### LIME Explanation")

        lime_csvs = list(
            agent_folder.glob("*lime*.csv")
        )

        lime_htmls = list(
            agent_folder.glob("*lime*.html")
        )

        if lime_csvs:

            for csv_path in lime_csvs:

                try:

                    df = pd.read_csv(csv_path)

                    contribution_columns = [
                        col for col in df.columns
                        if "contribution" in col.lower()
                    ]

                    if contribution_columns:

                        col = contribution_columns[0]

                        df["_absolute"] = pd.to_numeric(
                            df[col],
                            errors="coerce"
                        ).abs()

                        df = df.sort_values(
                            "_absolute",
                            ascending=False
                        ).drop(columns=["_absolute"])

                    st.caption(
                        f"LIME feature contributions: {csv_path.name}"
                    )

                    st.dataframe(
                        df.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as error:

                    st.warning(
                        f"Could not read LIME file: {error}"
                    )

        if lime_htmls:

            for html_path in lime_htmls:

                try:

                    html_content = html_path.read_text(
                        encoding="utf-8"
                    )

                    components.html(
                        html_content,
                        height=550,
                        scrolling=True
                    )

                except Exception as error:

                    st.warning(
                        f"Could not display LIME HTML: {error}"
                    )

        if not lime_csvs and not lime_htmls:
            st.info("LIME explanation is not available.")

        st.divider()

    st.caption(
        "SHAP and LIME describe model contributions. "
        "They do not establish causation or automatically indicate "
        "whether a feature is good or bad for a student."
    )


# =====================================================
# PROBABILITY DISPLAY
# =====================================================

def display_probabilities(probabilities):

    if not isinstance(probabilities, dict) or not probabilities:
        st.info("Probability details are not available.")
        return

    for label, value in probabilities.items():

        numeric_value = safe_float(value)

        if numeric_value is None:

            st.write(f"**{label}:** {value}")

        elif 0 <= numeric_value <= 1:

            st.write(
                f"**{label}:** {numeric_value * 100:.1f}%"
            )

        else:

            st.write(
                f"**{label}:** {numeric_value:.3f}"
            )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🎓 AgentTwinEdu")
    st.caption("AI Twins for Smarter Learning")

    st.divider()

    api_status = check_api()

    if api_status:
        st.success("API Connected")
    else:
        st.error("API Disconnected")

    st.markdown("### Student Selection")

    student_id = st.text_input(
        "Student ID",
        value="1"
    )

    semester = st.selectbox(
        "Select Semester",
        [1, 2, 3, 4],
        index=3
    )

    analyze_button = st.button(
        "Generate Student Analysis",
        use_container_width=True
    )

    st.divider()

    st.caption(
        "Multi-Agent Student Digital Twin Framework"
    )


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h2>🎓 AgentTwinEdu Dashboard</h2>
    <p>
        AI-powered student intelligence platform.
        Understand academic performance, placement readiness,
        academic risk and learning behaviour.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# FRAMEWORK MODULES
# This is the only expander in this application.
# =====================================================

with st.expander("Explore Framework Modules"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📚 Academic Agent")
        st.write("Predicts future academic performance.")

    with col2:
        st.markdown("### 💼 Placement Agent")
        st.write("Analyzes placement-related features.")

    with col3:
        st.markdown("### ⚠️ Risk Agent")
        st.write("Identifies academic risks and backlogs.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🧠 Behaviour Agent")
        st.write("Analyzes learning engagement.")

    with col2:
        st.markdown("### 🔍 Explainability Agent")
        st.write("Explains AI model predictions.")

    with col3:
        st.markdown("### 🎯 Recommendation Agent")
        st.write("Provides personalized suggestions.")


# =====================================================
# GENERATE ANALYSIS
# =====================================================

if analyze_button:

    if not student_id.strip():

        st.warning("Please enter a Student ID.")

    elif not student_id.strip().isdigit():

        st.warning("Student ID must contain numbers only.")

    elif not api_status:

        st.error("Please start FastAPI first.")

    else:

        with st.spinner("Generating Student Digital Twin..."):

            result = analyze_student(
                student_id.strip(),
                semester
            )

            if result is not None:

                st.session_state["analysis_result"] = result

                st.session_state["analysis_student_id"] = (
                    student_id.strip()
                )

                st.session_state["analysis_semester"] = semester


# =====================================================
# EMPTY STATE
# =====================================================

if "analysis_result" not in st.session_state:

    st.info(
        "Select a Student ID and Semester, then click "
        "Generate Student Analysis."
    )

    st.stop()


# =====================================================
# CHECK SELECTED STUDENT AND SEMESTER
# =====================================================

loaded_id = st.session_state.get("analysis_student_id")
loaded_semester = st.session_state.get("analysis_semester")

if (
    loaded_id != student_id.strip()
    or loaded_semester != semester
):

    st.warning(
        "Student or semester changed. "
        "Click Generate Student Analysis to refresh."
    )

    st.stop()


# =====================================================
# EXTRACT DATA
# =====================================================

result = st.session_state["analysis_result"]

twin = result.get("student_twin", {})
profile = twin.get("student_profile", {})
predictions = twin.get("predictions", {})

recommendations = result.get("recommendations", [])

current_student_id = result.get(
    "student_id",
    loaded_id
)


# =====================================================
# STUDENT PROFILE
# =====================================================

st.divider()

st.header("👤 Student Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Student ID",
    str(current_student_id)
)

col2.metric(
    "Semester",
    str(profile.get("semester", loaded_semester))
)

col3.metric(
    "Current SGPA",
    str(profile.get("current_sgpa", "N/A"))
)

col4.metric(
    "CGPA",
    str(profile.get("cgpa", "N/A"))
)

col1, col2 = st.columns(2)

with col1:
    st.write("**Program**")
    st.write(profile.get("program", "N/A"))

with col2:
    st.write("**Attendance**")

    attendance = profile.get("attendance_pct", "N/A")

    st.write(
        f"{attendance}%"
        if attendance != "N/A"
        else "N/A"
    )


# =====================================================
# MAIN DASHBOARD TABS
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📚 Academic & Career",
    "⚠️ Risk & Behaviour",
    "🎯 Recommendations",
    "🔍 AI Explainability"
])


# =====================================================
# TAB 1: ACADEMIC & PLACEMENT
# =====================================================

with tab1:

    st.subheader("Academic Performance")

    academic = predictions.get(
        "academic_performance", {}
    )

    predicted_sgpa = academic.get(
        "predicted_future_sgpa"
    )

    col1, col2 = st.columns(2)

    with col1:

        if predicted_sgpa is not None:

            st.metric(
                "Predicted Future SGPA",
                f"{float(predicted_sgpa):.2f}"
            )

        else:

            st.metric(
                "Predicted Future SGPA",
                "N/A"
            )

    with col2:

        st.metric(
            "Current SGPA",
            str(profile.get("current_sgpa", "N/A"))
        )

    st.caption(
        "Academic prediction generated using the RF + XGBoost ensemble."
    )

    st.divider()

    st.subheader("Placement Analysis")

    placement = predictions.get("placement", {})

    placement_raw = placement.get(
        "placement_probability_raw"
    )

    if placement_raw is not None:

        st.metric(
            "Placement Model Output",
            f"{float(placement_raw):.4f}"
        )

        st.caption(
            "Raw model output, not a percentage."
        )

    else:

        st.info("Placement prediction unavailable.")


# =====================================================
# TAB 2: RISK & BEHAVIOUR
# =====================================================

with tab2:

    st.subheader("Academic Risk Analysis")

    risk = predictions.get("backlog_risk", {})
    high_risk = predictions.get("high_risk", {})

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Backlog Risk")

        st.metric(
            "Predicted Class",
            str(risk.get("predicted_class", "N/A"))
        )

        display_probabilities(
            risk.get("class_probabilities", {})
        )

    with col2:

        st.markdown("#### High Risk Classification")

        st.metric(
            "Predicted Class",
            str(high_risk.get("predicted_class", "N/A"))
        )

        display_probabilities(
            high_risk.get("class_probabilities", {})
        )

    st.caption(
        "Predicted classes depend on the model's label encoding. "
        "Interpret them with the corresponding class definitions."
    )

    st.divider()

    st.subheader("Learning Behaviour")

    behaviour = predictions.get("behaviour", {})

    st.metric(
        "Predicted Engagement Level",
        str(behaviour.get("engagement_level", "N/A"))
    )

    display_probabilities(
        behaviour.get("class_probabilities", {})
    )


# =====================================================
# TAB 3: RECOMMENDATIONS
# =====================================================

with tab3:

    st.subheader("Personalized Recommendations")

    if recommendations:

        st.success(
            f"{len(recommendations)} recommendations generated."
        )

        rec_df = pd.DataFrame(recommendations)

        if "Priority" not in rec_df.columns:
            rec_df["Priority"] = "Low"

        priority_order = {
            "High": 0,
            "Medium": 1,
            "Low": 2
        }

        rec_df["_order"] = (
            rec_df["Priority"]
            .map(priority_order)
            .fillna(3)
        )

        rec_df = rec_df.sort_values("_order")

        for _, row in rec_df.iterrows():

            priority = str(row.get("Priority", "Low"))
            category = str(row.get("Category", "General"))

            issue = str(
                row.get("Identified_Issue", "Not specified")
            )

            action = str(
                row.get("Recommended_Action", "Not specified")
            )

            with st.container(border=True):

                st.markdown(
                    f"**{priority} Priority | {category}**"
                )

                st.write(f"**Area to improve:** {issue}")
                st.write(f"**Suggested action:** {action}")

    else:

        st.info(
            "No recommendations available for this student."
        )


# =====================================================
# TAB 4: STUDENT-FRIENDLY AI EXPLAINABILITY
# =====================================================

with tab4:

    st.subheader("🔍 Understand Your AI Predictions")

    st.write(
        "Here you can understand what the AI predicted "
        "and which factors influenced its decisions."
    )

        # ---------------------------------
    # EXPLAINABILITY STATUS
    # ---------------------------------

    if st.button(
        "🔄 Refresh Explainability Status",
        use_container_width=False
    ):

        latest_status = get_explainability_status(
            current_student_id,
            loaded_semester
        )

        if latest_status is not None:

            result["explainability"] = latest_status

            st.session_state["analysis_result"] = result

            st.rerun()

    explanation_status = result.get("explainability", {})

    status = explanation_status.get(
        "status",
        "not_started"
    )

    if status == "completed":

        st.success(
            "All available AI explanations have been generated."
        )

    elif status == "partial":

        st.warning(
            "Some AI explanations could not be generated."
        )

        failed_agents = explanation_status.get(
            "failed_agents",
            {}
        )

        for agent, error in failed_agents.items():
            st.write(f"**{agent}:** {error}")

    elif status in ["pending", "running"]:

        st.info(
            "Your main student analysis is ready. "
            "SHAP and LIME explanations are still being generated. "
            "Click Refresh Explainability Status after some time."
        )

    elif status == "failed":

        st.error(
            explanation_status.get(
                "message",
                "Explainability generation failed."
            )
        )

    else:

        st.info(
            "Explainability has not started yet. "
            "Generate Student Analysis again if needed."
        )

    st.divider()

    # ---------------------------------
    # STUDENT-FRIENDLY EXPLANATION
    # ---------------------------------

    report = load_explainability_report(
        current_student_id,
        loaded_semester
    )

    if report:

        show_student_friendly_explanations(report)

    else:

        st.warning(
            "Student-friendly explanation report not found. "
            "Please generate Student Analysis again."
        )

    st.divider()

    # ---------------------------------
    # TECHNICAL EXPLANATIONS
    # No outer expander here.
    # This avoids nested expander errors.
    # ---------------------------------

    st.subheader("📊 Technical SHAP & LIME Explanations")

    st.write(
        "Detailed graphs and feature contribution data "
        "for users who want to explore the technical side of AI."
    )

    show_dynamic_explanations(
        current_student_id,
        loaded_semester
    )


# =====================================================
# DOWNLOAD REPORT
# =====================================================

st.divider()

st.header("📥 Download Student Report")

download_report = {
    "student_id": current_student_id,
    "student_twin": twin,
    "recommendations": recommendations
}

report_json = json.dumps(
    download_report,
    indent=4,
    default=str
)

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "Download Student Report (JSON)",
        data=report_json,
        file_name=f"student_{current_student_id}_report.json",
        mime="application/json",
        use_container_width=True
    )

with col2:

    if recommendations:

        csv_data = pd.DataFrame(
            recommendations
        ).to_csv(index=False)

        st.download_button(
            "Download Recommendations (CSV)",
            data=csv_data,
            file_name=f"student_{current_student_id}_recommendations.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <p style="text-align:center;color:#829087;font-size:13px">
        AgentTwinEdu | AI Twins for Smarter Learning<br>
        Academic Performance • Placement • Risk • Behaviour
    </p>
    """,
    unsafe_allow_html=True
)
