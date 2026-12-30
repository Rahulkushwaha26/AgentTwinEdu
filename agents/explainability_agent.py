"""Agent wrapper for the existing SHAP/LIME explanation engine."""


class ExplainabilityAgent:
    name = "explainability"
    description = "Coordinates SHAP and LIME explanations for each prediction task."

    def run(self, student_id, semester=None):
        # Lazy import avoids loading SHAP/LIME until an explanation is requested.
        from explainability.dynamic_explainability import explain_student
        if student_id is None or str(student_id).strip() == "":
            raise ValueError("student_id is required for explainability.")
        return explain_student(str(student_id), semester)
