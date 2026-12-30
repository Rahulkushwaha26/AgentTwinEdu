"""Agent wrapper for future-SGPA prediction."""
from ._base import run_predictor


class AcademicAgent:
    name = "academic_performance"
    description = "Predicts future academic performance using the trained ensemble."

    def run(self, student, predictor):
        return run_predictor(predictor, student)
