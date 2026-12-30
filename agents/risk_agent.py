"""Agent wrapper for backlog and academic-risk classification."""
from ._base import run_predictor


class RiskAgent:
    name = "academic_risk"
    description = "Runs the configured backlog-risk or high-risk classifier."

    def run(self, student, predictor, model_filename):
        return run_predictor(predictor, student, model_filename)
