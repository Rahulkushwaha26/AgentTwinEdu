"""Agent wrapper for learning-engagement classification."""
from ._base import run_predictor


class BehaviourAgent:
    name = "learning_behaviour"
    description = "Predicts the student's engagement category."

    def run(self, student, predictor):
        return run_predictor(predictor, student)
