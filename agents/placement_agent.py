"""Agent wrapper for placement-readiness prediction."""
from ._base import run_predictor


class PlacementAgent:
    name = "placement"
    description = "Produces the placement model's raw readiness output."

    def run(self, student, predictor):
        return run_predictor(predictor, student)
