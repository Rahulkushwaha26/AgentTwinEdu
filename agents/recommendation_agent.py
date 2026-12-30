"""Agent wrapper for the existing personalized recommendation engine."""


class RecommendationAgent:
    name = "recommendation"
    description = "Creates prioritized actions from student attributes and the digital twin."

    def run(self, student, twin=None):
        # Lazy import keeps the rule engine reusable and avoids import cycles.
        from recommendations.recommendation_engine import generate_recommendations
        if student is None or getattr(student, "empty", False):
            raise ValueError("A non-empty student record is required.")
        return generate_recommendations(student, twin)
