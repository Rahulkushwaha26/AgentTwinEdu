"""Task-specific agents for the AgentTwinEdu pipeline."""

from .academic_agent import AcademicAgent
from .placement_agent import PlacementAgent
from .risk_agent import RiskAgent
from .behaviour_agent import BehaviourAgent
from .explainability_agent import ExplainabilityAgent
from .recommendation_agent import RecommendationAgent

__all__ = [
    "AcademicAgent", "PlacementAgent", "RiskAgent", "BehaviourAgent",
    "ExplainabilityAgent", "RecommendationAgent",
]
