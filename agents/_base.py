"""Shared validation helpers for task-specific agents."""

class AgentInputError(ValueError):
    """Raised when an agent receives invalid input."""


def validate_student_record(student):
    if student is None or getattr(student, "empty", False):
        raise AgentInputError("A non-empty student record is required.")
    if not hasattr(student, "reindex"):
        raise AgentInputError("Student input must be a pandas Series or DataFrame.")


def run_predictor(predictor, student, *args):
    validate_student_record(student)
    if not callable(predictor):
        raise TypeError("A valid prediction function must be supplied.")
    return predictor(student, *args)
