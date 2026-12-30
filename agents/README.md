# AgentTwinEdu task-specific agents

This folder contains lightweight, task-specific Python agents integrated with the existing pipeline.

## Agents
- `AcademicAgent`: delegates future-SGPA prediction to the existing academic model function.
- `PlacementAgent`: delegates placement prediction to the existing placement model function.
- `RiskAgent`: delegates backlog-risk and high-risk classification to the existing risk model function.
- `BehaviourAgent`: delegates engagement prediction to the existing behaviour model function.
- `ExplainabilityAgent`: invokes the existing SHAP/LIME explanation engine.
- `RecommendationAgent`: invokes the existing personalized recommendation engine.

## Execution flow
`api/main.py`` -> Digital Twin generation -> predictive agents -> recommendation agent.
SHAP/LIME is started by the API background task through `ExplainabilityAgent`.

These are modular, task-specific software agents that coordinate existing ML models and services.
They are not independent LLM/autonomous agents; no LLM, external agent framework, or autonomous
planning loop has been added. The trained model files and datasets remain the source of predictions.

## Important
The uploaded source ZIP did not include `data/processed/train.csv`, `data/processed/test.csv`,
or the `models/` directory. Keep your existing local copies of those files in the project root.
