#!/bin/bash
# Run AgentTwinEdu with one command: bash run.sh
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt

# Train only the models that are missing
[ -f models/performance_ensemble.pkl ] || python training/train_performance.py
[ -f models/behaviour_pipeline.joblib ] || python training/train_behaviour.py
[ -f models/backlog_risk_pipeline.joblib ] && [ -f models/high_risk_flag_pipeline.joblib ] || python training/train_risk.py
[ -f models/placement_pipeline.joblib ] || python training/train_placement.py

# Start the backend in the background, then the dashboard
python -m uvicorn api.main:app &
BACKEND=$!
trap 'kill $BACKEND' EXIT
python -m streamlit run dashboard/app.py
