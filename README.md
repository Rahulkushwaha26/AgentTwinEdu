# AgentTwinEdu

**A Multi-Agent Educational Digital Twin Framework**

AgentTwinEdu brings a student's academic, learning-behaviour and skill data into one profile (a "digital twin"). Machine-learning agents use it to make predictions, explain them and suggest actions for faculty.

## Agents

| Agent | Predicts |
|---|---|
| Academic Performance | Next-semester SGPA |
| Behaviour / Engagement | Low, Medium or High engagement |
| Academic Risk | Backlog risk and high-risk flag |
| Placement Readiness | Placement probability |

Explainability (SHAP, LIME) and rule-based recommendations work on top of these predictions.

## Workflow

```
Data -> Preprocessing -> Student Digital Twin -> Predictive Agents
     -> Explainability -> Recommendations -> API -> Dashboard
```

## Dataset

Synthetic data: 10,000 students x 4 semesters (40,000 records, 43 attributes). No real student data is used.

## Results

Test set of 2,000 students not seen in training. Each agent is a Random Forest + XGBoost ensemble.

| Task | Result |
|---|---|
| Next-semester SGPA | MAE 0.225, R² 0.733 |
| Engagement level | Accuracy 88.7%, ROC-AUC 0.952 |
| Backlog risk | Accuracy 76.3%, ROC-AUC 0.870 |
| High-risk flag | Accuracy 91.2%, ROC-AUC 0.924 |
| Placement probability | MAE 0.024, R² 0.967 |

### Limitations

- The data is synthetic, so results are not validated on a real institution.
- Smaller classes are predicted less reliably. Only 52% of high-risk records are detected.
- The high placement R² reflects how the synthetic target was built. Against actual placement status, ROC-AUC is only 0.64.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, LIME, FastAPI, Streamlit

## Project structure

```
agents/            Prediction, explainability and recommendation agents
api/               FastAPI backend
dashboard/         Streamlit dashboard
data/              Datasets
digital_twin/      Student Digital Twin
evaluation/        Model evaluation and results
explainability/    SHAP and LIME explanations
preprocessing/     Cleaning, feature engineering, train/test split
recommendations/   Recommendation engine
training/          Model training scripts
```

## Getting started

```bash
git clone https://github.com/Rahulkushwaha26/AgentTwinEdu.git
cd AgentTwinEdu
pip install -r requirements.txt
```

Trained models are not included because of their size. Train them first:

```bash
python training/train_performance.py
python training/train_behaviour.py
python training/train_risk.py
python training/train_placement.py
```

Then start the API and the dashboard in separate terminals:

```bash
uvicorn api.main:app --reload
streamlit run dashboard/app.py
```

## Team

M.Tech (AI & DS), Jaypee Institute of Information Technology, Noida

- Vasu Goyal
- Akshat Sharma
- Rahul Kushwaha

**Supervisor:** Dr. Kavita Pandey
