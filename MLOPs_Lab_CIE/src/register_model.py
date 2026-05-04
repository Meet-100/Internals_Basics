import mlflow
from mlflow.tracking import MlflowClient
import json

# Set same experiment
mlflow.set_experiment("ballotcast-voter-turnout-pct")

# Get runs
runs = mlflow.search_runs(order_by=["metrics.mae ASC"])

# Check if runs exist
if runs.empty:
    raise Exception("No MLflow runs found. Run train.py first.")

best_run = runs.iloc[0]
run_id = best_run.run_id

# Register model
result = mlflow.register_model(
    f"runs:/{run_id}/RandomForest",
    "ballotcast-voter-turnout-pct-predictor"
)

output = {
    "registered_model_name": "ballotcast-voter-turnout-pct-predictor",
    "version": result.version,
    "run_id": run_id,
    "source_metric": "mae",
    "source_metric_value": best_run["metrics.mae"]
}

with open("results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 Done")