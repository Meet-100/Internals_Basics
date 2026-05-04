import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import json
import os

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("voter_turnout_pct", axis=1)
y = df["voter_turnout_pct"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MLflow setup
mlflow.set_experiment("ballotcast-voter-turnout-pct")

results = []

def evaluate(model, name):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    with mlflow.start_run():
        mlflow.log_params(model.get_params())
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.set_tag("domain", "elections___polling")
        mlflow.sklearn.log_model(model, name)

    return {"name": name, "mae": mae, "rmse": rmse}, model

# Train models
svr_result, svr_model = evaluate(SVR(), "SVR")
rf_result, rf_model = evaluate(RandomForestRegressor(random_state=42), "RandomForest")

results.append(svr_result)
results.append(rf_result)

# Select best model
best = min(results, key=lambda x: x["mae"])

best_model = rf_model if best["name"] == "RandomForest" else svr_model

# Save best model
os.makedirs("models", exist_ok=True)
mlflow.sklearn.save_model(best_model, "models/best_model")

# Save JSON
output = {
    "experiment_name": "ballotcast-voter-turnout-pct",
    "models": results,
    "best_model": best["name"],
    "best_metric_name": "mae",
    "best_metric_value": best["mae"]
}

os.makedirs("results", exist_ok=True)
with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 1 Done")