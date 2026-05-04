import pandas as pd
import json

train = pd.read_csv("data/training_data.csv")

logs = []
with open("logs/predictions.jsonl") as f:
    for line in f:
        logs.append(json.loads(line))

live_df = pd.DataFrame([x["input"] for x in logs])

alerts = []

def check(feature, threshold):
    train_mean = train[feature].mean()
    live_mean = live_df[feature].mean()
    shift = abs(live_mean - train_mean)

    status = "ALERT" if shift > threshold else "OK"

    return {
        "feature": feature,
        "train_mean": train_mean,
        "live_mean": live_mean,
        "shift": shift,
        "threshold": threshold,
        "status": status
    }

alerts.append(check("constituency_population", 123340.91))
alerts.append(check("candidates_count", 3.27))

output = {
    "total_predictions": len(logs),
    "mean_prediction": float(pd.Series([x["prediction"] for x in logs]).mean()),
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

with open("results/step3_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 3 Done")