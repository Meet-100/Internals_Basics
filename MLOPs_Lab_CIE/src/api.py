from fastapi import FastAPI
from pydantic import BaseModel, Field
import mlflow.sklearn
import json
from datetime import datetime

app = FastAPI()

model = mlflow.sklearn.load_model("models/best_model")

class InputData(BaseModel):
    constituency_population: int = Field(..., ge=50000, le=500000)
    candidates_count: int = Field(..., ge=3, le=15)
    literacy_rate: float = Field(..., ge=50, le=95)
    is_urban: int = Field(..., ge=0, le=1)

@app.get("/status")
def status():
    return {"alive": True, "service": "BallotCast voter_turnout_pct API"}

@app.post("/estimate")
def estimate(data: InputData):
    features = [[
        data.constituency_population,
        data.candidates_count,
        data.literacy_rate,
        data.is_urban
    ]]

    prediction = model.predict(features)[0]

    log_entry = {
        "timestamp": str(datetime.now()),
        "input": data.dict(),
        "prediction": float(prediction)
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(prediction)}