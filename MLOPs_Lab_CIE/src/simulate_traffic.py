import requests
import pandas as pd

df = pd.read_csv("data/new_data.csv")
url = "http://127.0.0.1:9000/estimate"

# 30 normal (force valid range)
for i in range(30):
    row = df.iloc[i % len(df)].copy()

    row["constituency_population"] = min(max(row["constituency_population"], 50000), 500000)
    row["candidates_count"] = min(max(row["candidates_count"], 3), 15)

    payload = row.drop("voter_turnout_pct").to_dict()
    requests.post(url, json=payload)

# 20 drifted (VALID but shifted)
for i in range(20):
    row = df.iloc[i].copy()

    row["constituency_population"] = 450000  # high but valid
    row["candidates_count"] = 15             # max valid

    payload = row.drop("voter_turnout_pct").to_dict()
    requests.post(url, json=payload)

print("Traffic simulation completed")