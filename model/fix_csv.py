import pandas as pd

df = pd.read_csv(
    "metrics.csv",
    header=None
)

df.columns = [
    "timestamp",
    "service",
    "cpu",
    "memory",
    "latency",
    "requests",
    "error_rate"
]

df.to_csv(
    "metrics_fixed.csv",
    index=False
)

print("CSV fixed successfully.")
print(df.head())