import pandas as pd

# ----------------------
# Load Healthy Data
# ----------------------
healthy = pd.read_csv("healthy_metrics.csv")

# ----------------------
# Load Failure Data
# ----------------------
failure = pd.read_csv(
    "failure_metrics.csv",
    header=None
)

failure.columns = [
    "timestamp",
    "service",
    "cpu",
    "memory",
    "latency",
    "requests",
    "error_rate"
]

# ----------------------
# Add Labels
# ----------------------
healthy["failure"] = 0

failure["failure"] = 1

# ----------------------
# Merge
# ----------------------
final_df = pd.concat(
    [healthy, failure],
    ignore_index=True
)

# ----------------------
# Shuffle
# ----------------------
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ----------------------
# Save
# ----------------------
final_df.to_csv(
    "final_dataset.csv",
    index=False
)

print("\nDataset Created Successfully\n")

print(final_df["failure"].value_counts())

print("\nShape:")
print(final_df.shape)