import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier
import joblib


# =========================
# Load Dataset
# =========================

df = pd.read_csv("final_dataset.csv")

# =========================
# Convert Columns To Numeric
# =========================

numeric_columns = [
    "cpu",
    "memory",
    "latency",
    "requests",
    "error_rate"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Remove invalid rows
df = df.dropna()

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# =========================
# Verify Data Types
# =========================

print("\nColumn Types:")
print(df.dtypes)

# =========================
# Verify Failure Labels
# =========================

print("\nFailure Distribution:")
print(df["failure"].value_counts())

# =========================
# Create Features (X)
# =========================

X = df[
    [
        "cpu",
        "memory",
        "latency",
        "requests",
        "error_rate"
    ]
]

print("\nFeatures Preview:")
print(X.head())

# =========================
# Create Target (y)
# =========================

y = df["failure"]

print("\nTarget Preview:")
print(y.head())

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Verify Split
# =========================

print("\nTrain-Test Split Successful")

print("\nX_train Shape:")
print(X_train.shape)

print("\nX_test Shape:")
print(X_test.shape)

print("\nTraining Label Distribution:")
print(y_train.value_counts())

print("\nTesting Label Distribution:")
print(y_test.value_counts())

# =========================
# Train XGBoost Model
# =========================

print("\nTraining model...")

model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Training completed")

# =========================
# Evaluate Model
# =========================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nModel Accuracy:")
print(f"{accuracy:.4f}")

joblib.dump(
    model,
    "failure_predictor.pkl"
)

print("\nModel saved successfully")

# =========================
# Save Labeled Dataset
# =========================

df.to_csv(
    "labeled_data.csv",
    index=False
)

print("\nlabeled_data.csv created successfully")