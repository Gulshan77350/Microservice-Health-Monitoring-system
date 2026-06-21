"""
train_v2.py — strengthened training pipeline for microservice failure prediction.

Fixes applied vs. the original train.py:
  1. Realistic, overlapping data (see generate_realistic_data.py) instead of
     perfectly separable synthetic classes.
  2. Baseline comparison: Logistic Regression and Random Forest trained
     alongside XGBoost, same data/splits/metrics, so "why XGBoost" is an
     empirical finding instead of an assertion.
  3. Hyperparameter tuning via RandomizedSearchCV (faster than full grid,
     same idea) on the XGBoost model.
  4. TEMPORAL train/test split: train on the first N days, test on the
     last days. No shuffling across time. This matters because failure
     prediction is sequential -- a random split lets the model implicitly
     see "future" patterns that correlate with "past" labels.
  5. Precision-recall curve + threshold selection justified against a
     stated cost tradeoff (missed outage vs. alert fatigue), not round
     numbers picked by eye.
  6. SHAP values for per-prediction explainability, in addition to
     XGBoost's built-in (gain-based) feature importance.

Run:
    python train_v2.py
Outputs:
    failure_predictor_v2.pkl   - tuned XGBoost model
    model_meta_v2.json         - metrics, thresholds, comparison table
    pr_curve.png                - precision-recall curve with chosen threshold
    shap_summary.png            - SHAP feature importance plot
    confusion_matrices.png      - side-by-side baseline comparison
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve, classification_report,
)
from xgboost import XGBClassifier
import joblib

FEATURES = ["cpu", "memory", "latency", "requests", "error_rate"]
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Cost assumptions for threshold selection (state these explicitly -- this is
# what makes the threshold defensible in an interview instead of arbitrary).
#   - Missing a real failure (false negative) costs ~10x more than a false
#     alert (false positive): an outage means customer impact + incident
#     response; a false alert costs a few minutes of on-call attention.
# ---------------------------------------------------------------------------
COST_FALSE_NEGATIVE = 10.0
COST_FALSE_POSITIVE = 1.0


def load_data(path="final_dataset_v2.csv"):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def temporal_split(df, test_frac=0.2):
    """
    Split by TIME, not randomly. Train on the earliest (1 - test_frac) of
    the timeline, test on the most recent test_frac. This prevents the
    model from learning on data that is chronologically "after" some of
    its test points, which a random split would silently allow.
    """
    cutoff = df["timestamp"].quantile(1 - test_frac)
    train_df = df[df["timestamp"] < cutoff].reset_index(drop=True)
    test_df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    return train_df, test_df


def evaluate(name, y_true, y_pred, y_proba=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print("Confusion matrix [[TN FP][FN TP]]:")
    print(cm)
    return metrics, cm


def main():
    df = load_data()
    print(f"Loaded {len(df)} rows, {df['failure'].mean():.1%} failure rate")

    train_df, test_df = temporal_split(df, test_frac=0.2)
    print(
        f"\nTemporal split: train={len(train_df)} rows "
        f"({train_df['timestamp'].min()} -> {train_df['timestamp'].max()}), "
        f"test={len(test_df)} rows "
        f"({test_df['timestamp'].min()} -> {test_df['timestamp'].max()})"
    )

    X_train, y_train = train_df[FEATURES], train_df["failure"]
    X_test, y_test = test_df[FEATURES], test_df["failure"]
    print(f"\nTrain failure rate: {y_train.mean():.1%}")
    print(f"Test failure rate:  {y_test.mean():.1%}")

    results = {}

    # ------------------------------------------------------------------
    # Baseline 1: Logistic Regression (needs scaling)
    # ------------------------------------------------------------------
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    logreg.fit(X_train_scaled, y_train)
    pred = logreg.predict(X_test_scaled)
    metrics, cm = evaluate("Logistic Regression (baseline)", y_test, pred)
    results["logistic_regression"] = {"metrics": metrics, "confusion_matrix": cm.tolist()}

    # ------------------------------------------------------------------
    # Baseline 2: Random Forest
    # ------------------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    metrics, cm = evaluate("Random Forest (baseline)", y_test, pred)
    results["random_forest"] = {"metrics": metrics, "confusion_matrix": cm.tolist()}

    # ------------------------------------------------------------------
    # XGBoost with hyperparameter tuning (RandomizedSearchCV)
    # ------------------------------------------------------------------
    print("\nTuning XGBoost via RandomizedSearchCV (5-fold)...")
    param_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "min_child_weight": [1, 3, 5, 7],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "scale_pos_weight": [1, (y_train == 0).sum() / max((y_train == 1).sum(), 1)],
    }
    base_xgb = XGBClassifier(
        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        base_xgb, param_distributions=param_dist, n_iter=40,
        scoring="f1", cv=cv, random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    xgb_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV F1: {search.best_score_:.4f}")

    pred = xgb_model.predict(X_test)
    proba = xgb_model.predict_proba(X_test)[:, 1]
    metrics, cm = evaluate("XGBoost (tuned)", y_test, pred, proba)
    results["xgboost_tuned"] = {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "best_params": search.best_params_,
        "cv_f1": search.best_score_,
    }

    print("\nFull classification report (tuned XGBoost):")
    print(classification_report(y_test, pred, target_names=["healthy", "failure"]))

    # ------------------------------------------------------------------
    # Precision-Recall curve + cost-based threshold selection
    # ------------------------------------------------------------------
    precisions, recalls, thresholds = precision_recall_curve(y_test, proba)

    # Expected cost at each threshold = FN_rate * cost_fn + FP_rate * cost_fp
    # We approximate using counts directly at each threshold candidate.
    best_threshold, best_cost = 0.5, float("inf")
    for thr in thresholds:
        pred_t = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_t).ravel()
        cost = fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE
        if cost < best_cost:
            best_cost, best_threshold = cost, thr

    print(f"\nCost-optimal threshold: {best_threshold:.3f} (assuming FN costs "
          f"{COST_FALSE_NEGATIVE}x a FP)")
    pred_optimal = (proba >= best_threshold).astype(int)
    opt_metrics, opt_cm = evaluate(
        f"XGBoost @ cost-optimal threshold={best_threshold:.3f}", y_test, pred_optimal
    )
    results["xgboost_cost_optimal_threshold"] = {
        "threshold": float(best_threshold),
        "metrics": opt_metrics,
        "confusion_matrix": opt_cm.tolist(),
        "cost_assumption": f"FN={COST_FALSE_NEGATIVE}x cost of FP",
    }

    plt.figure(figsize=(7, 5))
    plt.plot(recalls, precisions, label="XGBoost (tuned)")
    plt.scatter(
        [opt_metrics["recall"]], [opt_metrics["precision"]],
        color="red", zorder=5, label=f"Cost-optimal threshold={best_threshold:.2f}"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (temporal test set)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("pr_curve.png", dpi=120)
    plt.close()
    print("Saved pr_curve.png")

    # ------------------------------------------------------------------
    # SHAP explainability
    # ------------------------------------------------------------------
    try:
        import shap
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test)
        plt.figure()
        shap.summary_plot(shap_values, X_test, show=False)
        plt.tight_layout()
        plt.savefig("shap_summary.png", dpi=120)
        plt.close()
        print("Saved shap_summary.png")

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_importance = dict(zip(FEATURES, mean_abs_shap.tolist()))
        results["shap_importance"] = shap_importance
        print("\nSHAP mean |importance| per feature:")
        for feat, val in sorted(shap_importance.items(), key=lambda x: -x[1]):
            print(f"  {feat:12s} {val:.4f}")
    except ImportError:
        print("shap not installed -- skipping SHAP analysis (pip install shap)")

    # ------------------------------------------------------------------
    # Side-by-side confusion matrices for the README
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, key) in zip(
        axes,
        [("Logistic Regression", "logistic_regression"),
         ("Random Forest", "random_forest"),
         ("XGBoost (tuned)", "xgboost_tuned")],
    ):
        cm_arr = np.array(results[key]["confusion_matrix"])
        ax.imshow(cm_arr, cmap="Blues")
        ax.set_title(f"{name}\nF1={results[key]['metrics']['f1']:.3f}")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm_arr[i, j], ha="center", va="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Healthy", "Pred Failure"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Healthy", "Actual Failure"])
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=120)
    plt.close()
    print("Saved confusion_matrices.png")

    # ------------------------------------------------------------------
    # Save model + metadata
    # ------------------------------------------------------------------
    joblib.dump(xgb_model, "failure_predictor_v2.pkl")

    meta = {
        "features": FEATURES,
        "split_method": "temporal (train on earliest 80% by time, test on most recent 20%)",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_failure_rate": float(y_train.mean()),
        "test_failure_rate": float(y_test.mean()),
        "model_comparison": results,
        "chosen_threshold": float(best_threshold),
        "threshold_justification": (
            f"Selected to minimize expected cost assuming a missed failure "
            f"(false negative) costs {COST_FALSE_NEGATIVE}x an unnecessary "
            f"alert (false positive), reflecting outage/incident-response "
            f"cost vs. on-call alert fatigue."
        ),
    }
    with open("model_meta_v2.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("\nSaved failure_predictor_v2.pkl + model_meta_v2.json")


if __name__ == "__main__":
    main()
