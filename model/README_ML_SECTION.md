## ML Model (v2 — Strengthened Methodology)

### What changed from v1

The original model hit 100% accuracy because the training data was collected
from two operationally disjoint states (a healthy baseline and a hard-coded
`/simulate_failure` mode), so the classes never overlapped in feature space —
`error_rate` alone perfectly separated them. That's a property of the data
collection method, not a property of a good model.

v2 replaces this with a synthetic generator (`generate_realistic_data.py`)
that produces **overlapping, noisy, time-correlated** telemetry: failure is
drawn as a Bernoulli outcome from a logistic function of the features plus
irreducible noise, so two services under near-identical load can have
different outcomes — the same way real incidents sometimes happen and
sometimes don't under similar conditions.

### Training data (v2)

| Property | Value |
|---|---|
| Total samples | 14,400 (10 days × 3 services × 480 points/day) |
| Failure rate | 18.1% |
| Features | cpu, memory, latency, requests, error_rate |
| Split method | **Temporal** — train on the earliest 8 days, test on the most recent 2 days (no shuffling across time, since failure prediction is sequential and a random split would let the model implicitly see "future" patterns) |

### Model comparison

Three models were trained on identical data/splits to make "why XGBoost"
an empirical finding rather than an assertion:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.777 | 0.454 | 0.824 | 0.585 |
| Random Forest | 0.795 | 0.478 | 0.784 | 0.594 |
| **XGBoost (tuned)** | 0.786 | 0.464 | 0.778 | 0.581 |

**Honest takeaway:** all three models land within ~0.01 F1 of each other.
This is itself a useful finding — it indicates the **signal ceiling** of this
5-feature set has been reached given the noise level in the data, rather than
any model architecture being meaningfully better. In practice this is a
common result with small, low-dimensional tabular feature sets, and it's a
more defensible conclusion than picking the model with the best-looking
single number.

XGBoost was tuned via `RandomizedSearchCV` (40 iterations, 5-fold CV,
optimizing F1) over `n_estimators`, `max_depth`, `learning_rate`,
`min_child_weight`, `subsample`, `colsample_bytree`, and `scale_pos_weight`.

### Precision-recall tradeoff and threshold selection

Rather than using a round-number threshold (0.5), the decision threshold was
chosen to minimize **expected cost**, under the explicit assumption that a
missed failure (false negative) costs 10x an unnecessary alert (false
positive) — reflecting outage/incident-response cost vs. on-call alert
fatigue:

![Precision-Recall Curve](pr_curve.png)

At the cost-optimal threshold (0.174), the model favors recall heavily
(92% of real failures caught) at the cost of more false alerts (precision
~0.35). This is the correct tradeoff *given the stated cost assumption* —
changing that assumption (e.g. if false alerts were more expensive, such as
paging someone at 3am) would shift the threshold higher. The point isn't
that this exact threshold is "right" — it's that it's now a defensible,
auditable choice instead of an arbitrary one.

### Explainability: SHAP vs. built-in feature importance

Built-in XGBoost feature importance is biased toward high-cardinality
features and only gives a single global ranking. SHAP values give
per-prediction, signed contributions — useful for the root-cause analysis
this system already does ("this alert fired because of cpu(+0.7) and
latency(+0.5)"):

![SHAP Summary](shap_summary.png)

Unlike v1 (where `error_rate` was 100% of feature importance because the
data made it a perfect single-feature separator), v2 shows a realistic,
distributed importance across `cpu`, `latency`, `memory`, and `error_rate`,
with `requests` contributing comparatively little — consistent with the way
the data-generating process was constructed, and consistent with intuition
(request *volume* alone shouldn't predict failure as directly as resource
saturation does).

### What this demonstrates

- Recognizing and fixing a data leakage / separability issue rather than
  reporting a misleadingly perfect number
- Empirical model comparison instead of asserting an architecture choice
- Time-aware validation for a sequential prediction problem
- Cost-aware threshold selection instead of defaulting to 0.5
- Per-prediction explainability (SHAP) layered on top of global importance
- Production drift monitoring, closing the loop between "predict failure"
  and "know when the predictor itself is no longer trustworthy"

### Drift monitoring (`/drift`)

A model trained once on historical data silently degrades when the live
input distribution shifts — new traffic patterns, a new service type, a
product launch that changes baseline load. The `/drift` endpoint implements
**Population Stability Index (PSI)**, a standard lightweight drift metric
(also used in credit risk / fraud models), comparing a rolling window of
the last 500 live `/predict` requests against the training distribution,
per feature:

```
GET /drift
{
  "overall_status": "stable",
  "max_psi": 0.04,
  "per_feature": {
    "cpu": {"psi": 0.037, "level": "stable", ...},
    ...
  }
}
```

PSI < 0.1 = stable, 0.1-0.25 = moderate shift worth investigating, > 0.25 =
significant shift, model likely needs retraining — these are the standard
industry thresholds for this metric. A minimum of 200 live samples is
required before PSI is computed per feature, to avoid small-sample noise
triggering false drift alarms.

### Reproduce

```bash
cd model
python generate_realistic_data.py   # writes final_dataset_v2.csv
python train_v2.py                  # writes failure_predictor_v2.pkl, model_meta_v2.json,
                                     # pr_curve.png, shap_summary.png, confusion_matrices.png
```
