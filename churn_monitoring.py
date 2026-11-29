"""
Telco Customer Churn — model training and simulated monitoring pipeline.

This is the project's master file. It does, in order:

1. Load and clean the Telco Customer Churn data.
2. Split it 80/20 (stratified) into training and held-out test sets.
3. Train and compare four model configurations on the same split:
   Decision Tree baseline, default Random Forest, tuned Random Forest
   (5-fold CV on the training set only), and the tuned Random Forest
   with two engineered features.
4. Save the monitored model plus reference statistics for drift checks.
5. Simulate a production stream from the held-out customers:
   weeks 1-5  normal batches (the test set split into five)
   weeks 6-8  input drift  (higher monthly charges, more month-to-month)
   weeks 9-11 concept drift (synthetic relabeling the model never learned)
   week 12    concept drift scored by the original AND a retrained model
6. Log every prediction and a summary per batch, and raise flags for
   input drift, prediction drift and retraining.
7. Save the tables and figures used in the final report.

Usage (from the repository root):
    python churn_monitoring.py all      # everything above, from a clean log
    python churn_monitoring.py train    # steps 1-4 only
    python churn_monitoring.py reset    # clear the logs
    python churn_monitoring.py next     # log the next scheduled batch
    python churn_monitoring.py stream   # log every remaining batch
    python churn_monitoring.py figures  # rebuild report figures from the logs

The Streamlit dashboard (app.py) imports this module and calls the same
functions, so the command line and the dashboard always agree.

Note on the split: the project keeps the 80/20 split from the baseline.
The held-out 20% is used once for the model comparison and then again as
the simulated stream, so the stream is not a separate, never-seen
partition. The drift batches are synthetic modifications of these same
customers. Both points are stated as limitations in the report.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"

PREDICTION_LOG = LOG_DIR / "prediction_log.csv"
BATCH_SUMMARY_LOG = LOG_DIR / "batch_summary.csv"
MONITORED_MODEL = MODEL_DIR / "monitored_model.joblib"
RETRAINED_MODEL = MODEL_DIR / "retrained_model.joblib"
REFERENCE_FILE = MODEL_DIR / "reference_stats.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
THRESHOLD = 0.50              # probability at or above this = predicted churner
N_NORMAL_BATCHES = 5          # the test set split into five "weeks"
DRIFT_BATCH_SIZE = 282        # same size as the normal weeks
FIRST_WEEK = date(2026, 9, 7) # simulated date of week 1 (a Monday)

# Monitoring thresholds
RETRAIN_RECALL_DROP = 0.10    # flag when rolling recall < test recall - 0.10
ROLLING_WINDOW = 3            # batches pooled for the rolling recall
PSI_ALERT = 0.20              # population stability index alert level
SHARE_SHIFT_ALERT = 0.10      # 10-point shift in month-to-month share
PRED_RATE_SHIFT_ALERT = 0.10  # 10-point shift in predicted churn rate
RECENT_WEIGHT = 5             # weight on newly labeled batches when retraining

ADD_ON_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# Drift schedule. Input drift: monthly charge multiplier and the share of
# one- and two-year customers switched to month-to-month. Concept drift:
# share of eligible customers (one-year contract, monthly charges above the
# training median, did not churn) relabeled as churned.
SCHEDULE = (
    [{"batch": f"week_{i}", "type": "normal"} for i in range(1, N_NORMAL_BATCHES + 1)]
    + [
        {"batch": "week_6", "type": "input_drift", "charge_multiplier": 1.10, "switch_share": 0.15},
        {"batch": "week_7", "type": "input_drift", "charge_multiplier": 1.20, "switch_share": 0.30},
        {"batch": "week_8", "type": "input_drift", "charge_multiplier": 1.30, "switch_share": 0.45},
        {"batch": "week_9", "type": "concept_drift", "relabel_share": 1 / 3},
        {"batch": "week_10", "type": "concept_drift", "relabel_share": 2 / 3},
        {"batch": "week_11", "type": "concept_drift", "relabel_share": 1.0},
        {"batch": "week_12", "type": "concept_drift", "relabel_share": 1.0, "retrain_demo": True},
    ]
)


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and apply the cleaning steps described in the report."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. See README.md for where to download the dataset."
        )
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # The 11 blanks all belong to customers with zero tenure (not billed yet).
    blank = df["TotalCharges"].isna()
    assert (df.loc[blank, "tenure"] == 0).all()
    df.loc[blank, "TotalCharges"] = 0.0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """customerID is kept in df for logging but never used as a predictor."""
    return df.drop(columns=["Churn", "customerID"]), df["Churn"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Two features proposed in the project proposal."""
    X = X.copy()
    X["NumAddOns"] = (X[ADD_ON_COLUMNS] == "Yes").sum(axis=1)
    X["AvgChargePerMonth"] = np.where(
        X["tenure"] > 0, X["TotalCharges"] / X["tenure"].clip(lower=1), X["MonthlyCharges"]
    )
    return X


def split_data(df: pd.DataFrame):
    X, y = features_and_target(df)
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def build_pipeline(estimator, X: pd.DataFrame) -> Pipeline:
    """Imputer + one-hot encoder fitted on training data only, then the model."""
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", preprocessor), ("model", estimator)])


TUNING_GRID = {
    "model__class_weight": [None, "balanced"],
    "model__min_samples_leaf": [1, 5, 10, 20],
    "model__max_depth": [None, 10],
}


def tune_random_forest(X_train, y_train):
    """5-fold stratified CV on the training set only; selects by churn-class F1."""
    search = GridSearchCV(
        build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            X_train,
        ),
        TUNING_GRID,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    cv_table = pd.DataFrame(search.cv_results_)[
        ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    ].sort_values("rank_test_score")
    cv_table["params"] = cv_table["params"].apply(
        lambda p: ", ".join(f"{k.replace('model__', '')}={v}" for k, v in p.items())
    )
    cv_table = cv_table.rename(columns={
        "params": "Settings", "mean_test_score": "CV F1 (mean)",
        "std_test_score": "CV F1 (std)", "rank_test_score": "Rank",
    })
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return best, cv_table


def evaluate(y_true, probability, threshold: float = THRESHOLD) -> dict:
    predicted = (np.asarray(probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "Accuracy": accuracy_score(y_true, predicted),
        "Precision": precision_score(y_true, predicted, zero_division=0),
        "Recall": recall_score(y_true, predicted, zero_division=0),
        "F1": f1_score(y_true, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, probability) if both_classes else np.nan,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index using decile bins of the reference data."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def train(verbose: bool = True) -> dict:
    """Train, compare and save. Returns the comparison table and key objects."""
    for folder in (MODEL_DIR, RESULTS_DIR, FIGURE_DIR, LOG_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    best_params, cv_table = tune_random_forest(X_train, y_train)
    cv_table.to_csv(RESULTS_DIR / "rf_tuning_cv_results.csv", index=False)

    tuned = dict(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1, **best_params)
    configs = {
        "Decision Tree (baseline)": (DecisionTreeClassifier(random_state=RANDOM_STATE), False),
        "Random Forest (default)": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), False),
        "Random Forest (tuned)": (RandomForestClassifier(**tuned), False),
        "Random Forest (tuned + engineered features)": (RandomForestClassifier(**tuned), True),
    }

    rows, fitted = [], {}
    for name, (estimator, engineered) in configs.items():
        A_train = add_engineered_features(X_train) if engineered else X_train
        A_test = add_engineered_features(X_test) if engineered else X_test
        model = build_pipeline(estimator, A_train).fit(A_train, y_train)
        probability = model.predict_proba(A_test)[:, 1]
        rows.append({"Model": name, **evaluate(y_test, probability)})
        fitted[name] = model

    comparison = pd.DataFrame(rows).set_index("Model")
    comparison.round(4).to_csv(RESULTS_DIR / "model_comparison.csv")

    # Settings table (Table 1 in the report)
    settings = pd.DataFrame({
        name: {
            "Number of trees": getattr(m[-1], "n_estimators", 1),
            "Maximum depth": m[-1].max_depth,
            "Minimum samples per leaf": m[-1].min_samples_leaf,
            "Class weighting": m[-1].class_weight,
            "Features considered per split": m[-1].max_features or "All",
            "Engineered features": "Yes" if "engineered" in name else "No",
            "Fitted depth (deepest tree)": (
                m[-1].get_depth() if hasattr(m[-1], "get_depth")
                else max(t.get_depth() for t in m[-1].estimators_)
            ),
        }
        for name, m in fitted.items()
    })
    settings.to_csv(RESULTS_DIR / "model_settings.csv")

    # The tuned Random Forest (without engineered features) is the monitored model.
    monitored_name = "Random Forest (tuned)"
    monitored = fitted[monitored_name]
    joblib.dump(monitored, MONITORED_MODEL)

    # Feature importance of the monitored model, summed back to original columns
    encoder_names = monitored.named_steps["prep"].get_feature_names_out()
    importance = pd.Series(monitored[-1].feature_importances_, index=encoder_names)
    original = [n.split("__", 1)[1] for n in encoder_names]
    columns = X_train.columns.tolist()
    importance.index = [
        next(c for c in sorted(columns, key=len, reverse=True) if o == c or o.startswith(c + "_"))
        for o in original
    ]
    importance.groupby(level=0).sum().sort_values(ascending=False).rename("Importance") \
        .to_csv(RESULTS_DIR / "feature_importance.csv")

    # Fairness check: test-set metrics by group for the monitored model
    test_probability = monitored.predict_proba(X_test)[:, 1]
    fairness = []
    for column in ["gender", "SeniorCitizen", "Partner", "Dependents"]:
        for value, idx in X_test.groupby(column).groups.items():
            fairness.append({
                "Attribute": column, "Group": value, "Customers": len(idx),
                "Actual churn rate": y_test.loc[idx].mean(),
                "Predicted churn rate": (test_probability[X_test.index.get_indexer(idx)] >= THRESHOLD).mean(),
                **{k: v for k, v in evaluate(
                    y_test.loc[idx], test_probability[X_test.index.get_indexer(idx)]
                ).items() if k in ("Precision", "Recall", "F1")},
            })
    pd.DataFrame(fairness).round(4).to_csv(RESULTS_DIR / "fairness_by_group.csv", index=False)

    # Reference statistics for drift checks. Out-of-fold probabilities on the
    # training set stand in for "what the model normally predicts".
    oof_probability = cross_val_predict(
        build_pipeline(RandomForestClassifier(**tuned), X_train), X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        method="predict_proba",
    )[:, 1]
    reference = {
        "monitored_model": monitored_name,
        "best_params": {k: v for k, v in best_params.items()},
        "test_recall": comparison.loc[monitored_name, "Recall"],
        "test_f1": comparison.loc[monitored_name, "F1"],
        "retrain_recall_threshold": comparison.loc[monitored_name, "Recall"] - RETRAIN_RECALL_DROP,
        "train_mean_monthly_charges": X_train["MonthlyCharges"].mean(),
        "train_median_monthly_charges": X_train["MonthlyCharges"].median(),
        "train_mean_tenure": X_train["tenure"].mean(),
        "train_month_to_month_share": (X_train["Contract"] == "Month-to-month").mean(),
        "train_churn_rate": y_train.mean(),
        "reference_predicted_churn_rate": (oof_probability >= THRESHOLD).mean(),
        "reference_monthly_charges": X_train["MonthlyCharges"].round(2).tolist(),
        "reference_tenure": X_train["tenure"].tolist(),
        "reference_probability": np.round(oof_probability, 4).tolist(),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    REFERENCE_FILE.write_text(json.dumps(reference, default=float))

    if verbose:
        print("Best tuned Random Forest settings (5-fold CV on training set):", best_params)
        print("\nHeld-out test set (1,409 customers):")
        print(comparison[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].round(4).to_string())
        print(f"\nMonitored model: {monitored_name}")
        print(f"Retraining threshold (rolling recall): {reference['retrain_recall_threshold']:.3f}")
    return {"comparison": comparison, "settings": settings, "reference": reference}


def load_reference() -> dict:
    if not REFERENCE_FILE.exists() or not MONITORED_MODEL.exists():
        train()
    return json.loads(REFERENCE_FILE.read_text())


# ---------------------------------------------------------------------------
# 3. Simulated stream
# ---------------------------------------------------------------------------
def build_stream() -> dict[str, dict]:
    """Rebuild every scheduled batch deterministically (same seed, same batches)."""
    df = load_data()
    _, X_test, _, y_test = split_data(df)
    reference = load_reference()
    rng = np.random.default_rng(RANDOM_STATE)
    median_charge = reference["train_median_monthly_charges"]

    # Normal weeks: the test set split in order into five batches.
    normal_index = np.array_split(X_test.index.to_numpy(), N_NORMAL_BATCHES)

    # Drift weeks draw from the same held-out pool. Concept-drift weeks 9-12
    # use non-overlapping customers so the retrained model is never scored on
    # a customer it was retrained on.
    pool = X_test.index.to_numpy()
    concept_order = rng.permutation(pool)
    concept_index = [concept_order[i * DRIFT_BATCH_SIZE:(i + 1) * DRIFT_BATCH_SIZE] for i in range(4)]

    batches, concept_i = {}, 0
    for i, step in enumerate(SCHEDULE):
        if step["type"] == "normal":
            index = normal_index[i]
            X_b, y_b = X_test.loc[index].copy(), y_test.loc[index].copy()
            changed = pd.Series(False, index=index)
        elif step["type"] == "input_drift":
            index = rng.choice(pool, DRIFT_BATCH_SIZE, replace=False)
            X_b, y_b = X_test.loc[index].copy(), y_test.loc[index].copy()
            X_b["MonthlyCharges"] = (X_b["MonthlyCharges"] * step["charge_multiplier"]).round(2)
            longer = X_b.index[X_b["Contract"] != "Month-to-month"]
            switched = rng.choice(longer, int(round(len(longer) * step["switch_share"])), replace=False)
            X_b.loc[switched, "Contract"] = "Month-to-month"
            changed = pd.Series(X_b.index.isin(switched), index=X_b.index)
            # Outcomes are left unchanged: only the inputs drift.
        else:
            index = concept_index[concept_i]
            concept_i += 1
            X_b, y_b = X_test.loc[index].copy(), y_test.loc[index].copy()
            eligible = X_b.index[
                (X_b["Contract"] == "One year")
                & (X_b["MonthlyCharges"] > median_charge)
                & (y_b == 0)
            ]
            relabeled = rng.choice(eligible, int(round(len(eligible) * step["relabel_share"])), replace=False)
            y_b.loc[relabeled] = 1
            changed = pd.Series(X_b.index.isin(relabeled), index=X_b.index)
        batches[step["batch"]] = {
            **step,
            "X": X_b, "y": y_b, "changed": changed,
            "customerID": df.loc[X_b.index, "customerID"].to_numpy(),
            "week_of": FIRST_WEEK + timedelta(weeks=i),
        }
    return batches


# ---------------------------------------------------------------------------
# 4. Logging and monitoring
# ---------------------------------------------------------------------------
def reset_logs() -> None:
    for path in (PREDICTION_LOG, BATCH_SUMMARY_LOG, RETRAINED_MODEL):
        path.unlink(missing_ok=True)


def read_logs() -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(PREDICTION_LOG) if PREDICTION_LOG.exists() else pd.DataFrame()
    summary = pd.read_csv(BATCH_SUMMARY_LOG) if BATCH_SUMMARY_LOG.exists() else pd.DataFrame()
    return predictions, summary


def logged_batches() -> list[str]:
    _, summary = read_logs()
    if summary.empty:
        return []
    return summary.loc[summary["model_version"] == "original", "batch"].tolist()


def next_batch_name() -> str | None:
    done = set(logged_batches())
    return next((s["batch"] for s in SCHEDULE if s["batch"] not in done), None)


def _summarize(batch: dict, probability: np.ndarray, model_version: str,
               reference: dict, history: pd.DataFrame) -> dict:
    X_b, y_b = batch["X"], batch["y"]
    metrics = evaluate(y_b, probability)
    predicted_rate = float((probability >= THRESHOLD).mean())
    m2m_share = float((X_b["Contract"] == "Month-to-month").mean())

    # Rolling recall pools true positives and false negatives over the last
    # ROLLING_WINDOW batches for this model version, which is steadier than
    # averaging per-batch recall.
    past = history[history["model_version"] == model_version].tail(ROLLING_WINDOW - 1) \
        if not history.empty else pd.DataFrame()
    tp = metrics["TP"] + (past["tp"].sum() if not past.empty else 0)
    fn = metrics["FN"] + (past["fn"].sum() if not past.empty else 0)
    rolling_recall = tp / (tp + fn) if (tp + fn) else np.nan

    psi_charges = psi(reference["reference_monthly_charges"], X_b["MonthlyCharges"])
    psi_tenure = psi(reference["reference_tenure"], X_b["tenure"])
    psi_probability = psi(reference["reference_probability"], probability)

    input_flag = bool(
        max(psi_charges, psi_tenure) > PSI_ALERT
        or abs(m2m_share - reference["train_month_to_month_share"]) > SHARE_SHIFT_ALERT
    )
    prediction_flag = bool(
        abs(predicted_rate - reference["reference_predicted_churn_rate"]) > PRED_RATE_SHIFT_ALERT
        or psi_probability > PSI_ALERT
    )
    retrain_flag = bool(rolling_recall < reference["retrain_recall_threshold"])

    return {
        "batch": batch["batch"],
        "batch_type": batch["type"],
        "model_version": model_version,
        "week_of": batch["week_of"].isoformat(),
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "customers": len(X_b),
        "customers_altered": int(batch["changed"].sum()),
        "mean_monthly_charges": X_b["MonthlyCharges"].mean(),
        "mean_tenure": X_b["tenure"].mean(),
        "month_to_month_share": m2m_share,
        "predicted_churn_rate": predicted_rate,
        "mean_churn_probability": float(np.mean(probability)),
        "actual_churn_rate": float(y_b.mean()),
        **{k.lower().replace("-", "_"): v for k, v in metrics.items()},
        "rolling_recall": rolling_recall,
        "psi_monthly_charges": psi_charges,
        "psi_tenure": psi_tenure,
        "psi_churn_probability": psi_probability,
        "input_drift_flag": input_flag,
        "prediction_drift_flag": prediction_flag,
        "retrain_flag": retrain_flag,
    }


def _append(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def _score_and_log(batch: dict, model, model_version: str, reference: dict) -> dict:
    probability = model.predict_proba(batch["X"])[:, 1]
    _, history = read_logs()
    summary = _summarize(batch, probability, model_version, reference, history)
    _append(PREDICTION_LOG, pd.DataFrame({
        "customerID": batch["customerID"],
        "batch": batch["batch"],
        "batch_type": batch["type"],
        "model_version": model_version,
        "week_of": summary["week_of"],
        "predicted_churn": (probability >= THRESHOLD).astype(int),
        "churn_probability": probability.round(4),
        "actual_churn": batch["y"].to_numpy(),
        "altered_by_simulation": batch["changed"].to_numpy().astype(int),
    }))
    _append(BATCH_SUMMARY_LOG, pd.DataFrame([summary]))
    return summary


def retrain_model(batches: dict, recent_weight: float = RECENT_WEIGHT,
                  save: bool = True) -> Pipeline:
    """Refit the monitored model's settings on the training data plus the
    labeled concept-drift weeks that have already arrived (weeks 9-11).
    The new rows get a larger sample weight so the recent pattern is not
    drowned out by the 5,634 original training customers."""
    reference = load_reference()
    X_train, _, y_train, _ = split_data(load_data())
    arrived = [b for b in batches.values() if b["type"] == "concept_drift" and not b.get("retrain_demo")]
    X_new = pd.concat([X_train] + [b["X"] for b in arrived])
    y_new = pd.concat([y_train] + [b["y"] for b in arrived])
    weights = np.r_[np.ones(len(X_train)), np.full(len(X_new) - len(X_train), recent_weight)]
    model = build_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
                               **reference["best_params"]),
        X_new,
    ).fit(X_new, y_new, model__sample_weight=weights)
    if save:
        joblib.dump(model, RETRAINED_MODEL)
    return model


def retraining_weight_sensitivity(batches: dict | None = None) -> pd.DataFrame:
    """Week 12 results for several recent-data weights (reported for transparency,
    since the weight was chosen after seeing week 12)."""
    batches = batches or build_stream()
    week = next(b for b in batches.values() if b.get("retrain_demo"))
    original = joblib.load(MONITORED_MODEL)
    rows = [{"Model": "Original (no retraining)",
             **evaluate(week["y"], original.predict_proba(week["X"])[:, 1])}]
    for weight in (1, 3, 5, 10):
        model = retrain_model(batches, recent_weight=weight, save=False)
        rows.append({"Model": f"Retrained, recent weight {weight}",
                     **evaluate(week["y"], model.predict_proba(week["X"])[:, 1])})
    table = pd.DataFrame(rows).set_index("Model")
    table.round(4).to_csv(RESULTS_DIR / "retraining_weight_sensitivity.csv")
    return table


def log_next_batch(batches: dict | None = None) -> dict | None:
    """Log the next scheduled batch. Returns its summary, or None when done."""
    name = next_batch_name()
    if name is None:
        return None
    batches = batches or build_stream()
    reference = load_reference()
    model = joblib.load(MONITORED_MODEL)
    batch = batches[name]
    summary = _score_and_log(batch, model, "original", reference)
    if batch.get("retrain_demo"):
        retrained = retrain_model(batches)
        _score_and_log(batch, retrained, "retrained", reference)
    return summary


def stream_all() -> pd.DataFrame:
    batches = build_stream()
    while log_next_batch(batches) is not None:
        pass
    return read_logs()[1]


# ---------------------------------------------------------------------------
# 5. Report figures
# ---------------------------------------------------------------------------
def make_figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    reference = load_reference()
    _, summary = read_logs()
    comparison = pd.read_csv(RESULTS_DIR / "model_comparison.csv", index_col=0)

    ink, muted, grid = "#1f2328", "#6e7781", "#d0d7de"
    colors = {"normal": "#257de0", "input_drift": "#f47230", "concept_drift": "#00b894"}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid,
        "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#eaeef2", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight",
    })

    # Figure 1: model comparison
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    model_colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.2
    x = np.arange(len(metrics))
    for i, (name, row) in enumerate(comparison.iterrows()):
        bars = ax.bar(x + (i - 1.5) * width, row[metrics], width, label=name,
                      color=model_colors[i], edgecolor="white", linewidth=0.6)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                    f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=6.5, color=muted)
    # Proposal targets, drawn only over the metric they apply to
    for metric, target in (("F1", 0.60), ("ROC-AUC", 0.80)):
        i = metrics.index(metric)
        ax.hlines(target, i - 0.45, i + 0.45, color=ink, linestyle="--", linewidth=1.2, zorder=4)
        ax.text(i + 0.47, target, f"target\n{target:.2f}", fontsize=7, color=ink, va="center")
    ax.set_xticks(x, metrics)
    ax.set_xlim(-0.6, len(metrics) - 0.25)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score on held-out test set")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    fig.savefig(FIGURE_DIR / "fig1_model_comparison.png")
    plt.close(fig)

    if summary.empty:
        return
    original = summary[summary["model_version"] == "original"].reset_index(drop=True)
    labels = [b.replace("week_", "W") for b in original["batch"]]
    xs = np.arange(len(original))

    def shade(ax):
        for kind, color in colors.items():
            idx = xs[original["batch_type"] == kind]
            if len(idx):
                ax.axvspan(idx.min() - 0.5, idx.max() + 0.5, color=color, alpha=0.06, linewidth=0)
                ax.text((idx.min() + idx.max()) / 2, 1.02, kind.replace("_", " ").title(),
                        transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=color)
        ax.set_xticks(xs, labels)
        ax.set_xlim(-0.5, len(xs) - 0.5)

    # Figure 2: performance over time with retraining threshold
    fig, ax = plt.subplots(figsize=(8, 3.6))
    shade(ax)
    ax.plot(xs, original["recall"], marker="o", color="#257de0", label="Batch recall")
    ax.plot(xs, original["f1"], marker="s", color="#f47230", label="Batch F1")
    ax.plot(xs, original["rolling_recall"], color=ink, linewidth=2,
            label=f"Rolling recall ({ROLLING_WINDOW} batches)")
    ax.axhline(reference["retrain_recall_threshold"], color="#d0342c", linestyle="--", linewidth=1.2)
    ax.text(0, reference["retrain_recall_threshold"] - 0.035,
            f"Retraining threshold {reference['retrain_recall_threshold']:.3f}",
            fontsize=8, color="#d0342c")
    flagged = original.index[original["retrain_flag"]]
    ax.scatter(flagged, original.loc[flagged, "rolling_recall"], s=90, facecolors="none",
               edgecolors="#d0342c", linewidths=1.5, zorder=5, label="Retraining flag")
    retrained = summary[summary["model_version"] == "retrained"]
    if not retrained.empty:
        pos = xs[original["batch"] == retrained["batch"].iloc[0]][0]
        ax.scatter([pos], retrained["recall"], marker="*", s=160, color="#191919",
                   zorder=6, label="Retrained model recall")
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Churn-class score")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=2)
    fig.savefig(FIGURE_DIR / "fig2_performance_over_time.png")
    plt.close(fig)

    # Figure 3: input and prediction drift (label-free signals)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    panels = [
        ("mean_monthly_charges", reference["train_mean_monthly_charges"], "Mean monthly charges ($)"),
        ("month_to_month_share", reference["train_month_to_month_share"], "Month-to-month share"),
        ("predicted_churn_rate", reference["reference_predicted_churn_rate"], "Predicted churn rate"),
    ]
    for ax, (column, ref_value, title) in zip(axes, panels):
        shade(ax)
        ax.bar(xs, original[column], color=[colors[t] for t in original["batch_type"]], width=0.7)
        ax.axhline(ref_value, color=ink, linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=9, color=ink, pad=14)
        ax.tick_params(axis="x", labelsize=7)
    from matplotlib.ticker import PercentFormatter
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[2].yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.text(0.5, -0.02, "Dashed line = training reference. Bar color = batch type.",
             ha="center", fontsize=8, color=muted)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig3_input_and_prediction_drift.png")
    plt.close(fig)

    # Figure 4: feature importance
    importance = pd.read_csv(RESULTS_DIR / "feature_importance.csv", index_col=0)["Importance"].head(10)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(importance.index[::-1], importance.values[::-1], color="#257de0")
    ax.set_xlabel("Importance (mean decrease in impurity, summed per original column)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURE_DIR / "fig4_feature_importance.png")
    plt.close(fig)

    summary.round(4).to_csv(RESULTS_DIR / "monitoring_results.csv", index=False)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="all",
                        choices=["all", "train", "reset", "next", "stream", "figures"])
    command = parser.parse_args().command

    if command in ("all", "train"):
        train()
    if command in ("all", "reset"):
        reset_logs()
        print("Logs cleared.")
    if command == "next":
        summary = log_next_batch()
        print("All batches already logged." if summary is None else
              f"Logged {summary['batch']} ({summary['batch_type']}): recall {summary['recall']:.3f}, "
              f"rolling recall {summary['rolling_recall']:.3f}, retrain flag {summary['retrain_flag']}")
    if command in ("all", "stream"):
        summary = stream_all()
        columns = ["batch", "batch_type", "model_version", "customers_altered", "mean_monthly_charges",
                   "month_to_month_share", "predicted_churn_rate", "actual_churn_rate", "recall", "f1",
                   "rolling_recall", "input_drift_flag", "prediction_drift_flag", "retrain_flag"]
        print("\nMonitoring log:")
        print(summary[columns].round(3).to_string(index=False))
    if command in ("all", "figures"):
        if command == "all":
            print("\nWeek 12 retraining sensitivity:")
            print(retraining_weight_sensitivity()[["Precision", "Recall", "F1", "ROC-AUC"]].round(3).to_string())
        make_figures()
        print(f"\nFigures saved to {FIGURE_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
