# Live Customer Churn Model Monitoring Dashboard

**BUS 445 – Advanced Business Analytics · Group 5**
Humzah Syedzaidi, Sadat Tarique, Sam Biblow, Abel Maldonado

This project trains churn classifiers on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), then simulates the model running in production. New customers arrive in weekly batches. Every prediction is logged, input and prediction drift are tracked, and a Streamlit dashboard flags when the model should be retrained. Two kinds of drift are simulated to test the monitoring:

- **Input drift (weeks 6–8):** monthly charges rise 10/20/30%, and 15/30/45% of one- and two-year customers switch to month-to-month. Outcomes are unchanged.
- **Concept drift (weeks 9–12):** a new churn rule the model never learned. One-year-contract customers with above-median monthly charges who stayed are relabeled as churned (1/3, 2/3, then all of them).

After the retraining flag fires, the model is refit and both versions score week 12.

## Repository structure

```text
telco-churn-monitoring/
├── README.md                    # This file: overview, structure, how to run
├── requirements.txt             # Python dependencies (scikit-learn pinned)
├── .gitignore                   # Ignores caches, virtual envs and the retrained model
├── churn_monitoring.py          # MASTER FILE: cleaning, split, models, stream, logging, flags, figures
├── app.py                       # Streamlit monitoring dashboard
├── data/
│   ├── README.md                # Data source, download steps and data dictionary
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── logs/
│   ├── prediction_log.csv       # One row per scored customer per batch
│   ├── live_demo.ipynb          # Step-by-step live demo with charts
│   └── batch_summary.csv        # One row per batch: inputs, predictions, metrics, PSI, flags
├── results/
│   ├── model_comparison.csv     # Test-set metrics for all four configurations
│   ├── model_settings.csv       # Hyperparameters per configuration
│   ├── rf_tuning_cv_results.csv # 5-fold CV grid search results (training set only)
│   ├── monitoring_results.csv   # Copy of the batch summary used in the report
│   ├── retraining_weight_sensitivity.csv
│   ├── fairness_by_group.csv    # Monitored-model metrics by gender, senior status, partner, dependents
│   ├── feature_importance.csv
│   └── figures/                 # fig0–fig4 and the diagram script, used in the final report
├── models/
│   ├── monitored_model.joblib   # Tuned Random Forest used by the dashboard
│   └── reference_stats.json     # Training reference values for drift checks
└── notebooks/
    ├── baseline_model.ipynb     # Original Decision Tree vs Random Forest baseline (proposal stage)
    ├── prediction_logging.ipynb # First version of batch logging (superseded by churn_monitoring.py)
    └── live_demo.ipynb          # Step-by-step live demo with charts
```

## How to run

Requires Python 3.11 or newer.

```bash
git clone https://github.com/tm-byte-volt/telco-churn-monitoring.git
cd telco-churn-monitoring
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python churn_monitoring.py all     # train, reset logs, stream all 12 weeks, save results and figures (~2 min)
streamlit run app.py               # open the dashboard at http://localhost:8501
```

Other commands: `train`, `reset`, `next` (log one batch), `stream` (log the rest) and `figures`.

To open the notebooks, also run `pip install jupyter`.

**Live demo:** click **Reset logs** in the dashboard sidebar, then **Log next batch** once per week. The charts, status cards and flags update on each click without restarting the app.

## Hosted dashboard

The dashboard is deployed on Streamlit Community Cloud from this repository's `main` branch (entry point `app.py`). The hosted app shares one set of logs between all visitors, and the logs reset to the committed version whenever the app restarts. The live dashboard can be accessed here, but it may take time to wake back up depending on usage rates: [Streamlit Dashboard](https://telco-churn-monitor.streamlit.app/)

## Method summary

| Step | Choice |
|---|---|
| Cleaning | `TotalCharges` to numeric; 11 blanks (all tenure = 0) set to 0; `SeniorCitizen` recoded to No/Yes; `customerID` excluded from inputs |
| Split | Stratified 80/20 train/test, `random_state=42` (5,634 / 1,409 customers) |
| Preprocessing | Median imputer for numeric columns and one-hot encoder for categorical columns, fitted on training data inside a scikit-learn `Pipeline` |
| Models | Decision Tree baseline; Random Forest (200 trees) default; Random Forest tuned with 5-fold CV on the training set (class weighting, minimum leaf size, maximum depth; scored by F1); tuned Random Forest plus two engineered features |
| Monitored model | Tuned Random Forest (`class_weight="balanced"`, `min_samples_leaf=10`) |
| Stream | Weeks 1–5: the 1,409 test customers in five batches. Weeks 6–12: 282-customer synthetic drift batches drawn from the same held-out customers |
| Drift signals | PSI on monthly charges, tenure and churn probability; month-to-month share; predicted churn rate |
| Retraining flag | Pooled 3-batch rolling recall more than 10 points below the test recall |
| Retraining | Refit on training data plus labeled weeks 9–11, with the new rows weighted 5× |

## Results (held-out test set, 1,409 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree (baseline) | 0.716 | 0.466 | 0.481 | 0.474 | 0.641 |
| Random Forest (default) | 0.784 | 0.617 | 0.492 | 0.548 | 0.820 |
| **Random Forest (tuned)** | 0.755 | 0.526 | **0.794** | **0.633** | **0.845** |
| Random Forest (tuned + engineered features) | 0.760 | 0.532 | 0.791 | 0.637 | 0.843 |

The tuned Random Forest meets the proposal targets (F1 ≥ 0.60, ROC-AUC ≥ 0.80). Monitoring results:

- **Input drift** was flagged in weeks 6–8, with monthly-charge PSI between 0.84 and 1.47.
- **Retraining** was flagged at week 11, when rolling recall fell to 0.672, below the 0.694 threshold.
- **The retrained model** raised week-12 recall from 0.630 to 0.750.

The full tables are in `results/`.

## Limitations

- **The stream reuses the test set.** The project keeps the 80/20 split, so the held-out 20% is used for the model comparison and again as the simulated stream. It is not a separate partition the model has never been evaluated on.
- **The drift is synthetic.** Weeks 6–12 are modified copies of held-out customers. The concept-drift rule is invented to test the dashboard, not observed churn behavior.
- **Outcomes arrive instantly.** Real churn labels arrive weeks later. The input and prediction drift views are the signals available before then.
- **The recent-data weight (5×) was chosen after looking at week 12.** `results/retraining_weight_sensitivity.csv` reports weights 1, 3, 5 and 10 for transparency.
- **Results depend on the scikit-learn version.** Use the pinned 1.9.1. The baseline notebook in `notebooks/` was run on 1.8.0, so its stored outputs differ slightly from the master file.
- **Decision Trees and Random Forests do not learn automatically.** The model only changes when it is retrained.

## AI Tool Usage Disclosure

Claude (Anthropic) was used in the permitted capacities listed in the course AI policy. All code and text were reviewed, edited, and verified by the team, and all results come from the team's own runs.

| Area | How AI was used |
|---|---|
| Course concepts | Explained concepts such as one-hot encoding, random forests, and prediction logging, and helped interpret error messages. |
| Code | Assisted with scaffold code for batch scoring and prediction logging (`notebooks/prediction_logging.ipynb`), which the team ran, modified, and can explain. |
| Setup | Guidance on installing dependencies, running notebooks in VS Code, and using Git. |
| Final report | Reviewed drafts for accuracy, consistency with the code, and grammar, and assisted with draft wording. |
