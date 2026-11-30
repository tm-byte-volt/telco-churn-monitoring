# Data

## Source

**Telco Customer Churn** — an IBM sample dataset of a fictional telecom company, published on Kaggle by BlastChar:
<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

The file `WA_Fn-UseC_-Telco-Customer-Churn.csv` is already included in this folder, so cloning the repository is enough to run the project. To download it again yourself:

1. Sign in to Kaggle and open the link above.
2. Select **Download** and unzip the archive.
3. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in this `data/` folder (path: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`).

The raw CSV is never modified. All cleaning happens in memory in `churn_monitoring.py` (`load_data`).

## Size and target

- 7,043 customers (one row each), 21 columns
- Target: `Churn` — 1,869 Yes (26.54%), 5,174 No (73.46%)

## Data dictionary

| Column | Type | Values | Notes / how it is used |
|---|---|---|---|
| `customerID` | text | unique ID, e.g. `7590-VHVEG` | **Not a model input.** Kept in the prediction log to trace each prediction. |
| `gender` | categorical | Female, Male | One-hot encoded. Also used in the fairness check. |
| `SeniorCitizen` | categorical | 0, 1 | Recoded to No/Yes so it is treated as a category. Used in the fairness check. |
| `Partner` | categorical | Yes, No | Has a partner. |
| `Dependents` | categorical | Yes, No | Has dependents. |
| `tenure` | numeric | 0–72 | Months with the company. Monitored for drift (PSI). |
| `PhoneService` | categorical | Yes, No | |
| `MultipleLines` | categorical | Yes, No, No phone service | |
| `InternetService` | categorical | DSL, Fiber optic, No | |
| `OnlineSecurity` | categorical | Yes, No, No internet service | Add-on service. |
| `OnlineBackup` | categorical | Yes, No, No internet service | Add-on service. |
| `DeviceProtection` | categorical | Yes, No, No internet service | Add-on service. |
| `TechSupport` | categorical | Yes, No, No internet service | Add-on service. |
| `StreamingTV` | categorical | Yes, No, No internet service | Add-on service. |
| `StreamingMovies` | categorical | Yes, No, No internet service | Add-on service. |
| `Contract` | categorical | Month-to-month, One year, Two year | Month-to-month share is monitored. Switched to month-to-month in the input-drift batches. |
| `PaperlessBilling` | categorical | Yes, No | |
| `PaymentMethod` | categorical | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | |
| `MonthlyCharges` | numeric | $18.25–$118.75 | Monitored for drift (PSI). Raised 10/20/30% in the input-drift batches. |
| `TotalCharges` | numeric (stored as text) | $0–$8,684.80 | Converted to numeric; 11 blanks (all tenure = 0) set to 0. |
| `Churn` | target | Yes, No | Mapped to 1/0. Relabeled for some customers in the concept-drift batches. |

### Engineered features (tested in one configuration only)

| Feature | Definition |
|---|---|
| `NumAddOns` | Count of the six add-on services set to "Yes" (0–6) |
| `AvgChargePerMonth` | `TotalCharges / tenure`; equals `MonthlyCharges` when tenure is 0 |
