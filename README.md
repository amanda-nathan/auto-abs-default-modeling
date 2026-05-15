# Auto Loan Default Prediction Using SEC EDGAR ABS-EE Data

> **Known issues (work in progress)**
>
> 1. **Target leakage.** The top feature (`underpaid`, 63% of XGBoost importance) is a near-restatement of the target. A borrower who is 60+ days delinquent has by definition missed payments. The 0.956 AUC reflects this leakage, not real predictive power. Fix: split features into origination-only (FICO, LTV, rate, vehicle) vs surveillance (payment behavior), and build two separate models for two separate use cases. Expect origination AUC in the 0.72-0.78 range, which is realistic for credit.
> 2. **Train/test split.** Same loan appears across multiple monthly filings. Random row-level split lets the model memorize borrowers. Fix: group by `assetNumber` using GroupShuffleSplit and validate out-of-time (train on earlier filings, test on later).
> 3. **Calibration.** AUC/KS/Gini are ranking metrics only. For pricing or expected loss, predicted probabilities need to be accurate, not just correctly ordered. Fix: add Brier score, reliability diagram, Platt scaling.
> 4. **Explainability.** Global feature importances are not enough for ECOA adverse action notices. Fix: add SHAP for per-loan reason codes.
> 5. **Fairness methodology.** State is a geographic proxy, not a protected class. Fix: use most-favored-group as reference (EEOC standard), note BISG for race imputation.
> 6. **Single issuer.** All 168K loans are from Ally. Model reflects Ally's underwriting funnel, not the broader market. Fix: add Ford, Toyota, Santander filings.

## TL;DR

Can we predict which auto loans will default using only publicly available data? This project pulls 168K real loan records from SEC filings (the same data Wall Street uses to price auto loan bonds), builds three ML models, and tests for geographic fairness. The current AUC numbers are inflated by target leakage (see above). The data pipeline and modeling framework are sound; the feature engineering needs the fixes listed above.

**[View the interactive analysis with maps](https://amanda-nathan.github.io/auto-abs-default-modeling/)** | [Static notebook](notebooks/analysis.ipynb)

## Results

| Model | AUC | KS Statistic | Gini |
|-------|-----|-------------|------|
| Logistic Regression | 0.875 | 0.590 | 0.750 |
| XGBoost | 0.922 | 0.694 | 0.844 |
| Neural Network | 0.956 | 0.802 | 0.912 |

![Model Comparison](figures/model_comparison.png)

## Data

168,643 loan records from three Ally Auto Receivables Trust ABS-EE filings (2024), acquired via the free SEC EDGAR EFTS API. Each record contains:

- Borrower attributes: credit score, payment-to-income ratio, co-borrower status
- Loan terms: amount, rate, term, LTV
- Vehicle details: make, model, year, new/used, type
- Performance: payment history, delinquency status, repossession, charge-off

![EDA](figures/eda_distributions.png)

## Project Map

```
auto-abs-default-modeling/
├── src/
│   ├── fetch_edgar.py     Pulls ABS-EE filings from SEC EDGAR, parses XML to parquet
│   ├── features.py        Target definition + 22 features (LTV, seasoning, shortfall, etc.)
│   ├── train.py           Trains logistic regression, XGBoost, neural net
│   ├── fairness.py        Disparate impact testing by state and credit tier
│   └── api.py             FastAPI scoring endpoint (POST /score)
├── notebooks/
│   └── analysis.ipynb     Full walkthrough with plots and math appendix
├── figures/               Charts rendered by the notebook
├── data/
│   ├── raw/               Downloaded XML from EDGAR (gitignored)
│   └── processed/         Parquet files (gitignored)
├── models/                Trained model artifacts (gitignored)
└── pyproject.toml         Dependencies managed by uv
```

## Default Definition

A loan is classified as in default if any of: 60+ days delinquent, repossessed, or charged off. This is the standard definition used in auto ABS credit analysis. The observed default rate is 6.2%.

## Key Features

Top predictive features by XGBoost importance:

1. **underpaid** (63%) - whether borrower paid less than scheduled
2. **payment_shortfall** (8%) - dollar amount of underpayment
3. **seasoning_pct** (3%) - loan maturity progress
4. **balance_ratio** (2%) - remaining principal as fraction of original
5. **obligorCreditScore** (2%) - borrower FICO score

![Feature Importance](figures/feature_importance.png)

## Fairness Analysis

Geographic disparate impact testing using the four-fifths rule flags 11 states. Mississippi and Nevada show the highest denial rate ratios; California and New Jersey the lowest.

![Fairness](figures/fairness_analysis.png)

## Quickstart

```bash
uv sync
uv run python src/fetch_edgar.py      # download data
uv run python src/features.py         # engineer features
OMP_NUM_THREADS=1 uv run python src/train.py  # train models
uv run python src/fairness.py         # run fairness analysis
```

Scoring API:
```bash
OMP_NUM_THREADS=1 uv run uvicorn api:app --app-dir src
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" \
  -d '{"obligorCreditScore": 720, "originalLoanAmount": 35000, ...}'
```

See [notebooks/analysis.ipynb](notebooks/analysis.ipynb) for the full walkthrough with visualizations and mathematical appendix.

## Tech Stack

Python 3.13, pandas, scikit-learn, XGBoost, PyTorch, FastAPI, lxml, matplotlib, seaborn
