"""
Scoring API for auto loan default prediction.
Serves the trained XGBoost model via FastAPI.
"""

import pickle
from pathlib import Path

import numpy as np
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

app = FastAPI(title="Auto Loan Default Scorer", version="1.0.0")


class LoanApplication(BaseModel):
    obligorCreditScore: float
    originalLoanAmount: float
    originalLoanTerm: float
    originalInterestRatePercentage: float
    reportingPeriodInterestRatePercentage: float
    vehicleValueAmount: float
    paymentToIncomePercentage: float
    remainingTermToMaturityNumber: float
    reportingPeriodBeginningLoanBalanceAmount: float
    reportingPeriodActualEndBalanceAmount: float
    ltv_ratio: float | None = None
    payment_burden: float | None = None
    balance_ratio: float | None = None
    payment_shortfall: float = 0.0
    underpaid: int = 0
    months_elapsed: float | None = None
    seasoning_pct: float | None = None
    rate_spread: float | None = None
    vehicle_age_at_orig: float = 0.0
    is_used_vehicle: int = 0
    has_coborrower: int = 0
    is_subvented: int = 0


class ScoringResponse(BaseModel):
    probability_of_default: float
    risk_tier: str
    score: int


def load_model():
    model = xgb.XGBClassifier()
    model.load_model(str(MODELS_DIR / "xgboost.json"))
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def compute_derived_features(loan: LoanApplication) -> dict:
    """Fill in derived features if not provided."""
    data = loan.model_dump()

    if data["ltv_ratio"] is None:
        data["ltv_ratio"] = data["originalLoanAmount"] / max(data["vehicleValueAmount"], 1)

    if data["payment_burden"] is None:
        scheduled = data["originalLoanAmount"] / max(data["originalLoanTerm"], 1)
        data["payment_burden"] = scheduled / max(data["originalLoanAmount"], 1)

    if data["balance_ratio"] is None:
        data["balance_ratio"] = data["reportingPeriodActualEndBalanceAmount"] / max(data["originalLoanAmount"], 1)

    if data["months_elapsed"] is None:
        data["months_elapsed"] = data["originalLoanTerm"] - data["remainingTermToMaturityNumber"]

    if data["seasoning_pct"] is None:
        data["seasoning_pct"] = data["months_elapsed"] / max(data["originalLoanTerm"], 1)

    if data["rate_spread"] is None:
        data["rate_spread"] = data["originalInterestRatePercentage"] - 0.06  # approximate median

    return data


def assign_risk_tier(prob):
    if prob < 0.05:
        return "low_risk"
    elif prob < 0.15:
        return "moderate_risk"
    elif prob < 0.30:
        return "high_risk"
    else:
        return "very_high_risk"


def probability_to_score(prob):
    """Convert probability to a 300-850 score (higher = better, like FICO)."""
    score = int(850 - (prob * 550))
    return max(300, min(850, score))


@app.on_event("startup")
def startup():
    app.state.model, app.state.scaler = load_model()


@app.post("/score", response_model=ScoringResponse)
def score_loan(loan: LoanApplication):
    data = compute_derived_features(loan)

    feature_order = [
        "obligorCreditScore", "originalLoanAmount", "originalLoanTerm",
        "originalInterestRatePercentage", "reportingPeriodInterestRatePercentage",
        "vehicleValueAmount", "paymentToIncomePercentage",
        "remainingTermToMaturityNumber", "reportingPeriodBeginningLoanBalanceAmount",
        "reportingPeriodActualEndBalanceAmount", "ltv_ratio", "payment_burden",
        "balance_ratio", "payment_shortfall", "underpaid", "months_elapsed",
        "seasoning_pct", "rate_spread", "vehicle_age_at_orig",
        "is_used_vehicle", "has_coborrower", "is_subvented",
    ]

    X = np.array([[data[f] for f in feature_order]])
    prob = app.state.model.predict_proba(X)[0][1]

    return ScoringResponse(
        probability_of_default=round(float(prob), 4),
        risk_tier=assign_risk_tier(prob),
        score=probability_to_score(prob),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
