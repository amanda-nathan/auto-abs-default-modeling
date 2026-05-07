"""
Feature engineering for auto loan default prediction.
Transforms raw ABS-EE loan data into model-ready features.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_PARQUET = Path(__file__).resolve().parent.parent / "data" / "processed" / "ally_auto_loans.parquet"
FEATURES_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "features.parquet"


def load_raw():
    df = pd.read_parquet(RAW_PARQUET)
    return df


def engineer_target(df):
    """
    Define default: loan is 60+ days delinquent, repossessed, or charged off.
    This is the standard definition used in auto ABS credit analysis.
    """
    df["is_delinquent_60plus"] = df["currentDelinquencyStatus"].fillna(0) >= 2
    df["is_repossessed"] = df["repossessedIndicator"].str.lower() == "true"
    df["is_chargedoff"] = df["chargedoffPrincipalAmount"].fillna(0) > 0

    df["default"] = (
        df["is_delinquent_60plus"] | df["is_repossessed"] | df["is_chargedoff"]
    ).astype(int)

    return df


def engineer_features(df):
    """Build predictive features from raw loan attributes."""

    # Loan-to-value ratio
    df["ltv_ratio"] = df["originalLoanAmount"] / df["vehicleValueAmount"].replace(0, np.nan)

    # Payment burden
    df["payment_burden"] = df["reportingPeriodScheduledPaymentAmount"] / df["originalLoanAmount"].replace(0, np.nan)

    # Remaining balance ratio (how much principal remains)
    df["balance_ratio"] = (
        df["reportingPeriodActualEndBalanceAmount"] / df["originalLoanAmount"].replace(0, np.nan)
    )

    # Payment shortfall (did borrower pay less than scheduled)
    df["payment_shortfall"] = (
        df["reportingPeriodScheduledPaymentAmount"] - df["totalActualAmountPaid"]
    ).clip(lower=0)

    df["underpaid"] = (df["totalActualAmountPaid"] < df["reportingPeriodScheduledPaymentAmount"]).astype(int)

    # Loan seasoning (original term - remaining term = months elapsed)
    df["months_elapsed"] = df["originalLoanTerm"] - df["remainingTermToMaturityNumber"]
    df["seasoning_pct"] = df["months_elapsed"] / df["originalLoanTerm"].replace(0, np.nan)

    # Interest rate spread (current rate - a baseline proxy)
    median_rate = df["originalInterestRatePercentage"].median()
    df["rate_spread"] = df["originalInterestRatePercentage"] - median_rate

    # Vehicle age at origination (model year vs origination)
    # originationDate is MM/YYYY format
    df["origination_year"] = df["originationDate"].str.extract(r"(\d{4})").astype(float)
    df["vehicle_age_at_orig"] = df["origination_year"] - df["vehicleModelYear"].astype(float)

    # New vs Used binary
    df["is_used_vehicle"] = (df["vehicleNewUsedCode"] == "2").astype(int)

    # Vehicle type dummies
    vehicle_type_map = {"1": "car", "2": "truck", "3": "suv", "4": "motorcycle"}
    df["vehicle_type_label"] = df["vehicleTypeCode"].map(vehicle_type_map).fillna("other")

    # Co-borrower indicator
    df["has_coborrower"] = (df["coObligorIndicator"].str.lower() == "true").astype(int)

    # Subvented (subsidized rate)
    df["is_subvented"] = (df["subvented"] != "0").astype(int)

    # Credit score bins
    df["fico_bin"] = pd.cut(
        df["obligorCreditScore"],
        bins=[0, 580, 620, 660, 700, 740, 780, 900],
        labels=["deep_sub", "subprime", "near_prime", "prime_minus", "prime", "prime_plus", "super_prime"],
    )

    return df


def select_model_features(df):
    """Select final feature set and handle missing values."""
    feature_cols = [
        "obligorCreditScore",
        "originalLoanAmount",
        "originalLoanTerm",
        "originalInterestRatePercentage",
        "reportingPeriodInterestRatePercentage",
        "vehicleValueAmount",
        "paymentToIncomePercentage",
        "remainingTermToMaturityNumber",
        "reportingPeriodBeginningLoanBalanceAmount",
        "reportingPeriodActualEndBalanceAmount",
        "ltv_ratio",
        "payment_burden",
        "balance_ratio",
        "payment_shortfall",
        "underpaid",
        "months_elapsed",
        "seasoning_pct",
        "rate_spread",
        "vehicle_age_at_orig",
        "is_used_vehicle",
        "has_coborrower",
        "is_subvented",
    ]
    target_col = "default"
    meta_cols = ["assetNumber", "filing_date", "period_ending", "obligorGeographicLocation", "fico_bin"]

    out = df[meta_cols + feature_cols + [target_col]].copy()

    # Drop rows where target or critical features are missing
    out = out.dropna(subset=[target_col, "obligorCreditScore", "originalLoanAmount"])

    # Fill remaining NaN with median for numeric features
    for col in feature_cols:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())

    return out, feature_cols, target_col


def main():
    print("Loading raw data...")
    df = load_raw()
    print(f"Raw records: {len(df):,}")

    print("Engineering target variable...")
    df = engineer_target(df)
    print(f"Default rate: {df['default'].mean():.4f} ({df['default'].sum():,} defaults)")

    print("Engineering features...")
    df = engineer_features(df)

    print("Selecting model features...")
    model_df, feature_cols, target_col = select_model_features(df)
    print(f"Final dataset: {model_df.shape[0]:,} rows x {model_df.shape[1]} cols")
    print(f"Features: {len(feature_cols)}")
    print(f"Default rate in final set: {model_df[target_col].mean():.4f}")

    model_df.to_parquet(FEATURES_PATH, index=False)
    print(f"Saved to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
