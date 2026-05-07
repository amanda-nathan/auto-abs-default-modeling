"""
Fairness analysis for the default prediction model.
Tests for disparate impact across geographic regions.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FEATURES_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "features.parquet"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FAIRNESS_PATH = Path(__file__).resolve().parent.parent / "models" / "fairness_report.json"


def load_model_and_data():
    df = pd.read_parquet(FEATURES_PATH)

    with open(MODELS_DIR / "logistic.pkl", "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]
    return df, model, scaler, features


def adverse_action_rate(y_prob, threshold=0.5):
    """Rate at which applicants would be denied (predicted default > threshold)."""
    return (y_prob >= threshold).mean()


def disparate_impact_ratio(rate_protected, rate_reference):
    """
    Disparate impact ratio. Values below 0.8 indicate potential discrimination
    under the four-fifths rule (EEOC guidelines applied to lending).
    """
    if rate_reference == 0:
        return float("inf")
    return rate_protected / rate_reference


def analyze_geographic_fairness(df, model, scaler, features):
    """Check if model scores vary unfairly by state."""
    X = df[features].values
    X_scaled = scaler.transform(X)
    df = df.copy()
    df["pred_prob"] = model.predict_proba(X_scaled)[:, 1]

    # Get states with enough data
    state_counts = df["obligorGeographicLocation"].value_counts()
    valid_states = state_counts[state_counts >= 100].index.tolist()
    df_valid = df[df["obligorGeographicLocation"].isin(valid_states)]

    # Per-state metrics
    state_metrics = []
    for state in valid_states:
        state_df = df_valid[df_valid["obligorGeographicLocation"] == state]
        actual_default_rate = state_df["default"].mean()
        mean_score = state_df["pred_prob"].mean()
        denial_rate = adverse_action_rate(state_df["pred_prob"])
        count = len(state_df)

        if len(state_df["default"].unique()) > 1:
            auc = roc_auc_score(state_df["default"], state_df["pred_prob"])
        else:
            auc = None

        state_metrics.append({
            "state": state,
            "count": count,
            "actual_default_rate": round(actual_default_rate, 4),
            "mean_predicted_prob": round(mean_score, 4),
            "denial_rate": round(denial_rate, 4),
            "auc": round(auc, 4) if auc else None,
        })

    state_df_results = pd.DataFrame(state_metrics).sort_values("denial_rate", ascending=False)

    # Four-fifths rule analysis
    overall_denial = adverse_action_rate(df_valid["pred_prob"])
    reference_rate = state_df_results["denial_rate"].median()

    disparate_states = []
    for _, row in state_df_results.iterrows():
        di_ratio = disparate_impact_ratio(row["denial_rate"], reference_rate)
        if di_ratio > 1.25 or di_ratio < 0.8:
            disparate_states.append({
                "state": row["state"],
                "denial_rate": row["denial_rate"],
                "di_ratio": round(di_ratio, 3),
                "flag": "high_denial" if di_ratio > 1.25 else "low_denial",
            })

    return state_df_results, disparate_states, overall_denial


def analyze_credit_tier_fairness(df, model, scaler, features):
    """Check model performance across credit tiers."""
    X = df[features].values
    X_scaled = scaler.transform(X)
    df = df.copy()
    df["pred_prob"] = model.predict_proba(X_scaled)[:, 1]

    tier_metrics = []
    for tier in df["fico_bin"].cat.categories:
        tier_df = df[df["fico_bin"] == tier]
        if len(tier_df) < 50:
            continue
        actual_rate = tier_df["default"].mean()
        pred_rate = tier_df["pred_prob"].mean()
        count = len(tier_df)

        if len(tier_df["default"].unique()) > 1:
            auc = roc_auc_score(tier_df["default"], tier_df["pred_prob"])
        else:
            auc = None

        tier_metrics.append({
            "tier": str(tier),
            "count": count,
            "actual_default_rate": round(actual_rate, 4),
            "mean_predicted_prob": round(pred_rate, 4),
            "calibration_gap": round(abs(actual_rate - pred_rate), 4),
            "auc": round(auc, 4) if auc else None,
        })

    return pd.DataFrame(tier_metrics)


def main():
    print("Loading model and data...")
    df, model, scaler, features = load_model_and_data()

    print("\nGeographic Fairness Analysis")
    print("-" * 50)
    state_results, disparate_states, overall_denial = analyze_geographic_fairness(
        df, model, scaler, features
    )

    print(f"Overall denial rate: {overall_denial:.4f}")
    print(f"\nTop 10 states by denial rate:")
    print(state_results.head(10).to_string(index=False))

    if disparate_states:
        print(f"\nStates flagged for disparate impact ({len(disparate_states)}):")
        for s in disparate_states[:10]:
            print(f"  {s['state']}: DI ratio = {s['di_ratio']} ({s['flag']})")
    else:
        print("\nNo states flagged for disparate impact.")

    print("\n\nCredit Tier Fairness Analysis")
    print("-" * 50)
    tier_results = analyze_credit_tier_fairness(df, model, scaler, features)
    print(tier_results.to_string(index=False))

    # Save report
    report = {
        "overall_denial_rate": round(overall_denial, 4),
        "state_metrics": state_results.to_dict(orient="records"),
        "disparate_impact_flags": disparate_states,
        "credit_tier_metrics": tier_results.to_dict(orient="records"),
    }
    with open(FAIRNESS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nFairness report saved to {FAIRNESS_PATH}")


if __name__ == "__main__":
    main()
