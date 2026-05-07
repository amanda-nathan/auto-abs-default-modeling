"""
Train default prediction models: Logistic Regression, XGBoost, Neural Network.
Evaluate with credit-scoring metrics (AUC, KS, Gini).
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
import xgboost as xgb
import torch
import torch.nn as nn

from features import select_model_features, load_raw, engineer_target, engineer_features

FEATURES_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "features.parquet"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_PATH = Path(__file__).resolve().parent.parent / "models" / "results.json"


def load_data():
    if FEATURES_PATH.exists():
        df = pd.read_parquet(FEATURES_PATH)
        from features import select_model_features as _sel
        # Re-derive feature cols
        feature_cols = [
            "obligorCreditScore", "originalLoanAmount", "originalLoanTerm",
            "originalInterestRatePercentage", "reportingPeriodInterestRatePercentage",
            "vehicleValueAmount", "paymentToIncomePercentage",
            "remainingTermToMaturityNumber", "reportingPeriodBeginningLoanBalanceAmount",
            "reportingPeriodActualEndBalanceAmount", "ltv_ratio", "payment_burden",
            "balance_ratio", "payment_shortfall", "underpaid", "months_elapsed",
            "seasoning_pct", "rate_spread", "vehicle_age_at_orig",
            "is_used_vehicle", "has_coborrower", "is_subvented",
        ]
        target_col = "default"
        return df, feature_cols, target_col
    else:
        df = load_raw()
        df = engineer_target(df)
        df = engineer_features(df)
        df, feature_cols, target_col = select_model_features(df)
        return df, feature_cols, target_col


def ks_statistic(y_true, y_prob):
    """Kolmogorov-Smirnov statistic: max separation between cumulative distributions."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return max(tpr - fpr)


def gini_coefficient(y_true, y_prob):
    """Gini = 2 * AUC - 1"""
    auc = roc_auc_score(y_true, y_prob)
    return 2 * auc - 1


def evaluate(y_true, y_prob, model_name):
    auc = roc_auc_score(y_true, y_prob)
    ks = ks_statistic(y_true, y_prob)
    gini = gini_coefficient(y_true, y_prob)
    print(f"\n{model_name}")
    print(f"  AUC:  {auc:.4f}")
    print(f"  KS:   {ks:.4f}")
    print(f"  Gini: {gini:.4f}")
    return {"model": model_name, "auc": auc, "ks": ks, "gini": gini}


def train_logistic(X_train, X_test, y_train, y_test, scaler):
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train_s, y_train)

    y_prob = model.predict_proba(X_test_s)[:, 1]
    results = evaluate(y_test, y_prob, "Logistic Regression")

    return model, results


def train_xgboost(X_train, X_test, y_train, y_test):
    scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="auc",
        random_state=42,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_test)[:, 1]
    results = evaluate(y_test, y_prob, "XGBoost")

    return model, results


class DefaultNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_neural_net(X_train, X_test, y_train, y_test, scaler):
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    pos_weight = torch.tensor([float((y_train == 0).sum() / max((y_train == 1).sum(), 1))])

    X_train_t = torch.FloatTensor(np.array(X_train_s, dtype=np.float32))
    y_train_t = torch.FloatTensor(np.array(y_train.values, dtype=np.float32)).unsqueeze(1)
    X_test_t = torch.FloatTensor(np.array(X_test_s, dtype=np.float32))

    model = DefaultNet(X_train_s.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    batch_size = 2048
    n_samples = X_train_t.shape[0]

    model.train()
    for epoch in range(30):
        # Shuffle indices manually to avoid DataLoader deadlock on macOS
        perm = torch.randperm(n_samples)
        total_loss = 0
        n_batches = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            X_batch = X_train_t[idx]
            y_batch = y_train_t[idx]
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/30, Loss: {total_loss/n_batches:.4f}")

    model.eval()
    with torch.no_grad():
        y_logits = model(X_test_t).squeeze()
        y_prob = torch.sigmoid(y_logits).numpy()

    results = evaluate(y_test, y_prob, "Neural Network")
    return model, results


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading features...")
    df, feature_cols, target_col = load_data()
    print(f"Dataset: {len(df):,} rows, {len(feature_cols)} features")
    print(f"Default rate: {df[target_col].mean():.4f}")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    scaler = StandardScaler()
    scaler.fit(X_train)

    # Train all three models
    lr_model, lr_results = train_logistic(X_train, X_test, y_train, y_test, scaler)
    xgb_model, xgb_results = train_xgboost(X_train, X_test, y_train, y_test)

    # Reset thread state to avoid OpenMP deadlock between XGBoost and PyTorch
    torch.set_num_threads(1)
    nn_model, nn_results = train_neural_net(X_train, X_test, y_train, y_test, scaler)

    # Save models
    with open(MODELS_DIR / "logistic.pkl", "wb") as f:
        pickle.dump({"model": lr_model, "scaler": scaler, "features": feature_cols}, f)

    xgb_model.save_model(str(MODELS_DIR / "xgboost.json"))

    torch.save({
        "model_state": nn_model.state_dict(),
        "input_dim": len(feature_cols),
        "features": feature_cols,
    }, MODELS_DIR / "neural_net.pt")

    # Save scaler separately for API use
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save results
    all_results = [lr_results, xgb_results, nn_results]
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nModels saved to {MODELS_DIR}")
    print(f"Results saved to {RESULTS_PATH}")

    # Feature importance from XGBoost
    print("\nTop 10 features (XGBoost importance):")
    importance = dict(zip(feature_cols, xgb_model.feature_importances_))
    for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {feat}: {imp:.4f}")


if __name__ == "__main__":
    main()
