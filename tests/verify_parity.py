"""Verify exact prediction parity between tuned_churn_model.joblib and api/_predictor.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
from _predictor import predict_churn  # noqa: E402


def main() -> None:
    model = joblib.load(ROOT / "tuned_churn_model.joblib")
    df = pd.read_csv(ROOT / "test_predictions_and_errors.csv")
    feature_cols = [
        "age",
        "income",
        "tenure_years",
        "monthly_spend",
        "support_calls",
        "gender",
        "plan",
        "contract",
    ]
    sk_probs = model.predict_proba(df[feature_cols])[:, 1]

    max_diff_sk = 0.0
    max_diff_csv = 0.0
    label_mismatches = 0

    for idx, row in df.iterrows():
        payload = {col: row[col] for col in feature_cols}
        res = predict_churn(payload, threshold=0.5)
        diff_sk = abs(res["probability"] - float(sk_probs[idx]))
        diff_csv = abs(res["probability"] - float(row["predicted_probability"]))
        max_diff_sk = max(max_diff_sk, diff_sk)
        max_diff_csv = max(max_diff_csv, diff_csv)
        if res["predicted_churn"] != int(row["predicted_churn"]):
            label_mismatches += 1

    # Also test missing numeric imputation + unknown category handling
    partial_payload = {
        "age": "",
        "income": None,
        "tenure_years": None,
        "monthly_spend": None,
        "support_calls": None,
        "gender": "Female",
        "plan": "Standard",
        "contract": "UnknownTier",
    }
    partial_df = pd.DataFrame(
        [{
            "age": None,
            "income": None,
            "tenure_years": None,
            "monthly_spend": None,
            "support_calls": None,
            "gender": "Female",
            "plan": "Standard",
            "contract": "UnknownTier",
        }]
    )
    sk_partial = float(model.predict_proba(partial_df)[0, 1])
    api_partial = predict_churn(partial_payload)["probability"]
    partial_diff = abs(sk_partial - api_partial)

    print(f"Tested {len(df)} held-out rows.")
    print(f"Max probability diff vs sklearn joblib: {max_diff_sk:.3e}")
    print(f"Max probability diff vs test_predictions_and_errors.csv: {max_diff_csv:.3e}")
    print(f"Imputation / unknown category diff: {partial_diff:.3e}")
    print(f"Label mismatches: {label_mismatches}")

    assert max_diff_sk < 1e-12, f"Parity mismatch: {max_diff_sk}"
    assert max_diff_csv < 1e-12, f"CSV mismatch: {max_diff_csv}"
    assert partial_diff < 1e-12, f"Imputation mismatch: {partial_diff}"
    assert label_mismatches == 0
    print("PASS: Pure-Python predictor matches scikit-learn pipeline to machine precision.")


if __name__ == "__main__":
    main()
