"""Pure-Python inference module matching the fitted scikit-learn pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PARAMS_PATH = Path(__file__).resolve().parent / "_data" / "model_params.json"
_PARAMS_CACHE: dict[str, Any] | None = None


def load_model_params() -> dict[str, Any]:
    global _PARAMS_CACHE
    if _PARAMS_CACHE is None:
        with PARAMS_PATH.open("r", encoding="utf-8") as f:
            _PARAMS_CACHE = json.load(f)
    return _PARAMS_CACHE


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def predict_churn(payload: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    params = load_model_params()

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    feature_vector: list[float] = []
    contributions: list[dict[str, Any]] = []

    numeric_features = params["numeric_features"]
    numeric_medians = params["numeric_medians"]
    scaler_means = params["scaler_means"]
    scaler_scales = params["scaler_scales"]

    for i, name in enumerate(numeric_features):
        raw = payload.get(name)
        if raw is None or raw == "":
            val = float(numeric_medians[i])
        else:
            try:
                val = float(raw)
                if math.isnan(val) or math.isinf(val):
                    raise ValueError(f"{name} must be a finite number")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{name}': {raw!r}") from exc
        scaled = (val - scaler_means[i]) / scaler_scales[i]
        feature_vector.append(scaled)

    categorical_features = params["categorical_features"]
    categorical_modes = params["categorical_modes"]
    categorical_categories = params["categorical_categories"]

    for i, name in enumerate(categorical_features):
        raw = payload.get(name)
        val = str(categorical_modes[i]) if raw is None or str(raw).strip() == "" else str(raw).strip()
        for cat in categorical_categories[i]:
            feature_vector.append(1.0 if val == cat else 0.0)

    coef = params["coef"]
    intercept = float(params["intercept"])
    feature_names_out = params["feature_names_out"]

    logit = intercept
    for idx, (weight, x_val) in enumerate(zip(coef, feature_vector)):
        contrib = float(weight) * float(x_val)
        logit += contrib
        if x_val != 0.0:
            contributions.append(
                {
                    "feature": feature_names_out[idx],
                    "value": round(float(x_val), 4),
                    "weight": round(float(weight), 4),
                    "contribution": round(contrib, 4),
                }
            )

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    probability = _sigmoid(logit)
    predicted_churn = 1 if probability >= threshold else 0

    if probability >= 0.65:
        risk_band = "High"
    elif probability >= 0.45:
        risk_band = "Moderate"
    else:
        risk_band = "Low"

    return {
        "predicted_churn": predicted_churn,
        "predicted_label": "Churn" if predicted_churn == 1 else "Retain",
        "probability": probability,
        "threshold": threshold,
        "risk_band": risk_band,
        "logit": logit,
        "intercept": intercept,
        "top_contributions": contributions[:8],
    }
