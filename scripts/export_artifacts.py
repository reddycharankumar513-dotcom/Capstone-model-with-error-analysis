"""Export fitted scikit-learn pipeline parameters and evaluation artifacts for Vercel."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent.parent


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pick(mapping, *keys):
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise KeyError(f"None of {keys!r} found in {list(mapping.keys())!r}")


def main() -> None:
    model = joblib.load(ROOT / "tuned_churn_model.joblib")
    preprocessor = _pick(model.named_steps, "preprocessing", "preprocessor")
    classifier = _pick(model.named_steps, "classifier", "clf")

    numeric_pipe = _pick(preprocessor.named_transformers_, "num", "numeric")
    categorical_pipe = _pick(preprocessor.named_transformers_, "cat", "categorical")

    num_imputer = _pick(numeric_pipe.named_steps, "imputer")
    scaler = _pick(numeric_pipe.named_steps, "scale", "scaler")
    cat_imputer = _pick(categorical_pipe.named_steps, "imputer")
    encoder = _pick(categorical_pipe.named_steps, "onehot", "encoder")

    numeric_features = list(preprocessor.transformers_[0][2])
    categorical_features = list(preprocessor.transformers_[1][2])

    model_params = {
        "model_type": type(classifier).__name__,
        "classes": [int(c) for c in classifier.classes_],
        "intercept": float(classifier.intercept_[0]),
        "coef": [float(w) for w in classifier.coef_[0]],
        "feature_names_out": [str(name) for name in preprocessor.get_feature_names_out()],
        "numeric_features": numeric_features,
        "numeric_medians": [float(v) for v in num_imputer.statistics_],
        "scaler_means": [float(v) for v in scaler.mean_],
        "scaler_scales": [float(v) for v in scaler.scale_],
        "categorical_features": categorical_features,
        "categorical_modes": [str(v) for v in cat_imputer.statistics_],
        "categorical_categories": [[str(cat) for cat in cats] for cats in encoder.categories_],
    }

    api_data_dir = ROOT / "api" / "_data"
    api_data_dir.mkdir(parents=True, exist_ok=True)
    with (api_data_dir / "model_params.json").open("w", encoding="utf-8") as f:
        json.dump(model_params, f, indent=2)

    with (ROOT / "experiment_results.json").open("r", encoding="utf-8") as f:
        experiment_results = json.load(f)

    grouped_rows = []
    for row in load_csv_rows(ROOT / "grouped_error_analysis.csv"):
        grouped_rows.append(
            {
                "feature": row["feature"],
                "group": row["group"],
                "n": int(row["n"]),
                "actual_positive_rate": float(row["actual_positive_rate"]),
                "accuracy": float(row["accuracy"]),
                "false_positive_count": int(row["false_positive_count"]),
                "false_negative_count": int(row["false_negative_count"]),
                "fpr": float(row["false_positive_rate_among_actual_negatives"]),
                "fnr": float(row["false_negative_rate_among_actual_positives"]),
            }
        )

    prediction_rows = []
    for idx, row in enumerate(load_csv_rows(ROOT / "test_predictions_and_errors.csv"), start=1):
        prediction_rows.append(
            {
                "id": idx,
                "age": int(float(row["age"])),
                "income": float(row["income"]),
                "tenure_years": int(float(row["tenure_years"])),
                "monthly_spend": float(row["monthly_spend"]),
                "support_calls": int(float(row["support_calls"])),
                "gender": row["gender"],
                "plan": row["plan"],
                "contract": row["contract"],
                "actual_churn": int(row["actual_churn"]),
                "predicted_churn": int(row["predicted_churn"]),
                "predicted_probability": float(row["predicted_probability"]),
                "error_type": row["error_type"],
            }
        )

    churn_rows = load_csv_rows(ROOT / "customer_churn.csv")
    total_samples = len(churn_rows)
    churn_positive = sum(int(r["churn"]) for r in churn_rows)

    dashboard_data = {
        "dataset_summary": {
            "total_rows": total_samples,
            "train_rows": total_samples - len(prediction_rows),
            "test_rows": len(prediction_rows),
            "overall_churn_rate": churn_positive / total_samples if total_samples else 0.0,
            "is_synthetic": True,
        },
        "experiment_results": experiment_results,
        "grouped_error_analysis": grouped_rows,
        "test_predictions": prediction_rows,
        "model_metadata": {
            "model_type": model_params["model_type"],
            "feature_names_out": model_params["feature_names_out"],
            "coef": model_params["coef"],
            "intercept": model_params["intercept"],
            "numeric_features": model_params["numeric_features"],
            "categorical_categories": dict(
                zip(model_params["categorical_features"], model_params["categorical_categories"])
            ),
        },
    }

    public_data_dir = ROOT / "public" / "data"
    public_data_dir.mkdir(parents=True, exist_ok=True)
    with (public_data_dir / "dashboard_data.json").open("w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, indent=2)

    print(f"Exported model parameters to {api_data_dir / 'model_params.json'}")
    print(f"Exported dashboard data to {public_data_dir / 'dashboard_data.json'}")


if __name__ == "__main__":
    main()
