

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

try:
    from .predict import load_model
except ImportError:
    from predict import load_model


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "xgboost.joblib"
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"


def _load_artifact(model_path=None):
    """Load the saved XGBoost model artifact."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    artifact = joblib.load(path)

    required_keys = {"pipeline", "threshold", "features"}
    if not required_keys.issubset(artifact):
        raise ValueError("Invalid model artifact structure.")

    return artifact


def _prepare_background(artifact, data_path=None, sample_size=100):
    """Load representative sensor data and apply saved preprocessing."""
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    features = artifact["features"]
    missing = [col for col in features if col not in data.columns]

    if missing:
        raise ValueError(f"Dataset is missing features: {missing}")

    background_raw = (
        data[features]
        .sample(n=min(sample_size, len(data)), random_state=42)
        .copy()
    )

    preprocessor = artifact["pipeline"].named_steps["preprocessor"]
    background_transformed = preprocessor.transform(background_raw)

    return background_transformed


def _create_explainer(artifact, data_path=None, sample_size=100):
    """Create a probability-based SHAP TreeExplainer."""
    pipeline = artifact["pipeline"]
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    background = _prepare_background(
        artifact,
        data_path=data_path,
        sample_size=sample_size,
    )

    explainer = shap.TreeExplainer(
        classifier,
        data=background,
        feature_perturbation="interventional",
        model_output="probability",
    )

    feature_names = preprocessor.get_feature_names_out()

    return explainer, feature_names


def explain_prediction(
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
    machine_type,
    model_path=None,
    data_path=None,
):
    """
    Explain one machine-failure prediction.

    Positive SHAP values push the prediction toward failure.
    Negative SHAP values push it away from failure.
    """
    artifact = _load_artifact(model_path)
    pipeline = artifact["pipeline"]
    features = artifact["features"]

    machine_type = str(machine_type).strip().upper()

    if machine_type not in {"L", "M", "H"}:
        raise ValueError("Machine type must be L, M, or H.")

    input_data = pd.DataFrame(
        [[
            machine_type,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear,
        ]],
        columns=[
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ],
    )

    # Preserve the feature order stored in the model artifact.
    input_data = input_data[features]

    # Get the actual prediction from the saved pipeline.
    failure_probability = float(
        pipeline.predict_proba(input_data)[0, 1]
    )

    threshold = float(artifact["threshold"])

    # Transform inputs using the original fitted preprocessor.
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed_input = preprocessor.transform(input_data)

    explainer, feature_names = _create_explainer(
        artifact,
        data_path=data_path,
    )

    shap_explanation = explainer(transformed_input)

    shap_values = np.asarray(shap_explanation.values)

    # Handle possible multi-output SHAP arrays.
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    contributions = shap_values[0]

    base_values = np.asarray(shap_explanation.base_values)
    base_value = float(base_values.reshape(-1)[0])

    explanation_rows = []

    for name, value in zip(feature_names, contributions):
        explanation_rows.append({
            "feature": str(name),
            "shap_value": float(value),
            "direction": (
                "Increases failure risk"
                if value > 0
                else "Decreases failure risk"
                if value < 0
                else "No contribution"
            ),
        })

    explanation_rows.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    reconstructed_probability = float(
        base_value + np.sum(contributions)
    )

    return {
        "model": "XGBoost",
        "failure_probability": failure_probability,
        "threshold": threshold,
        "predicted_status": (
            "Failure"
            if failure_probability >= threshold
            else "Normal"
        ),
        "base_value": base_value,
        "reconstructed_probability": reconstructed_probability,
        "additivity_difference": abs(
            failure_probability - reconstructed_probability
        ),
        "feature_contributions": explanation_rows,
    }


def global_feature_importance(
    model_path=None,
    data_path=None,
    sample_size=200,
):
    """Calculate global SHAP importance using mean absolute SHAP values."""
    artifact = _load_artifact(model_path)
    pipeline = artifact["pipeline"]
    classifier = pipeline.named_steps["classifier"]
    preprocessor = pipeline.named_steps["preprocessor"]

    data_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    data = pd.read_csv(data_path)

    features = artifact["features"]
    missing = [col for col in features if col not in data.columns]

    if missing:
        raise ValueError(f"Dataset is missing features: {missing}")

    sample = (
        data[features]
        .sample(n=min(sample_size, len(data)), random_state=42)
        .copy()
    )

    transformed_sample = preprocessor.transform(sample)

    explainer, feature_names = _create_explainer(
        artifact,
        data_path=data_path,
    )

    explanation = explainer(transformed_sample)
    values = np.asarray(explanation.values)

    if values.ndim == 3:
        values = values[:, :, 1]

    mean_absolute_values = np.abs(values).mean(axis=0)

    results = [
        {
            "feature": str(name),
            "mean_absolute_shap": float(value),
        }
        for name, value in zip(feature_names, mean_absolute_values)
    ]

    results.sort(
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )

    return results
