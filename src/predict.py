"""
EdgeOps AI — Reusable XGBoost Prediction Module

Loads the trained XGBoost pipeline saved by src/train.py and provides
single-observation failure predictions without retraining.

The saved model artifact (models/xgboost.joblib) is a dictionary:
    {
        "pipeline":  fitted sklearn Pipeline (preprocessor + classifier),
        "threshold": float — validation-selected classification threshold,
        "features":  list[str] — expected input column names,
    }

Usage
-----
    from predict import load_model, predict

    model = load_model()                     # load once
    result = predict(                        # predict many times
        air_temperature=300.5,
        process_temperature=309.8,
        rotational_speed=1345,
        torque=62.7,
        tool_wear=153,
        machine_type="L",
        model_artifact=model,
    )
    print(result["failure_probability"])      # 0.407 …
    print(result["predicted_status"])         # "Normal"
"""

from pathlib import Path
from typing import Any, Optional

import joblib
import pandas as pd


# --------------------------------------------------
# Default model path (relative to this file)
# --------------------------------------------------

_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "xgboost.joblib"
)

_VALID_MACHINE_TYPES = {"L", "M", "H"}


# --------------------------------------------------
# Model loading
# --------------------------------------------------

def load_model(model_path: Optional[str] = None) -> dict:
    """Load a saved model artifact from disk.

    Parameters
    ----------
    model_path : str or None
        Path to the ``.joblib`` artifact.  When *None*, the default
        XGBoost artifact is loaded from ``models/xgboost.joblib``.

    Returns
    -------
    dict
        Keys: ``pipeline``, ``threshold``, ``features``.

    Raises
    ------
    FileNotFoundError
        If the artifact file does not exist.
    ValueError
        If the artifact is missing required keys.
    """
    path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}\n"
            "Run  python src/train.py  first to train and save the model."
        )

    artifact = joblib.load(path)

    required_keys = {"pipeline", "threshold", "features"}
    missing = required_keys - set(artifact.keys())
    if missing:
        raise ValueError(
            f"Model artifact is missing required keys: {sorted(missing)}"
        )

    return artifact


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
    model_artifact: Optional[dict] = None,
) -> dict[str, Any]:
    """Generate a failure prediction for a single machine observation.

    Parameters
    ----------
    air_temperature : float
        Air temperature in Kelvin.
    process_temperature : float
        Process temperature in Kelvin.
    rotational_speed : float
        Rotational speed in rpm.
    torque : float
        Torque in Nm.
    tool_wear : float
        Tool wear in minutes.
    machine_type : str
        Machine quality type: ``"L"`` (Low), ``"M"`` (Medium), or
        ``"H"`` (High).
    model_artifact : dict, optional
        Pre-loaded artifact from :func:`load_model`.  When *None* the
        default XGBoost model is loaded automatically.

    Returns
    -------
    dict
        ``failure_probability`` — float in [0, 1].
        ``predicted_failure``   — bool.
        ``predicted_status``    — ``"Failure"`` or ``"Normal"``.
        ``threshold``           — float, the classification threshold.
        ``model_name``          — ``"XGBoost"``.
        ``input_summary``       — dict echoing the sensor readings.

    Raises
    ------
    ValueError
        If *machine_type* is not one of L, M, H.
    """
    # --- validate machine type --------------------------------
    machine_type = str(machine_type).strip().upper()
    if machine_type not in _VALID_MACHINE_TYPES:
        raise ValueError(
            f"Invalid machine_type '{machine_type}'. "
            f"Must be one of: {sorted(_VALID_MACHINE_TYPES)}"
        )

    # --- load model if not provided ---------------------------
    if model_artifact is None:
        model_artifact = load_model()

    pipeline = model_artifact["pipeline"]
    threshold = model_artifact["threshold"]
    features = model_artifact["features"]

    # --- build input DataFrame matching training columns ------
    observation = {
        "Type": machine_type,
        "Air temperature [K]": float(air_temperature),
        "Process temperature [K]": float(process_temperature),
        "Rotational speed [rpm]": float(rotational_speed),
        "Torque [Nm]": float(torque),
        "Tool wear [min]": float(tool_wear),
    }

    input_df = pd.DataFrame([observation])[features]

    # --- predict ----------------------------------------------
    probability = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_failure = probability >= threshold

    return {
        "failure_probability": round(probability, 6),
        "predicted_failure": bool(predicted_failure),
        "predicted_status": "Failure" if predicted_failure else "Normal",
        "threshold": float(threshold),
        "model_name": "XGBoost",
        "input_summary": {
            "air_temperature_k": float(air_temperature),
            "process_temperature_k": float(process_temperature),
            "rotational_speed_rpm": float(rotational_speed),
            "torque_nm": float(torque),
            "tool_wear_min": float(tool_wear),
            "machine_type": machine_type,
        },
    }


# --------------------------------------------------
# CLI demo
# --------------------------------------------------

if __name__ == "__main__":
    import json

    print("=" * 60)
    print("EdgeOps AI — XGBoost Prediction Module")
    print("=" * 60)

    model = load_model()
    print(f"Model loaded from: {_DEFAULT_MODEL_PATH}")
    print(f"Expected features: {model['features']}")
    print(f"Classification threshold: {model['threshold']:.6f}")

    # Two demo observations from example_predictions.csv
    demos = [
        {
            "label": "Test observation 1 (expected: Normal)",
            "air_temperature": 300.5,
            "process_temperature": 309.8,
            "rotational_speed": 1345,
            "torque": 62.7,
            "tool_wear": 153,
            "machine_type": "L",
        },
        {
            "label": "Test observation 2 (expected: Normal)",
            "air_temperature": 303.7,
            "process_temperature": 312.4,
            "rotational_speed": 1513,
            "torque": 40.1,
            "tool_wear": 135,
            "machine_type": "L",
        },
    ]

    for demo in demos:
        label = demo.pop("label")
        print(f"\n--- {label} ---")
        result = predict(**demo, model_artifact=model)
        print(json.dumps(result, indent=2))

