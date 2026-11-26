"""
Tests for the EdgeOps AI reusable prediction module (src/predict.py).

Tests verify:
    1. Model artifact loads correctly with expected structure.
    2. Predictions return all required keys.
    3. Known test observations reproduce saved example probabilities.
    4. Classification threshold is applied correctly.
    5. Invalid machine types are rejected.
    6. All three valid machine types are accepted.
"""

import sys
from pathlib import Path

import pytest

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from predict import load_model, predict  # noqa: E402


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """Load the XGBoost model artifact once for all tests."""
    return load_model()


# --------------------------------------------------
# 1. Model loading
# --------------------------------------------------

class TestLoadModel:

    def test_artifact_keys(self, model):
        assert "pipeline" in model
        assert "threshold" in model
        assert "features" in model

    def test_features_list(self, model):
        expected = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
        assert model["features"] == expected

    def test_threshold_is_float(self, model):
        assert isinstance(model["threshold"], float)

    def test_threshold_in_valid_range(self, model):
        assert 0.0 < model["threshold"] < 1.0

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_model("/nonexistent/path/model.joblib")


# --------------------------------------------------
# 2. Prediction output structure
# --------------------------------------------------

class TestPredictionStructure:

    def test_result_keys(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        expected_keys = {
            "failure_probability",
            "predicted_failure",
            "predicted_status",
            "threshold",
            "model_name",
            "input_summary",
        }
        assert set(result.keys()) == expected_keys

    def test_probability_is_float(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        assert isinstance(result["failure_probability"], float)

    def test_probability_in_range(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        assert 0.0 <= result["failure_probability"] <= 1.0

    def test_status_is_valid_string(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        assert result["predicted_status"] in {"Normal", "Failure"}

    def test_model_name(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        assert result["model_name"] == "XGBoost"

    def test_threshold_matches_model(self, model):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
            model_artifact=model,
        )
        assert result["threshold"] == model["threshold"]


# --------------------------------------------------
# 3. Known-observation consistency
# --------------------------------------------------

class TestKnownObservations:
    """Verify predictions match the saved example_predictions.csv values."""

    def test_observation_1(self, model):
        """Row 1: L, 300.5, 309.8, 1345, 62.7, 153 → ~0.4069, Normal."""
        result = predict(
            air_temperature=300.5,
            process_temperature=309.8,
            rotational_speed=1345,
            torque=62.7,
            tool_wear=153,
            machine_type="L",
            model_artifact=model,
        )
        assert abs(result["failure_probability"] - 0.40690765) < 0.001
        assert result["predicted_status"] == "Normal"

    def test_observation_2(self, model):
        """Row 2: L, 303.7, 312.4, 1513, 40.1, 135 → ~0.0007, Normal."""
        result = predict(
            air_temperature=303.7,
            process_temperature=312.4,
            rotational_speed=1513,
            torque=40.1,
            tool_wear=135,
            machine_type="L",
            model_artifact=model,
        )
        assert result["failure_probability"] < 0.01
        assert result["predicted_status"] == "Normal"

    def test_observation_h_type(self, model):
        """Row 4: H, 295.6, 306.3, 1509, 35.8, 60 → ~0.009, Normal."""
        result = predict(
            air_temperature=295.6,
            process_temperature=306.3,
            rotational_speed=1509,
            torque=35.8,
            tool_wear=60,
            machine_type="H",
            model_artifact=model,
        )
        assert result["failure_probability"] < 0.05
        assert result["predicted_status"] == "Normal"


# --------------------------------------------------
# 4. Threshold logic
# --------------------------------------------------

class TestThresholdLogic:

    def test_status_matches_threshold(self, model):
        """predicted_failure must equal (probability >= threshold)."""
        result = predict(
            air_temperature=300.5,
            process_temperature=309.8,
            rotational_speed=1345,
            torque=62.7,
            tool_wear=153,
            machine_type="L",
            model_artifact=model,
        )
        expected = result["failure_probability"] >= result["threshold"]
        assert result["predicted_failure"] == expected

    def test_normal_status_when_below_threshold(self, model):
        result = predict(
            air_temperature=303.7,
            process_temperature=312.4,
            rotational_speed=1513,
            torque=40.1,
            tool_wear=135,
            machine_type="L",
            model_artifact=model,
        )
        assert result["predicted_failure"] is False
        assert result["predicted_status"] == "Normal"


# --------------------------------------------------
# 5. Input validation
# --------------------------------------------------

class TestInputValidation:

    def test_invalid_machine_type(self, model):
        with pytest.raises(ValueError, match="Invalid machine_type"):
            predict(
                air_temperature=300.0,
                process_temperature=310.0,
                rotational_speed=1500,
                torque=40.0,
                tool_wear=100,
                machine_type="X",
                model_artifact=model,
            )

    def test_empty_machine_type(self, model):
        with pytest.raises(ValueError, match="Invalid machine_type"):
            predict(
                air_temperature=300.0,
                process_temperature=310.0,
                rotational_speed=1500,
                torque=40.0,
                tool_wear=100,
                machine_type="",
                model_artifact=model,
            )

    @pytest.mark.parametrize("machine_type", ["L", "M", "H"])
    def test_all_valid_types_accepted(self, model, machine_type):
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type=machine_type,
            model_artifact=model,
        )
        assert result["input_summary"]["machine_type"] == machine_type

    @pytest.mark.parametrize("machine_type", ["l", "m", "h"])
    def test_lowercase_types_accepted(self, model, machine_type):
        """Machine type should be case-insensitive."""
        result = predict(
            air_temperature=300.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type=machine_type,
            model_artifact=model,
        )
        assert result["input_summary"]["machine_type"] == machine_type.upper()


# --------------------------------------------------
# 6. Determinism
# --------------------------------------------------

class TestDeterminism:

    def test_identical_inputs_give_identical_output(self, model):
        """The same input must always produce the same probability."""
        kwargs = dict(
            air_temperature=300.5,
            process_temperature=309.8,
            rotational_speed=1345,
            torque=62.7,
            tool_wear=153,
            machine_type="L",
            model_artifact=model,
        )
        r1 = predict(**kwargs)
        r2 = predict(**kwargs)
        assert r1["failure_probability"] == r2["failure_probability"]
        assert r1["predicted_failure"] == r2["predicted_failure"]

