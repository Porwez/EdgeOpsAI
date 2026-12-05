import sys
from pathlib import Path

import pytest

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from explainer import (  # noqa: E402
    explain_prediction,
    global_feature_importance,
)


class TestLocalSHAPExplanation:

    @pytest.fixture
    def explanation(self):
        return explain_prediction(
            air_temperature=300,
            process_temperature=310,
            rotational_speed=1500,
            torque=40,
            tool_wear=100,
            machine_type="M",
        )

    def test_explanation_structure(self, explanation):
        expected_keys = {
            "model",
            "failure_probability",
            "threshold",
            "predicted_status",
            "base_value",
            "reconstructed_probability",
            "additivity_difference",
            "feature_contributions",
        }

        assert expected_keys.issubset(explanation.keys())

    def test_probability_matches_shap_reconstruction(self, explanation):
        assert explanation["additivity_difference"] < 0.0001

    def test_feature_contributions_exist(self, explanation):
        contributions = explanation["feature_contributions"]

        assert len(contributions) == 8

        for item in contributions:
            assert "feature" in item
            assert "shap_value" in item
            assert item["direction"] in {
                "Increases failure risk",
                "Decreases failure risk",
                "No contribution",
            }

    def test_probability_is_valid(self, explanation):
        assert 0 <= explanation["failure_probability"] <= 1

    def test_invalid_machine_type(self):
        with pytest.raises(ValueError):
            explain_prediction(
                300, 310, 1500, 40, 100, "INVALID"
            )


class TestGlobalSHAPImportance:

    @pytest.fixture
    def importance(self):
        return global_feature_importance(sample_size=50)

    def test_global_importance_has_eight_features(self, importance):
        assert len(importance) == 8

    def test_importance_is_sorted(self, importance):
        values = [
            item["mean_absolute_shap"]
            for item in importance
        ]

        assert values == sorted(values, reverse=True)

    def test_importance_values_are_nonnegative(self, importance):
        for item in importance:
            assert item["mean_absolute_shap"] >= 0
