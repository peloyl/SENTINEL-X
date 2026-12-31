import pytest
from pydantic import ValidationError

from src.config import (
    DataConfig,
    ModelConfig,
    RiskWeightsConfig,
    Settings,
    get_settings,
)


def test_get_settings_loads_project_config():
    s = get_settings()
    assert s.project.name == "SENTINEL-X"
    assert s.risk.weights.model == pytest.approx(0.6)


def test_data_config_rejects_bad_split():
    with pytest.raises(ValidationError):
        DataConfig(test_size=1.5)


def test_model_config_rejects_bad_threshold():
    with pytest.raises(ValidationError):
        ModelConfig(threshold=2.0)


def test_risk_weights_reject_negative():
    with pytest.raises(ValidationError):
        RiskWeightsConfig(model=-0.1)


def test_settings_defaults_are_sane():
    s = Settings()
    assert 0 < s.data.test_size < 1
    assert s.velocity.high_count >= 1
