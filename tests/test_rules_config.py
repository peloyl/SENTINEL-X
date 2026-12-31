"""Edge-case tests for the YAML rule engine and config loading."""
import textwrap

from src.config import load_rules_config, load_settings
from src.rules.engine import RuleEngine


def _engine(tmp_path, rules_yaml):
    path = tmp_path / "rules.yaml"
    path.write_text(textwrap.dedent(rules_yaml))
    return RuleEngine(path)


def test_between_condition_inclusive_bounds(tmp_path):
    engine = _engine(tmp_path, """
        version: "test-v1"
        rules:
          - id: T001
            feature: hour
            condition: "between"
            threshold: [0, 4]
            severity: 0.3
            enabled: true
            template: "night hour {value}"
        """)
    assert engine.evaluate({"hour": 0})["triggered"]
    assert engine.evaluate({"hour": 4})["triggered"]
    assert engine.evaluate({"hour": 12})["triggered"] == []
    assert engine.evaluate({"hour": 12})["score"] == 0.0


def test_disabled_rule_never_triggers(tmp_path):
    engine = _engine(tmp_path, """
        version: "test-v1"
        rules:
          - id: T002
            feature: Amount
            condition: ">"
            threshold: 10
            severity: 1.0
            enabled: false
            template: "big amount {value}"
        """)
    result = engine.evaluate({"Amount": 99999})
    assert result["triggered"] == []
    assert result["score"] == 0.0


def test_missing_and_none_features_are_skipped(tmp_path):
    engine = _engine(tmp_path, """
        version: "test-v1"
        rules:
          - id: T003
            feature: V14
            condition: "<"
            threshold: -3.0
            severity: 0.6
            enabled: true
            template: "extreme V14 {value}"
        """)
    assert engine.evaluate({})["score"] == 0.0
    assert engine.evaluate({"V14": None})["score"] == 0.0
    assert engine.evaluate({"Amount": 5})["triggered"] == []


def test_score_is_capped_at_one(tmp_path):
    engine = _engine(tmp_path, """
        version: "test-v1"
        rules:
          - id: T004
            feature: Amount
            condition: ">"
            threshold: 10
            severity: 1.0
            enabled: true
            template: "a {value}"
          - id: T005
            feature: Amount
            condition: ">"
            threshold: 20
            severity: 1.0
            enabled: true
            template: "b {value}"
          - id: T006
            feature: Amount
            condition: ">"
            threshold: 30
            severity: 1.0
            enabled: true
            template: "c {value}"
        """)
    result = engine.evaluate({"Amount": 100})
    assert len(result["triggered"]) == 3
    assert result["score"] == 1.0


def test_unknown_condition_rejected_at_load(tmp_path):
    # Unknown conditions used to silently never trigger; load-time
    # validation (src/rules/validation.py) now rejects them outright.
    import pytest
    with pytest.raises(ValueError, match="unknown condition"):
        _engine(tmp_path, """
        version: "test-v1"
        rules:
          - id: T007
            feature: Amount
            condition: "!="
            threshold: 10
            severity: 1.0
            enabled: true
            template: "x {value}"
        """)


def test_settings_load_with_expected_shape():
    settings = load_settings()
    assert settings["project"]["name"] == "SENTINEL-X"
    weights = settings["risk"]["weights"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert settings["data"]["target"] == "Class"


def test_rules_config_loads_and_rules_are_well_formed():
    config = load_rules_config()
    assert config["version"]
    assert config["rules"]
    for rule in config["rules"]:
        assert {"id", "feature", "condition", "threshold", "severity",
                "template"} <= rule.keys()
        assert 0 < rule["severity"] <= 1.0
