"""rules.yaml validation: shipped config is valid, mistakes are caught."""
import copy

import pytest
import yaml

from src.config import ROOT
from src.rules.engine import RuleEngine
from src.rules.validation import validate_rules_config


def _shipped():
    return yaml.safe_load((ROOT / "configs/rules.yaml").read_text())


def test_shipped_rules_are_valid():
    assert validate_rules_config(_shipped()) == []


def test_duplicate_id_caught():
    cfg = _shipped()
    cfg["rules"].append(copy.deepcopy(cfg["rules"][0]))
    assert any("duplicate" in e for e in validate_rules_config(cfg))


def test_unknown_condition_caught():
    cfg = _shipped()
    cfg["rules"][0]["condition"] = ">="
    assert any("unknown condition" in e for e in validate_rules_config(cfg))


def test_bad_between_threshold_caught():
    cfg = _shipped()
    between = next(r for r in cfg["rules"] if r["condition"] == "between")
    between["threshold"] = [4, 0]
    assert any("between" in e for e in validate_rules_config(cfg))


def test_severity_out_of_range_caught():
    cfg = _shipped()
    cfg["rules"][0]["severity"] = 1.5
    assert any("severity" in e for e in validate_rules_config(cfg))


def test_template_without_value_caught():
    cfg = _shipped()
    cfg["rules"][0]["template"] = "Amount is high."
    assert any("template" in e for e in validate_rules_config(cfg))


def test_engine_rejects_invalid_config(tmp_path):
    cfg = _shipped()
    cfg["rules"][0]["condition"] = "equals"
    bad = tmp_path / "rules.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Invalid rules config"):
        RuleEngine(bad)
