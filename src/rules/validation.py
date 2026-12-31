"""Validation for configs/rules.yaml.

Catches config mistakes at load time (duplicate ids, unknown conditions,
out-of-range severities, malformed between thresholds, templates without
a {value} placeholder) instead of silently never triggering at runtime.
"""

KNOWN_CONDITIONS = (">", "<", "between")
REQUIRED_FIELDS = ("id", "feature", "condition", "threshold", "severity", "template")


def validate_rules_config(cfg: dict) -> list[str]:
    """Return a list of human-readable problems; empty means valid."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return ["rules config must be a mapping"]
    rules = cfg.get("rules")
    if not isinstance(rules, list) or not rules:
        return ["rules config must contain a non-empty 'rules' list"]

    seen_ids: set[str] = set()
    for i, rule in enumerate(rules):
        label = rule.get("id", f"index {i}") if isinstance(rule, dict) else f"index {i}"
        if not isinstance(rule, dict):
            errors.append(f"rule {label}: must be a mapping")
            continue
        for field in REQUIRED_FIELDS:
            if field not in rule:
                errors.append(f"rule {label}: missing field '{field}'")
        rid = rule.get("id")
        if rid in seen_ids:
            errors.append(f"rule {label}: duplicate id")
        seen_ids.add(rid)

        condition = rule.get("condition")
        if condition not in KNOWN_CONDITIONS:
            errors.append(
                f"rule {label}: unknown condition {condition!r}; "
                f"expected one of {KNOWN_CONDITIONS}"
            )
        threshold = rule.get("threshold")
        if condition == "between":
            if (
                not isinstance(threshold, (list, tuple))
                or len(threshold) != 2
                or threshold[0] > threshold[1]
            ):
                errors.append(
                    f"rule {label}: 'between' threshold must be [low, high] with low <= high"
                )
        elif condition in (">", "<") and not isinstance(threshold, (int, float)):
            errors.append(f"rule {label}: threshold must be a number")

        severity = rule.get("severity")
        if not isinstance(severity, (int, float)) or not 0 < severity <= 1:
            errors.append(f"rule {label}: severity must be in (0, 1]")

        template = rule.get("template")
        if isinstance(template, str) and "{value}" not in template:
            errors.append(f"rule {label}: template must contain a '{{value}}' placeholder")
    return errors
