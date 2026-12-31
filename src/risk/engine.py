
from typing import TypedDict

from src.config import get_settings


class RiskResult(TypedDict):
    final_score: float
    level: str
    recommendation: str
    components: dict[str, float]
    weights: dict[str, float]
    velocity_available: bool


def aggregate(
    model_score: float,
    rule_score: float,
    velocity_score: float,
    weights: tuple[float, float, float] | None = None,
    thresholds: tuple[float, float] | None = None,
    velocity_available: bool = True,
) -> RiskResult:
    cfg = get_settings().risk
    if weights is None:
        wm, wr, wv = cfg.weights.model, cfg.weights.rule, cfg.weights.velocity
    else:
        wm, wr, wv = weights

    if not velocity_available:
        wv = 0.0

    total = wm + wr + wv
    if total <= 0:
        wm, wr, wv = 1.0, 0.0, 0.0
    else:
        wm, wr, wv = wm / total, wr / total, wv / total

    med_thr, high_thr = (
        (cfg.thresholds.medium, cfg.thresholds.high) if thresholds is None else thresholds
    )

    final = wm * model_score + wr * rule_score + wv * velocity_score
    level = "HIGH" if final >= high_thr else "MEDIUM" if final >= med_thr else "LOW"
    rec = {
        "HIGH": "Escalate for investigation; do not approve automatically.",
        "MEDIUM": "Analyst review recommended.",
        "LOW": "No immediate action; routine monitoring.",
    }[level]
    return {
        "final_score": float(final),
        "level": level,
        "recommendation": rec,
        "components": {
            "model": float(model_score),
            "rule": float(rule_score),
            "velocity": float(velocity_score),
        },
        "weights": {"model": wm, "rule": wr, "velocity": wv},
        "velocity_available": bool(velocity_available),
    }
