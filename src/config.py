
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]


class ProjectConfig(BaseModel):
    name: str = "SENTINEL-X"
    version: str = "1.0.0"
    model_version: str = "xgb-v1"
    rules_version: str = "rules-v1"


class DataConfig(BaseModel):
    raw_path: str = "data/raw/creditcard.csv"
    demo_path: str = "data/samples/demo_transactions.csv"
    target: str = "Class"
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    valid_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    random_state: int = 42


class XGBoostConfig(BaseModel):
    n_estimators: int = Field(default=300, ge=1)
    max_depth: int = Field(default=5, ge=1)
    learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    subsample: float = Field(default=0.9, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.9, gt=0.0, le=1.0)
    eval_metric: str = "aucpr"


class ModelConfig(BaseModel):
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    xgboost: XGBoostConfig = Field(default_factory=XGBoostConfig)


class RiskWeightsConfig(BaseModel):
    model: float = Field(default=0.6, ge=0.0)
    rule: float = Field(default=0.2, ge=0.0)
    velocity: float = Field(default=0.2, ge=0.0)


class RiskThresholdsConfig(BaseModel):
    medium: float = Field(default=0.35, ge=0.0, le=1.0)
    high: float = Field(default=0.65, ge=0.0, le=1.0)


class RiskConfig(BaseModel):
    weights: RiskWeightsConfig = Field(default_factory=RiskWeightsConfig)
    thresholds: RiskThresholdsConfig = Field(default_factory=RiskThresholdsConfig)


class VelocityConfig(BaseModel):
    window_minutes: int = Field(default=10, ge=1)
    high_count: int = Field(default=5, ge=1)


class DatabaseConfig(BaseModel):
    path: str = "data/sentinelx.db"


class Settings(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    velocity: VelocityConfig = Field(default_factory=VelocityConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)


def load_settings() -> dict:
    return yaml.safe_load((ROOT / "configs/settings.yaml").read_text())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(**(load_settings() or {}))


def load_rules_config() -> dict:
    return yaml.safe_load((ROOT / "configs/rules.yaml").read_text())
