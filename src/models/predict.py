
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class Predictor:
    def __init__(self, bundle_path):
        if not Path(bundle_path).exists():
            raise FileNotFoundError("Trained model not found. Run: python scripts/train_model.py")
        b = joblib.load(bundle_path)
        self.model = b["model"]
        self.calibrator = b.get("calibrator")
        self.pre = b["preprocessor"]
        self.threshold = b.get("threshold", 0.5)
        self.features = b["features"]
        self.version = b.get("version", "unknown")

    def score_batch(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.array([], dtype=float)
        X, _ = self.pre.transform(df)
        probs = self.model.predict_proba(X[self.features])[:, 1]
        if self.calibrator is not None:
            probs = self.calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
        return np.asarray(probs, dtype=float)

    def score(self, row: dict) -> float:
        return float(self.score_batch(pd.DataFrame([row]))[0])
