"""Шаг 10 диаграммы: модель соответствия ученик–НИР.

Две реализации с общим интерфейсом `predict_proba(feats) -> float 0..1`:
- GradientBoostingModel — обучена на парах (студент, программа) из CSV;
- HeuristicModel — линейная эвристика с весами из config (фолбэк, когда
  модели нет, и интерпретируемый бейзлайн для сравнения качества).

Модель загружается при старте API; reload() подменяет её после дообучения
(Шаг 16) без рестарта сервиса.
"""

import threading
from typing import Dict, List

import numpy as np

from ..config import HEURISTIC_WEIGHTS, MODEL_FILE
from .features import FEATURES


def _feat_row(feats: Dict[str, float]) -> np.ndarray:
    return np.array([[float(feats.get(k, 0.0)) for k in FEATURES]])


class GradientBoostingModel:
    """Обёртка над sklearn GradientBoostingClassifier (обучается в ml/train.py)."""

    name = "gradient-boosting-v1"

    def __init__(self, pipeline, threshold: float = 0.0):
        self.pipeline = pipeline          # sklearn Pipeline(StandardScaler, GBC)
        self.threshold = threshold        # порог отсечения выдачи
        self.kind = "ml"
        self.weights: Dict[str, float] = {}  # приблизительные вклады (permutation)

    def predict_proba(self, feats: Dict[str, float]) -> float:
        x = _feat_row(feats)
        p = float(self.pipeline.predict_proba(x)[0, 1])
        return round(p, 4)

    def contributions(self, feats: Dict[str, float]) -> List[dict]:
        """Вклад признаков (заготовка под SHAP; сейчас permutation-importance)."""
        rows = []
        base = self.predict_proba(feats)
        x = _feat_row(feats)
        for i, name in enumerate(FEATURES):
            x_pert = x.copy()
            x_pert[0, i] = 0.0
            p_pert = float(self.pipeline.predict_proba(x_pert)[0, 1])
            rows.append(
                {
                    "feature": name,
                    "value": round(float(x[0, i]), 4),
                    "contribution": round(base - p_pert, 4),
                }
            )
        rows.sort(key=lambda r: r["contribution"], reverse=True)
        return rows

    def save(self, path=MODEL_FILE) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": "ml", "name": self.name, "pipeline": self.pipeline, "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path=MODEL_FILE):
        import joblib

        payload = joblib.load(path)
        if payload.get("kind") != "ml":
            raise ValueError(f"Файл {path} не является ML-моделью")
        return cls(pipeline=payload["pipeline"], threshold=payload.get("threshold", 0.0))


class HeuristicModel:
    """Линейная эвристика: score = Σ w_i * x_i, clip в [0, 1]."""

    name = "heuristic-linear-v1"
    kind = "heuristic"

    def __init__(self, weights: Dict[str, float] | None = None):
        self.weights = dict(weights or HEURISTIC_WEIGHTS)

    def predict_proba(self, feats: Dict[str, float]) -> float:
        score = sum(self.weights.get(k, 0.0) * float(feats.get(k, 0.0)) for k in FEATURES)
        return round(float(np.clip(score, 0.0, 1.0)), 4)

    def contributions(self, feats: Dict[str, float]) -> List[dict]:
        rows = [
            {
                "feature": k,
                "value": round(float(feats.get(k, 0.0)), 4),
                "contribution": round(self.weights.get(k, 0.0) * float(feats.get(k, 0.0)), 4),
            }
            for k in FEATURES
        ]
        rows.sort(key=lambda r: r["contribution"], reverse=True)
        return rows


class RankerRegistry:
    """Потокобезопасный реестр активной модели (Шаг 16: reload без рестарта)."""

    def __init__(self) -> None:
        self._model = HeuristicModel()
        self._lock = threading.Lock()

    def load_from_disk(self) -> str:
        """Пытается поднять обученную модель; иначе остаётся эвристика."""
        with self._lock:
            if MODEL_FILE.exists():
                try:
                    self._model = GradientBoostingModel.load()
                    return self._model.name
                except Exception:
                    pass
            self._model = HeuristicModel()
            return self._model.name

    def model(self):
        with self._lock:
            return self._model

    def reload(self, model) -> None:
        with self._lock:
            self._model = model


registry = RankerRegistry()


def get_model():
    return registry.model()


def reload_model(model) -> None:
    """Шаг 16: подмена активной модели после дообучения."""
    registry.reload(model)
