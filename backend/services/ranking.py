"""Шаг 10: оценка релевантности пары (ученик, НИР) — число 0..1.

Сейчас: эвристический линейный скорер с весами из config.RANKER_WEIGHTS
(интерпретируемо и работает без данных). Фаза 2: класс Ranker заменяется
обученной LTR-моделью (градиентный бустинг), trained на feedback.jsonl
+ синтетических парах; model.save()/load() уже в контракте.
"""

import threading
from typing import Dict, List

import numpy as np

from ..config import RANKER_MODEL_FILE, RANKER_WEIGHTS

FEATURE_ORDER = ("text_sim", "skill_match", "keyword_overlap", "competency_overlap", "field_match")


class HeuristicRanker:
    """Линейная эвристика: score = Σ w_i * x_i. Границы [0, 1]."""

    name = "heuristic-linear-v1"

    def __init__(self, weights: Dict[str, float] | None = None) -> None:
        self.weights: Dict[str, float] = dict(weights or RANKER_WEIGHTS)

    def rank(self, feats: Dict[str, float]) -> float:
        score = sum(self.weights.get(k, 0.0) * float(feats.get(k, 0.0)) for k in FEATURE_ORDER)
        return float(np.clip(score, 0.0, 1.0))

    def contributions(self, feats: Dict[str, float]) -> List[dict]:
        """Вклад каждого признака — заготовка объяснений (Шаг 12, SHAP в Фазе 3)."""
        rows = [
            {
                "feature": k,
                "value": round(float(feats.get(k, 0.0)), 4),
                "contribution": round(self.weights.get(k, 0.0) * float(feats.get(k, 0.0)), 4),
            }
            for k in FEATURE_ORDER
        ]
        rows.sort(key=lambda r: r["contribution"], reverse=True)
        return rows

    # --- Контракт Фазы 2 (сохраняем интерфейс при смене реализации) ---
    def save(self, path=RANKER_MODEL_FILE) -> None:
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": "heuristic", "weights": self.weights, "name": self.name}, path)

    def load(self, path=RANKER_MODEL_FILE) -> bool:
        import joblib

        if not path.exists():
            return False
        payload = joblib.load(path)
        if payload.get("kind") != "heuristic":
            return False
        self.weights = payload["weights"]
        self.name = payload.get("name", self.name)
        return True


class _RankerHolder:
    """Потокобезопасный доступ к активному ранжировщику. Фаза 2: reload() подменит модель."""

    def __init__(self, ranker: HeuristicRanker) -> None:
        self._ranker = ranker
        self._lock = threading.Lock()

    @property
    def ranker(self) -> HeuristicRanker:
        with self._lock:
            return self._ranker

    def reload(self, ranker) -> None:
        with self._lock:
            self._ranker = ranker


ranker = HeuristicRanker()
_holder = _RankerHolder(ranker)


def get_ranker():
    """Активный ранжировщик (используется конвейером)."""
    return _holder.ranker


def reload_ranker(new_ranker) -> None:
    """Шаг 16: подмена модели после дообучения без рестарта сервиса."""
    _holder.reload(new_ranker)
