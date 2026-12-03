"""Обучение модели соответствия (Шаг 16 → Фаза 2).

Датасет: пары (студент, программа) из ml/datasets/students.csv —
  позитив: программа — родная для студента (program_id совпадает),
  негатив: любая другая программа.
Признаки: backend/services/features.py::pair_features (одинаковы в train и serve).
Модель: sklearn Pipeline(StandardScaler → GradientBoostingClassifier).
Запуск: python -m ml.train  (из корня проекта)
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import METRICS_FILE, MODEL_FILE, PROGRAMS_CSV, STUDENTS_CSV
from backend.services.features import FEATURES, pair_features
from ml.dataset import load_programs, load_students


def build_training_pairs() -> pd.DataFrame:
    """Декартово произведение студент × программа → признаки + label."""
    students = load_students()
    programs = load_programs()
    rows = []
    for _, s in students.iterrows():
        for _, p in programs.iterrows():
            feats = pair_features(
                student_tags=s.tags,
                tier=s.education_tier,
                year=int(s.education_year),
                gpa=float(s.gpa),
                program_req=p.requirements,
                min_gpa=float(p.minimum_admission_gpa),
            )
            rows.append({"uuid": s.uuid, "program_id": p.program_id, "label": int(s.program_id == p.program_id), **feats})
    return pd.DataFrame(rows)


def train() -> dict:
    pairs = build_training_pairs()
    X = pairs[list(FEATURES)].to_numpy(dtype=float)   # list()! pandas не любит кортеж как ключ
    y = pairs.label.to_numpy(dtype=int)
    groups = pairs.uuid.to_numpy()

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    test_preds = np.zeros_like(y, dtype=float)
    feature_importances = []

    for fold, (tr_idx, te_idx) in enumerate(cv.split(X, y, groups), start=1):
        pipe = _make_pipeline()
        pipe.fit(X[tr_idx], y[tr_idx])
        proba = pipe.predict_proba(X[te_idx])[:, 1]
        test_preds[te_idx] = proba
        feature_importances.append(pipe.named_steps["clf"].feature_importances_)

        fold_f1 = f1_score(y[te_idx], (proba >= 0.5).astype(int))
        fold_auc = roc_auc_score(y[te_idx], proba)
        fold_metrics.append({"fold": fold, "f1": round(fold_f1, 4), "auc": round(fold_auc, 4)})
        print(f"  fold {fold}: f1={fold_f1:.3f} auc={fold_auc:.3f}")

    # Финальная модель на всех парах
    final = _make_pipeline()
    final.fit(X, y)

    oof_auc = roc_auc_score(y, test_preds)
    oof_ap = average_precision_score(y, test_preds)
    oof_f1 = f1_score(y, (test_preds >= 0.5).astype(int))
    metrics = {
        "students": int(pairs.uuid.nunique()),
        "pairs": int(len(pairs)),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "dataset": str(STUDENTS_CSV),
        "programs_csv": str(PROGRAMS_CSV),
        "cv_folds": fold_metrics,
        "oof_auc": round(oof_auc, 4),
        "oof_average_precision": round(oof_ap, 4),
        "oof_f1": round(oof_f1, 4),
    }
    importances = np.mean(feature_importances, axis=0)
    metrics["feature_importance"] = {
        name: round(float(v), 4) for name, v in zip(FEATURES, importances)
    }

    # Сравнение с реальными записями: leave-one-out по students.csv.
    # Ученика убираем из корпуса и предсказываем его программу голосом соседей —
    # независимая от модели проверка, работает ли сравнение с реальными данными.
    from backend.services.neighbors import clear_cache, evaluate_leave_one_out

    clear_cache()
    metrics["neighbor_loo"] = evaluate_leave_one_out()
    metrics["trained_at"] = datetime.now().isoformat(timespec="seconds")
    metrics["model_name"] = "gradient-boosting-v1"

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kind": "ml", "name": "gradient-boosting-v1", "pipeline": final, "threshold": 0.5}, MODEL_FILE)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ модель сохранена: {MODEL_FILE}")
    print(f"   OOF ROC-AUC={oof_auc:.3f} | AP={oof_ap:.3f} | F1={oof_f1:.3f}")
    return metrics


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.08,
                    max_depth=3,
                    min_samples_leaf=5,
                    random_state=42,
                ),
            ),
        ]
    )


if __name__ == "__main__":
    train()
