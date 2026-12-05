"""Обучение модели соответствия (ученик → НИР-программа).

Единственный вход в обучение. Что читает — решается флагом ``--pairs``:

    python -m ml.train                              # метки из students.csv
    python -m ml.train --pairs data/labeled.csv     # внешний размеченный датасет
    python -m ml.train --pairs data/labeled.jsonl --no-loo

Контракт между этим файлом и датасетом — ``ml/DATASET.md``. Всё, что нужно
знать про формат, качество и происхождение пар, живёт там, а не здесь:
этот файл только обучает и меряет.

Модель: sklearn Pipeline(StandardScaler → GradientBoostingClassifier).
Признаки: backend/services/features.py::FEATURES — те же, что в рантайме.
Сохранение: ml/model/ranker.joblib + ml/model/metrics.json.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import METRICS_FILE, MODEL_FILE, PROGRAMS_CSV
from backend.services.features import FEATURES
from ml.dataset import build_training_pairs, describe, load_programs, load_students

MODEL_NAME = "gradient-boosting-v1"
GBC_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.08,
    max_depth=3,
    min_samples_leaf=5,
    random_state=42,
)


def _make_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("clf", GradientBoostingClassifier(**GBC_PARAMS))])


def train(
    source: str = "canonical",
    *,
    n_folds: int = 5,
    with_loo: bool = True,
    verbose: bool = True,
    out_dir: str | None = None,
) -> dict:
    """Обучить и сохранить модель. Возвращает словарь метрик.

    out_dir — куда писать артефакты. По умолчанию ml/model/; указывается
    при экспериментах, чтобы не затирать рабочую модель.
    """
    model_file = Path(out_dir) / "ranker.joblib" if out_dir else MODEL_FILE
    metrics_file = Path(out_dir) / "metrics.json" if out_dir else METRICS_FILE

    pairs = build_training_pairs(source)
    table = describe(pairs)

    if table["duplicate_pairs"]:
        print(f"⚠️  дублирующиеся пары (uuid, program_id): {table['duplicate_pairs']} — проверьте датасет")
    if table["positives"] == 0:
        raise ValueError("В датасете нет положительных пар — обучать нечему")

    X = pairs[list(FEATURES)].to_numpy(dtype=float)
    y = pairs.label.to_numpy(dtype=int)
    groups = pairs.group.to_numpy()
    w = pairs.weight.to_numpy(dtype=float)

    n_folds = max(2, min(n_folds, int(min(np.bincount(y)))))
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics, importances = [], []
    test_preds = np.zeros_like(y, dtype=float)

    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        pipe = _make_pipeline()
        pipe.fit(X[tr], y[tr], clf__sample_weight=w[tr])
        proba = pipe.predict_proba(X[te])[:, 1]
        test_preds[te] = proba
        importances.append(pipe.named_steps["clf"].feature_importances_)

        fold_f1 = f1_score(y[te], (proba >= 0.5).astype(int))
        fold_auc = roc_auc_score(y[te], proba) if len(set(y[te])) > 1 else float("nan")
        fold_metrics.append({"fold": fold, "f1": round(fold_f1, 4), "auc": round(fold_auc, 4)})
        if verbose:
            print(f"  fold {fold}: f1={fold_f1:.3f} auc={fold_auc:.3f}")

    final = _make_pipeline()
    final.fit(X, y, clf__sample_weight=w)

    metrics = {
        **table,
        "dataset_source": source,
        "programs_csv": str(PROGRAMS_CSV),
        "cv_folds": fold_metrics,
        "oof_auc": round(roc_auc_score(y, test_preds), 4) if len(set(y)) > 1 else float("nan"),
        "oof_average_precision": round(average_precision_score(y, test_preds), 4),
        "oof_f1": round(f1_score(y, (test_preds >= 0.5).astype(int)), 4),
        "feature_importance": {
            name: round(float(v), 4)
            for name, v in zip(FEATURES, np.mean(importances, axis=0))
        },
    }

    if with_loo:
        # Независимая от модели проверка: голосование реальных соседей,
        # без обучения. Если данные информативны, recall заметно ниже 1.0.
        from backend.services.neighbors import clear_cache, evaluate_leave_one_out

        clear_cache()
        metrics["neighbor_loo"] = evaluate_leave_one_out()

    metrics["trained_at"] = datetime.now().isoformat(timespec="seconds")
    metrics["model_name"] = MODEL_NAME

    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"kind": "ml", "name": MODEL_NAME, "pipeline": final, "threshold": 0.5},
        model_file,
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(f"✅ модель сохранена: {model_file}")
        print(f"   OOF ROC-AUC={metrics['oof_auc']} | AP={metrics['oof_average_precision']} | F1={metrics['oof_f1']}")
        top = sorted(metrics["feature_importance"].items(), key=lambda kv: -kv[1])[:3]
        print(f"   топ-признаки: {', '.join(f'{k}={v}' for k, v in top)}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Обучение модели НИР-матчера")
    ap.add_argument(
        "--pairs",
        default="canonical",
        help="'canonical' (метки из students.csv) или путь к CSV/JSONL с парами",
    )
    ap.add_argument("--folds", type=int, default=5, help="число фолдов кросс-валидации")
    ap.add_argument("--no-loo", action="store_true", help="не считать leave-one-out по соседям")
    ap.add_argument("--out", default=None, help="куда писать артефакты (по умолчанию ml/model)")
    args = ap.parse_args()

    print(f"датасет: {args.pairs}")
    train(args.pairs, n_folds=args.folds, with_loo=not args.no_loo, out_dir=args.out)


if __name__ == "__main__":
    main()
