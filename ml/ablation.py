"""Абляция семантического маппинга тегов: какой вариант дизайна выживает.

Сравниваются три набора признаков на ОДНОМ протоколе (5-fold StratifiedGroupKFold
по uuid, ранжирование 10 программ, метрики top-k):

  exact     — 6 исходных признаков. Базовая линия.
  additive  — + soft_coverage / soft_precision / soft_lift: покрытие по карте
              синонимов ДОБАВЛЯЕТСЯ к точному. ОТКЛОНЕНО: косвенный тег с
              несколькими концептами (gaming -> software+ai+deep_learning+design)
              набирает больше массы, чем одно точное совпадение, и перебивает его.
  fallback  — + semantic_fallback: покрытие по карте только там, где точное = 0.
              Это текущий дизайн (backend/services/features.py).

Вывод, который воспроизводит скрипт: additive проигрывает по Recall@1, fallback
даёт ровно базовую линию (на корпусе 700 анкет у каждой есть канонический тег,
поэтому признак — константа) и при этом страхует анкеты без канонических тегов.

Запуск: python -m ml.ablation
"""

import json

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.services import tagmap
from backend.services.features import pair_features
from ml.dataset import build_pairs, load_programs, load_students

MODEL_DIR = Path(__file__).resolve().parent / "model"
SEED = 42

EXACT = ["req_coverage", "tags_precision", "gpa_margin", "gpa_ok", "year_norm", "tier_ordinal"]
ADDITIVE = EXACT + ["soft_coverage", "soft_precision", "soft_lift"]
FALLBACK = EXACT + ["semantic_fallback"]


def _additive_columns(pairs: pd.DataFrame, students: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    """Пересчитывает отклонённый вариант: семантика как добавка к точному."""
    idx = pairs.set_index(["uuid", "program_id"])
    s_by_uuid = students.set_index("uuid")
    req_by_pid = {p.program_id: [t for t in p.requirements] for p in programs.itertuples()}

    soft_cov, soft_prec, soft_lift = [], [], []
    for uuid, pid in idx.index:
        tags = [t.strip().lower() for t in s_by_uuid.loc[uuid, "tags"]]
        req = req_by_pid[pid]
        exact_cov = idx.loc[(uuid, pid), "req_coverage"]
        cov = tagmap.coverage(tags, req)
        soft_cov.append(cov)
        soft_prec.append(tagmap.precision(tags, req))
        soft_lift.append(round(max(0.0, cov - exact_cov), 4))
    out = pairs.copy()
    out["soft_coverage"] = soft_cov
    out["soft_precision"] = soft_prec
    out["soft_lift"] = soft_lift
    return out


def _make_model() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "gbc",
                GradientBoostingClassifier(
                    n_estimators=300, learning_rate=0.05, max_depth=3,
                    subsample=0.9, random_state=SEED,
                ),
            ),
        ]
    )


def _rank_metrics(pairs: pd.DataFrame, cols: list, seed: int = SEED) -> dict:
    """OOF-предсказания по фолдам, затем метрики ранжирования внутри анкеты."""
    gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    y = pairs.label.values
    groups = pairs.uuid.values
    oof = np.zeros(len(pairs))

    for tr, te in gkf.split(pairs, y, groups):
        model = _make_model()
        model.fit(pairs.iloc[tr][cols], y[tr])
        oof[te] = model.predict_proba(pairs.iloc[te][cols])[:, 1]

    scored = pairs.copy()
    scored["score"] = oof
    r1 = r3 = mrr = ndcg = 0.0
    n = 0
    for _, grp in scored.groupby("uuid"):
        grp = grp.sort_values("score", ascending=False).reset_index(drop=True)
        rank = int(grp.index[grp.label == 1][0]) + 1
        r1 += rank == 1
        r3 += rank <= 3
        mrr += 1.0 / rank
        dcg = sum((2 ** l - 1) / np.log2(i + 2) for i, l in enumerate(grp.label[:5]))
        idcg = sum((2 ** l - 1) / np.log2(i + 2) for i, l in enumerate(sorted(grp.label[:5], reverse=True)))
        ndcg += dcg / idcg if idcg else 0.0
        n += 1

    return {
        "features": len(cols),
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg_at_5": round(ndcg / n, 4),
        "roc_auc": round(roc_auc_score(y, oof), 4),
        "avg_precision": round(average_precision_score(y, oof), 4),
    }


def main() -> None:
    students = load_students()
    programs = load_programs()
    pairs = build_pairs(students, programs)
    additive_pairs = _additive_columns(pairs, students, programs)
    print(f"пар: {len(pairs)} | позитивов: {int(pairs.label.sum())}")
    print(f"активных тегов в карте: {len(tagmap.aliases())} | исключённых: {len(tagmap.excluded())}\n")

    rows = []
    for name, cols, frame in (
        ("exact", EXACT, pairs),
        ("additive", ADDITIVE, additive_pairs),
        ("fallback", FALLBACK, pairs),
    ):
        m = _rank_metrics(frame, cols)
        m["variant"] = name
        rows.append(m)
        print(f"{name:9s} ({len(cols)} призн.): R@1={m['recall_at_1']:.4f} R@3={m['recall_at_3']:.4f} "
              f"MRR={m['mrr']:.4f} nDCG@5={m['ndcg_at_5']:.4f} AUC={m['roc_auc']:.4f}")

    df = pd.DataFrame(rows).set_index("variant")
    deltas = {
        "additive_minus_exact": round(float(df.loc["additive", "recall_at_1"] - df.loc["exact", "recall_at_1"]), 4),
        "fallback_minus_exact": round(float(df.loc["fallback", "recall_at_1"] - df.loc["exact", "recall_at_1"]), 4),
    }
    print(f"\nΔ Recall@1: additive {deltas['additive_minus_exact']:+.4f} | "
          f"fallback {deltas['fallback_minus_exact']:+.4f}")

    out = MODEL_DIR / "ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": rows, "delta": deltas}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"сохранено: {out}")

    if deltas["fallback_minus_exact"] < 0:
        print("\nВНИМАНИЕ: fallback ухудшил Recall@1 — признак обязан быть константой на этом корпусе.")


if __name__ == "__main__":
    main()
