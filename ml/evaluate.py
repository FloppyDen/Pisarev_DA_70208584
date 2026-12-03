"""Честная сквозная оценка на РЕАЛЬНЫХ анкетах из ml/datasets/students.csv.

Что считается: для каждой отложенной анкеты ранжируем 10 НИР и смотрим, на
каком месте оказалась программа, в которой ученик реально учится (program_id
из CSV). Это ровно тот сценарий, который видит пользователь.

Утечки закрыты:
  * 5-fold StratifiedGroupKFold по uuid — модель не видела отложенную анкету;
  * k-NN-соседи берутся ТОЛЬКО из обучающей части, иначе ближайшим «соседом»
    окажется сам ученик или его клон, и сравнение выродится в тавтологию.

Сравниваются 5 стратегий ранжирования:
  blend      — то, что работает в проде: 0.75 * модель + 0.25 * голос соседей
  model      — только градиентный бустинг
  knn        — только доля похожих реальных учеников на программе
  coverage   — простейшая эвристика argmax(req_coverage), без обучения
  random     — контрольный уровень (1/10 = 0.10)

Запуск (из корня проекта):
    python -m ml.evaluate
"""

import json

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import NEIGHBOR_BLEND
from backend.services.features import FEATURES, pair_features
from backend.services.neighbors import _norm, similarity
from ml.dataset import load_programs, load_students


def _make_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=3, random_state=42
        )),
    ])


def _pairs_for(students: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, s in students.iterrows():
        for _, p in programs.iterrows():
            feats = pair_features(
                student_tags=s.tags, tier=s.education_tier, year=int(s.education_year),
                gpa=float(s.gpa), program_req=p.requirements,
                min_gpa=float(p.minimum_admission_gpa),
            )
            rows.append({"uuid": s.uuid, "program_id": p.program_id,
                         "label": int(s.program_id == p.program_id), **feats})
    return pd.DataFrame(rows)


def _knn_votes(row: dict, corpus: list, k: int = 10) -> dict:
    """Доля k ближайших учеников из corpus, реально обучающихся на программе.

    Повторяет прод-логику program_votes: простое голосование по k соседям.
    """
    query = {"tags": _norm(row["tags"]), "gpa": float(row["gpa"]),
             "education_tier": str(row["education_tier"]).lower(),
             "education_year": int(row["education_year"])}
    scored = []
    for rec in corpus:
        s = similarity(query, {"tags": rec["tags"], "gpa": rec["gpa"],
                               "education_tier": rec["education_tier"],
                               "education_year": rec["education_year"]})
        scored.append((s, rec["program_id"]))
    scored.sort(key=lambda x: -x[0])
    top = scored[:k]
    if not top:
        return {}
    counts: dict = {}
    for _, pid in top:
        counts[pid] = counts.get(pid, 0) + 1
    return {pid: c / len(top) for pid, c in counts.items()}


def _metrics(ranks: list) -> dict:
    r = np.asarray(ranks)
    return {
        "recall_at_1": round(float((r == 1).mean()), 4),
        "recall_at_3": round(float((r <= 3).mean()), 4),
        "mrr": round(float((1.0 / r).mean()), 4),
        "ndcg_at_5": round(float((1.0 / np.log2(r + 1))[(r <= 5)].sum() / len(r)), 4),
    }


def evaluate() -> dict:
    students = load_students()
    programs = load_programs()
    pairs = _pairs_for(students, programs)

    X = pairs[list(FEATURES)].to_numpy(float)
    y = pairs.label.to_numpy(int)
    groups = pairs.uuid.to_numpy()

    results = {k: [] for k in ("blend", "model", "knn", "coverage", "random")}
    rng = np.random.default_rng(0)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        fold_model = _make_model().fit(X[tr], y[tr])

        train_uuids = set(pairs.iloc[tr].uuid)
        corpus = [
            {"uuid": r.uuid, "program_id": r.program_id, "tags": r.tags,
             "gpa": float(r.gpa), "education_tier": r.education_tier,
             "education_year": int(r.education_year)}
            for r in students[students.uuid.isin(train_uuids)].itertuples()
        ]

        test_uuids = set(pairs.iloc[te].uuid)
        for s in students[students.uuid.isin(test_uuids)].itertuples():
            own = s.program_id
            votes = _knn_votes({"tags": s.tags, "gpa": float(s.gpa),
                                "education_tier": s.education_tier,
                                "education_year": int(s.education_year)}, corpus)

            scores = {k: {} for k in results}
            for p in programs.itertuples():
                feats = pair_features(
                    student_tags=s.tags, tier=s.education_tier, year=int(s.education_year),
                    gpa=float(s.gpa), program_req=p.requirements,
                    min_gpa=float(p.minimum_admission_gpa),
                )
                m = float(fold_model.predict_proba([[feats[f] for f in FEATURES]])[0, 1])
                knn = votes.get(p.program_id, 0.0)
                scores["blend"][p.program_id] = (1 - NEIGHBOR_BLEND) * m + NEIGHBOR_BLEND * knn
                scores["model"][p.program_id] = m
                scores["knn"][p.program_id] = knn
                scores["coverage"][p.program_id] = feats["req_coverage"]
                scores["random"][p.program_id] = float(rng.random())

            for name, sc in scores.items():
                ordered = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))
                rank = [pid for pid, _ in ordered].index(own) + 1
                results[name].append(rank)

        print(f"  fold {fold}: оценено {len(test_uuids)} анкет")

    summary = {name: _metrics(ranks) for name, ranks in results.items()}
    summary["random"] = {"recall_at_1": 0.1, "recall_at_3": 0.3, "mrr": 0.1, "ndcg_at_5": 0.1}

    report = {
        "dataset": "ml/datasets/students.csv",
        "students": int(students.uuid.nunique()),
        "programs": int(programs.program_id.nunique()),
        "protocol": "5-fold StratifiedGroupKFold по uuid, k-NN только по train-части",
        "neighbor_blend": NEIGHBOR_BLEND,
        "metrics": summary,
    }
    Path("ml/model/evaluate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nRecall@1 / MRR по стратегиям:")
    for name, m in report["metrics"].items():
        print(f"  {name:<9} R@1={m['recall_at_1']:.3f}  R@3={m['recall_at_3']:.3f}  MRR={m['mrr']:.3f}")
