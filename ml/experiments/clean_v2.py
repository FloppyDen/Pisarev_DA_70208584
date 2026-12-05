#!/usr/bin/env python3
"""Очистка датасета v2 и проверка, выживает ли сигнал.

Три проблемы исходного файла:

1. **Недостижимые программы.** MD220 требует тег ``medicine``, которого нет ни
   у одного ученика: 1 позитив на 1544 строки. Обучить её нельзя.
2. **Перекос базовой частоты.** CS101 — 22% всех позитивов, доля 0.56.
   MD220 — 0.001. Микро-усреднённый R@1 почти целиком определяется тремя
   популярными программами.
3. **Шорткат популярности.** Стратегия «всегда ставить CS101 выше» даёт
   микро R@1 = 0.76. Любая метрика выше этого обязана быть объяснена.

Ключевая метрика — **макро R@1**: каждая программа весит одинаково.
Микро-усреднение прячет провалы за тремя лёгкими программами.

Варианты: ``A`` как есть, ``B`` без недостижимых, ``C`` с весами 1/частота,
``D`` с даунсэмплингом перекошенных программ.

Запуск::

    python ml/experiments/clean_v2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.services.features import FEATURES, pair_features  # noqa: E402

PAIRS_CSV = ROOT / "ml" / "incoming" / "pairs_adapted.csv"
PROGRAMS_CSV = ROOT / "backend" / "data" / "programs.csv"
OUT = ROOT / "ml" / "experiments" / "clean_v2.json"

MIN_POS_EVAL = 30
BALANCE_CAP = 2500
FOLDS = 5
SEED = 42


# ------------------------------------------------------------------ данные

def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pd.read_csv(PAIRS_CSV)
    prog = pd.read_csv(PROGRAMS_CSV)
    prog["req"] = prog.skill_requirements.str.split("|")
    return pairs, prog


def build_features(pairs: pd.DataFrame, prog: pd.DataFrame) -> pd.DataFrame:
    """7 признаков пары — ровно те же, что в рантайме."""
    req = dict(zip(prog.program_id, prog.req))
    gpa_min = dict(zip(prog.program_id, prog.minimum_admission_gpa))
    rows = [
        pair_features(
            student_tags=str(r.program_tags).split("|"),
            tier=r.education_tier,
            year=int(r.education_year),
            gpa=float(r.gpa),
            program_req=req[r.program_id],
            min_gpa=float(gpa_min[r.program_id]),
        )
        for r in pairs.itertuples(index=False)
    ]
    return pd.DataFrame(rows, columns=list(FEATURES))


def fit_oof(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
            weights: np.ndarray) -> np.ndarray:
    oof = np.zeros(len(X))
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                subsample=0.8, random_state=SEED)),
        ])
        pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=weights[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return oof


# ------------------------------------------------------------------ метрики
# Ранг считается локально для КАЖДОЙ колонки: общий столбец _rank нельзя
# переиспользовать, иначе вторая метрика молча перетрёт первую.

def _rank(frame: pd.DataFrame, col: str) -> pd.Series:
    return frame.groupby("uuid")[col].rank(ascending=False, method="min")


def micro_metrics(frame: pd.DataFrame, col: str) -> dict:
    """Все ученики с позитивом в одном котле — как в прошлых замерах."""
    r = _rank(frame, col)
    usable = frame[r.notna() & (frame.groupby("uuid").label.transform("max") == 1)]
    ru = r.loc[usable.index]
    n = usable.uuid.nunique()
    hit1 = usable.loc[ru == 1].groupby("uuid").label.max().mean()
    hit3 = usable.loc[(ru <= 3) & (usable.label == 1)].uuid.nunique() / n
    pos = usable[usable.label == 1]
    mrr = (1.0 / r.loc[pos.index]).groupby(pos.uuid).max().reindex(
        usable.uuid.unique()).fillna(0.0).mean()
    return {"students": int(n), "recall_at_1": float(hit1),
            "recall_at_3": float(hit3), "mrr": float(mrr)}


def macro_metrics(frame: pd.DataFrame, col: str, min_pos: int = MIN_POS_EVAL) -> dict:
    """Каждая программа весит одинаково — популярность больше не маскирует провалы."""
    r = _rank(frame, col)
    pos = frame[frame.label == 1].assign(_r=r.loc[frame.label == 1])
    per = (pos.groupby("program_id")
           .agg(positives=("label", "size"), top1=("_r", lambda s: int((s == 1).sum())))
           .assign(recall_at_1=lambda f: f.top1 / f.positives))
    eligible = per[per.positives >= min_pos]
    return {
        "programs_evaluated": int(len(eligible)),
        "programs_dropped": int(len(per) - len(eligible)),
        "macro_recall_at_1": float(eligible.recall_at_1.mean()),
        "median_recall_at_1": float(eligible.recall_at_1.median()),
        "per_program": {k: round(float(v), 4) for k, v in
                        eligible.recall_at_1.sort_values().items()},
    }


def coverage_scores(pairs: pd.DataFrame, prog: pd.DataFrame) -> np.ndarray:
    req = dict(zip(prog.program_id, prog.req))
    return np.array([
        len(set(str(t).split("|")) & set(req.get(p, []))) / max(len(req.get(p, [])), 1)
        for t, p in zip(pairs.program_tags, pairs.program_id)
    ])


def popularity_scores(pairs: pd.DataFrame) -> np.ndarray:
    base = pairs.groupby("program_id").label.mean()
    return pairs.program_id.map(base).to_numpy(float)


# ------------------------------------------------------------------ вариант

def variant(train: pd.DataFrame, prog: pd.DataFrame, name: str,
            weight_mode: str = "none") -> dict:
    X = build_features(train, prog)
    y = train.label.to_numpy(int)
    groups = train.uuid.to_numpy()

    if weight_mode == "inv_freq":
        freq = train.program_id.map(train.program_id.value_counts()).to_numpy(float)
        w = (1.0 / freq)
        w = w / w.mean() * train.weight.to_numpy(float)
    else:
        w = train.weight.to_numpy(float)

    oof = fit_oof(X, y, groups, w)

    frame = train.copy()
    frame["p_model"] = oof
    frame["p_cov"] = coverage_scores(train, prog)
    frame["p_pop"] = popularity_scores(train)
    frame["p_rand"] = np.random.default_rng(SEED).random(len(train))

    res = {
        "variant": name,
        "rows": int(len(train)),
        "programs": int(train.program_id.nunique()),
        "pointwise": {"roc_auc": float(roc_auc_score(y, oof)),
                      "average_precision": float(average_precision_score(y, oof))},
        "micro": {c: micro_metrics(frame, "p_" + c)
                  for c in ("model", "cov", "pop", "rand")},
        "macro": {c: macro_metrics(frame, "p_" + c)
                  for c in ("model", "cov", "pop")},
    }
    res["gap_macro_model_minus_coverage"] = (
        res["macro"]["model"]["macro_recall_at_1"]
        - res["macro"]["cov"]["macro_recall_at_1"])
    res["gap_micro_model_minus_coverage"] = (
        res["micro"]["model"]["recall_at_1"]
        - res["micro"]["cov"]["recall_at_1"])
    return res


def unreachable(prog: pd.DataFrame, pairs: pd.DataFrame) -> list:
    seen = {t for s in pairs.program_tags for t in str(s).split("|")}
    bad = []
    for _, r in prog.iterrows():
        missing = set(r.req) - seen
        if missing:
            bad.append({"program_id": r.program_id, "missing_tags": sorted(missing)})
    return bad


def main() -> None:
    pairs, prog = load()
    report = {"dataset": str(PAIRS_CSV), "rows": int(len(pairs))}

    report["unreachable_programs"] = unreachable(prog, pairs)
    pos_by_prog = pairs[pairs.label == 1].groupby("program_id").size()
    report["positives_per_program"] = {
        "min": int(pos_by_prog.min()), "max": int(pos_by_prog.max()),
        "below_eval_threshold": int((pos_by_prog < MIN_POS_EVAL).sum()),
        "programs": int(len(pos_by_prog)),
    }

    print("=" * 74)
    print("A. baseline — как есть")
    report["A_baseline"] = variant(pairs, prog, "baseline")

    dead = [x["program_id"] for x in report["unreachable_programs"]]
    pairs_b = pairs[~pairs.program_id.isin(dead)]
    print(f"B. drop_dead — убраны {dead or 'ничего'}")
    report["B_drop_dead"] = variant(pairs_b, prog, "drop_dead")

    print("C. weights — веса, обратные частоте программы")
    report["C_weights"] = variant(pairs_b, prog, "weights", weight_mode="inv_freq")

    keep, rng = [], np.random.default_rng(SEED)
    for pid, grp in pairs_b.groupby("program_id"):
        if len(grp) <= BALANCE_CAP:
            keep.append(grp)
            continue
        pos = grp[grp.label == 1]
        neg = grp[grp.label == 0]
        take = max(BALANCE_CAP - len(pos), 0)
        if take < len(neg):
            neg = neg.iloc[rng.choice(len(neg), take, replace=False)]
        keep.append(pd.concat([pos, neg]))
    pairs_d = pd.concat(keep).sample(frac=1.0, random_state=SEED)
    print(f"D. balanced — {len(pairs)} -> {len(pairs_d)}")
    report["D_balanced"] = variant(pairs_d, prog, "balanced")

    rows = []
    for key, label in [("A_baseline", "A как есть"), ("B_drop_dead", "B без мёртвых"),
                       ("C_weights", "C веса"), ("D_balanced", "D даунсэмплинг")]:
        v = report[key]
        rows.append({
            "вариант": label,
            "micro R@1": round(v["micro"]["model"]["recall_at_1"], 4),
            "macro R@1": round(v["macro"]["model"]["macro_recall_at_1"], 4),
            "macro покрытие": round(v["macro"]["cov"]["macro_recall_at_1"], 4),
            "macro популярн.": round(v["macro"]["pop"]["macro_recall_at_1"], 4),
            "Δ покрытие": round(v["gap_macro_model_minus_coverage"], 4),
            "Δ микро": round(v["gap_micro_model_minus_coverage"], 4),
        })
    report["summary"] = rows

    print("\n" + "=" * 74)
    print("СВОДКА")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nСлучайное угадывание (для масштаба):")
    print(f"  микро R@1 = {report['A_baseline']['micro']['rand']['recall_at_1']:.4f}"
          f"   (в пуле 8 кандидатов ожидается 0.125)")

    print("\nПо программам — вариант D (модель против покрытия):")
    m = report["D_balanced"]["macro"]["model"]["per_program"]
    c = report["D_balanced"]["macro"]["cov"]["per_program"]
    tbl = pd.DataFrame({"модель": m, "покрытие": c})
    tbl["Δ"] = (tbl["модель"] - tbl["покрытие"]).round(3)
    print(tbl.sort_values("модель").to_string())

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nотчёт: {OUT}")


if __name__ == "__main__":
    main()
