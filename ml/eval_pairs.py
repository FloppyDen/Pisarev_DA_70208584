"""Честная оценка датасета ПАР (student × program) с ранжированием внутри групп.

Отличие от ``ml/evaluate.py``: тот восстанавливает метки из ``students.csv``
по правилу «program_id ученика». Здесь метки приходят готовыми из файла пар,
а ученик встречается в нескольких строках (несколько программ-кандидатов).
Поэтому метрика — не «угадать единственную программу», а **поставить
подходящие программы выше остальных кандидатов ЭТОГО ЖЕ ученика**.

Что считается:

* ``recall@1 / @3`` — попал ли хоть один позитив в топ-1 / топ-3 кандидатов;
* ``mrr`` — обратный ранг первого позитива;
* базлайны для сравнения: покрытие тегов, запас GPA, популярность программы,
  случайное угадывание.

Кросс-валидация — ``StratifiedGroupKFold`` по ``group`` (ученику), так что
строки одного ученика не расщепляются между train и test. Иначе модель
запоминает ученика и метрика врёт.

Запуск::

    python -m ml.eval_pairs --pairs ml/incoming/pairs_adapted.csv
    python -m ml.eval_pairs --pairs x.csv --out ml/experiments/report.json

Файл пар: ``uuid`` (или ``student_uuid``), ``program_id``, ``label`` и профиль
инлайн (``education_tier``, ``education_year``, ``gpa``, ``program_tags``)
либо ссылка на ``students.csv`` по ``uuid``. Колонки ``score`` и любые
производные от целевой метки в признаки НЕ попадают — это утечка.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.services.features import FEATURES, pair_features
from ml.dataset import _read_pairs_file, _split_tags

ML_DIR = Path(__file__).resolve().parent
PROGRAMS_CSV = ML_DIR.parent / "backend" / "data" / "programs.csv"
DEFAULT_OUT = ML_DIR / "model" / "eval_pairs.json"

# колонки, которые нельзя пускать в признаки: они построены из метки
FORBIDDEN = {"score", "label", "weight", "proba", "prob", "rank", "score_pred"}


def load_pairs(path: Path) -> pd.DataFrame:
    """Пары + нормализованные колонки. Профиль остаётся инлайн."""
    df = _read_pairs_file(path) if path.suffix.lower() != ".csv" else pd.read_csv(path)
    if "student_uuid" in df.columns and "uuid" not in df.columns:
        df = df.rename(columns={"student_uuid": "uuid"})
    if "uuid" not in df.columns:
        raise ValueError("в файле нет колонки uuid/student_uuid")
    if "group" not in df.columns:
        df["group"] = df["uuid"]
    if "weight" not in df.columns:
        df["weight"] = 1.0
    return df


def load_programs(path: Path = PROGRAMS_CSV) -> pd.DataFrame:
    prog = pd.read_csv(path)
    prog["requirements"] = prog.skill_requirements.apply(_split_tags)
    return prog


def build_features(pairs: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    """Признаки пары — той же функцией, что в train и в рантайме."""
    req = dict(zip(programs.program_id, programs.requirements))
    gpa_min = dict(zip(programs.program_id, programs.minimum_admission_gpa))
    rows = []
    for r in pairs.itertuples(index=False):
        rows.append(
            pair_features(
                student_tags=_split_tags(r.program_tags),
                tier=str(r.education_tier),
                year=int(r.education_year),
                gpa=float(r.gpa),
                program_req=req.get(r.program_id, []),
                min_gpa=float(gpa_min.get(r.program_id, 0.0)),
            )
        )
    return pd.DataFrame(rows, columns=list(FEATURES), index=pairs.index)


def fit_oof(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, weights: np.ndarray, folds: int):
    """OOF-вероятности: каждый ученик предсказан моделью, его не видевшей."""
    oof = np.zeros(len(X))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    for tr, te in cv.split(X, y, groups):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=3,
                subsample=0.8, random_state=42)),
        ])
        pipe.fit(X.iloc[tr], y[tr], clf__sample_weight=weights[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    return oof


def rank_metrics(frame: pd.DataFrame, col: str) -> dict:
    """Ранжирование кандидатов внутри каждого ученика.

    Ученики без единого позитива в своих кандидатах исключаются: для них
    «правильный ответ» не определён, и включать их — значит занижать recall
    тем сильнее, чем больше таких строк.
    """
    usable = frame[frame.groupby("uuid").label.transform("max") == 1]
    r1 = r3 = 0
    mrr = 0.0
    n = 0
    for _, grp in usable.groupby("uuid", sort=False):
        order = grp.sort_values(col, ascending=False, kind="mergesort").label.to_numpy()
        first = int(np.argmax(order == 1)) + 1
        r1 += order[0] == 1
        r3 += bool((order[:3] == 1).any())
        mrr += 1.0 / first
        n += 1
    return {"students": n, "recall_at_1": r1 / n, "recall_at_3": r3 / n, "mrr": mrr / n}


def coverage_scores(pairs: pd.DataFrame, programs: pd.DataFrame) -> np.ndarray:
    req = dict(zip(programs.program_id, programs.requirements))
    return np.array([
        len(set(_split_tags(t)) & set(req.get(p, []))) / max(len(req.get(p, [])), 1)
        for t, p in zip(pairs.program_tags, pairs.program_id)
    ])


def gpa_margin_scores(pairs: pd.DataFrame, programs: pd.DataFrame) -> np.ndarray:
    gpa_min = dict(zip(programs.program_id, programs.minimum_admission_gpa))
    return np.array([
        float(g) - float(gpa_min.get(p, 0.0))
        for g, p in zip(pairs.gpa, pairs.program_id)
    ])


def popularity_scores(pairs: pd.DataFrame, train_idx: np.ndarray) -> np.ndarray:
    """Базовая частота программы в train. Проверяет, не выигрывает ли модель
    просто на «CS101 популярна», а не на совпадении навыков."""
    base = pairs.iloc[train_idx].groupby("program_id").label.mean()
    return pairs.program_id.map(base).fillna(0.0).to_numpy()


def pool_auc(frame: pd.DataFrame, col: str, min_pos: int = 30) -> dict:
    """Попарное превосходство внутри пула ученика — метрика для многометки.

    ``recall@1`` непригоден, когда у ученика несколько позитивов: первое место
    достаётся только одному из них, и даже идеальная модель получает не больше
    ``1 / |positives|``. Здесь считается вероятность, что позитив встал выше
    негатива **того же** ученика. 0.5 — случайное угадывание.
    """
    d = frame[["uuid", "program_id", "label", col]]
    tot_num = tot_den = 0
    num: dict = {}
    den: dict = {}
    for _, grp in d.groupby("uuid", sort=False):
        lab = grp.label.to_numpy()
        sc = grp[col].to_numpy()
        pos_i, neg_i = lab == 1, lab == 0
        if not pos_i.any() or not neg_i.any():
            continue
        wins = ((sc[pos_i][:, None] > sc[neg_i][None, :]).sum()
                + 0.5 * (sc[pos_i][:, None] == sc[neg_i][None, :]).sum())
        n_pairs = int(pos_i.sum() * neg_i.sum())
        tot_num += wins
        tot_den += n_pairs
        for pid in grp.program_id.to_numpy()[pos_i]:
            num[pid] = num.get(pid, 0.0) + wins / n_pairs
            den[pid] = den.get(pid, 0) + 1
    per_prog = {k: num[k] / den[k] for k in num if den[k] >= min_pos}
    return {
        "micro": round(float(tot_num / tot_den), 4) if tot_den else None,
        "macro": round(float(np.mean(list(per_prog.values()))), 4) if per_prog else None,
        "programs": len(per_prog),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Оценка датасета пар с ранжированием по группам")
    ap.add_argument("--pairs", required=True, help="CSV/JSONL с парами")
    ap.add_argument("--programs", default=str(PROGRAMS_CSV))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    pairs = load_pairs(Path(args.pairs))
    programs = load_programs(Path(args.programs))

    leaked = sorted((set(pairs.columns) & FORBIDDEN) - {"label", "weight"})
    if leaked:
        print(f"⚠️  в файле есть колонки-утечки {leaked} — в признаки они не идут")

    unknown = set(pairs.program_id) - set(programs.program_id)
    if unknown:
        raise ValueError(f"программ нет в {args.programs}: {sorted(unknown)}")

    X = build_features(pairs, programs)
    y = pairs.label.to_numpy(int)
    groups = pairs.group.astype(str).to_numpy()
    weights = pairs.weight.to_numpy(float)

    print(f"пар: {len(pairs)} | учеников: {pairs.uuid.nunique()} | программ: {pairs.program_id.nunique()}")
    print(f"признаков: {len(FEATURES)} | позитивов: {int(y.sum())} ({y.mean():.1%})")

    oof = fit_oof(X, y, groups, weights, args.folds)
    frame = pairs.assign(p_model=oof)

    # популярность считаем по train-части первого фолда, чтобы не подглядывать
    tr0, _ = next(StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
                  .split(X, y, groups))
    frame["p_pop"] = popularity_scores(pairs, tr0)
    frame["p_cov"] = coverage_scores(pairs, programs)
    frame["p_gpa"] = gpa_margin_scores(pairs, programs)
    frame["p_rand"] = np.random.default_rng(42).random(len(pairs))

    report = {
        "dataset": str(args.pairs),
        "pairs": len(pairs),
        "students": int(pairs.uuid.nunique()),
        "programs": int(pairs.program_id.nunique()),
        "positive_rate": float(y.mean()),
        "folds": args.folds,
        "pointwise": {
            "roc_auc": float(roc_auc_score(y, oof)),
            "average_precision": float(average_precision_score(y, oof)),
        },
        "pool_auc": {
            "model": pool_auc(frame, "p_model"),
            "coverage": pool_auc(frame, "p_cov"),
            "popularity": pool_auc(frame, "p_pop"),
            "random": pool_auc(frame, "p_rand"),
        },
        "ranking": {
            "model": rank_metrics(frame, "p_model"),
            "coverage": rank_metrics(frame, "p_cov"),
            "gpa_margin": rank_metrics(frame, "p_gpa"),
            "popularity": rank_metrics(frame, "p_pop"),
            "random": rank_metrics(frame, "p_rand"),
        },
    }

    # разрежение по программам: где модель ошибается чаще всего
    usable = frame[frame.groupby("uuid").label.transform("max") == 1].copy()
    usable["hit1"] = 0
    for uid, idx in usable.groupby("uuid").groups.items():
        g = usable.loc[idx]
        best = g.sort_values("p_model", ascending=False, kind="mergesort").index[0]
        usable.loc[best, "hit1"] = 1
    per_prog = (usable[usable.label == 1].groupby("program_id")
                .agg(positives=("label", "size"), ranked_first=("hit1", "sum")))
    per_prog["hit_rate"] = (per_prog.ranked_first / per_prog.positives).round(4)
    report["hardest_programs"] = (per_prog.sort_values("hit_rate").head(10).round(4)
                                  .reset_index().to_dict("records"))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nOOF ROC-AUC = {report['pointwise']['roc_auc']:.4f} | AP = {report['pointwise']['average_precision']:.4f}")
    print("\nпопарное превосходство в пуле — главная метрика (0.5 = случайно):")
    for name, m in report["pool_auc"].items():
        print(f"  {name:12s} micro={m['micro']:.4f}  macro={m['macro']:.4f}  (программ {m['programs']})")

    print("\nrecall@1 — справочно, для многометки занижен:")
    for name, m in report["ranking"].items():
        print(f"  {name:12s} R@1={m['recall_at_1']:.4f}  R@3={m['recall_at_3']:.4f}  MRR={m['mrr']:.4f}")
    print("\nсамые сложные программы (доля позитивов, вставших на 1 место):")
    for r in report["hardest_programs"]:
        print(f"  {r['program_id']:6s} {r['hit_rate']:.3f}  (позитивов {r['positives']})")
    print(f"\n✅ отчёт: {out}")


if __name__ == "__main__":
    main()
