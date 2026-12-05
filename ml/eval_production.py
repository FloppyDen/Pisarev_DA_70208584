#!/usr/bin/env python3
"""Оценка в боевом сценарии: ранжируются все программы справочника.

``ml/eval_pairs.py`` меряет качество внутри размеченных пар. Здесь проверяется
то, что видит пользователь: анкета -> полный список программ -> попала ли
подходящая в топ-1 / топ-3 / топ-10.

Две цифры, которые надо различать:

* **среди учеников, у которых есть подходящая программа** — сколько получили её
  на первом месте. Оптимистичная оценка;
* **по всем ученикам** — неразмеченное считается промахом. Пессимистичный пол:
  в датасете есть ученики без единой подходящей программы по построению, и
  «промах» для них ничего не значит.

Запуск::

    python ml/eval_production.py
    python ml/eval_production.py --model ml/model/ranker.joblib --out /tmp/r.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.services.features import FEATURES, pair_features  # noqa: E402

PAIRS_CSV = ROOT / "ml" / "incoming" / "pairs_adapted.csv"
PROGRAMS_CSV = ROOT / "backend" / "data" / "programs.csv"
MODEL_FILE = ROOT / "ml" / "model" / "ranker.joblib"
OUT = ROOT / "ml" / "experiments" / "eval_production.json"


def load_pipeline(path: Path):
    import joblib

    payload = joblib.load(path)
    if isinstance(payload, dict):          # формат GradientBoostingModel
        return payload["pipeline"], payload.get("name", "gbm")
    return payload, "pipeline"


def build_full_pool(profiles: pd.DataFrame, programs: pd.DataFrame):
    """Признаки для всех пар «ученик × программа»."""
    t0 = time.time()
    meta, rows = [], []
    prog_rows = list(programs.itertuples(index=False))
    for r in profiles.itertuples(index=False):
        tags = str(r.program_tags).split("|")
        for p in prog_rows:
            rows.append(pair_features(
                student_tags=tags, tier=r.education_tier, year=int(r.education_year),
                gpa=float(r.gpa), program_req=p.req,
                min_gpa=float(p.minimum_admission_gpa)))
            meta.append((r.uuid, p.program_id))
    M = pd.DataFrame(meta, columns=["uuid", "program_id"])
    X = np.array([[d[f] for f in FEATURES] for d in rows], dtype=float)
    print(f"  признаков для {len(X)} пар за {time.time() - t0:.1f} с")
    return M, X


def topk_hits(M: pd.DataFrame, pos_map: dict, k: int, rankcol: str = "rank") -> float:
    """Доля учеников (с подходящей программой), у кого в топ-k есть позитив."""
    sub = M[(M[rankcol] <= k) & M.uuid.isin(pos_map)]
    g = sub.groupby("uuid").program_id.apply(list)
    return sum(bool(pos_map[u] & set(v)) for u, v in g.items()) / len(pos_map)


def main() -> None:
    ap = argparse.ArgumentParser(description="Оценка на полной выдаче")
    ap.add_argument("--model", default=str(MODEL_FILE))
    ap.add_argument("--pairs", default=str(PAIRS_CSV))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    pairs = pd.read_csv(args.pairs)
    if "student_uuid" in pairs.columns and "uuid" not in pairs.columns:
        pairs = pairs.rename(columns={"student_uuid": "uuid"})
    pairs = pairs[["uuid", "education_tier", "education_year", "gpa",
                   "program_tags", "program_id", "label"]]
    programs = pd.read_csv(PROGRAMS_CSV)
    programs["req"] = programs.skill_requirements.str.split("|")
    pipe, model_name = load_pipeline(Path(args.model))
    print(f"модель: {model_name} | программ: {len(programs)} | признаков: {len(FEATURES)}")

    profiles = pairs.drop_duplicates("uuid")[
        ["uuid", "education_tier", "education_year", "gpa", "program_tags"]]
    print(f"учеников: {len(profiles)} | пар в полном пуле: {len(profiles) * len(programs)}")

    M, X = build_full_pool(profiles, programs)
    t0 = time.time()
    M["p"] = pipe.predict_proba(X)[:, 1]
    print(f"  предсказание за {time.time() - t0:.1f} с")

    pos_map = (pairs[pairs.label == 1].groupby("uuid").program_id.apply(set).to_dict())
    lab_map = pairs.set_index(["uuid", "program_id"]).label

    M["rank"] = M.groupby("uuid")["p"].rank(ascending=False, method="first")

    top1 = M[M["rank"] == 1]
    labelled = pd.Series(
        [lab_map.get((u, p), np.nan) for u, p in zip(top1.uuid, top1.program_id)],
        index=top1.index)

    report = {
        "model": model_name,
        "students": int(len(profiles)),
        "students_with_match": len(pos_map),
        "students_without_match": int(len(profiles) - len(pos_map)),
        "programs": int(len(programs)),
        "pairs_scored": int(len(M)),
        "accuracy_matchable": {f"top{k}": round(topk_hits(M, pos_map, k), 4)
                               for k in (1, 3, 5, 10)},
        "top1_over_all_students": round(float((labelled == 1).mean()), 4),
        "top1_labeled_share": round(float(labelled.notna().mean()), 4),
    }

    # базлайн «покрытие тегов» на том же полном пуле
    req_s = dict(zip(programs.program_id, programs.req))
    tag = dict(zip(profiles.uuid, profiles.program_tags))
    M["cov"] = [len(set(str(tag[u]).split("|")) & set(req_s[p])) / max(len(req_s[p]), 1)
                for u, p in zip(M.uuid, M.program_id)]
    M["rank_cov"] = M.groupby("uuid")["cov"].rank(ascending=False, method="first")
    report["coverage_baseline"] = {
        f"top{k}": round(topk_hits(M, pos_map, k, "rank_cov"), 4) for k in (1, 3, 5, 10)}

    # разрезы по GPA и уровню
    sub = top1[["uuid", "program_id"]].merge(
        profiles[["uuid", "gpa", "education_tier"]], on="uuid")
    sub["ok"] = [p in pos_map[u] if u in pos_map else np.nan
                 for u, p in zip(sub.uuid, sub.program_id)]
    j = sub[sub.ok.notna()]
    j = j.assign(band=pd.cut(j.gpa, [0, 3.0, 3.5, 4.01], labels=["<3.0", "3.0-3.5", ">3.5"]))
    report["by_gpa"] = {str(b): round(float(g.ok.mean()), 4)
                        for b, g in j.groupby("band", observed=True)}
    report["by_tier"] = {t: round(float(g.ok.mean()), 4)
                         for t, g in j.groupby("education_tier")}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'=' * 66}")
    print(f"TOP-K среди учеников с подходящей программой ({len(pos_map)}):")
    for k, v in report["accuracy_matchable"].items():
        cov = report["coverage_baseline"][k]
        print(f"  {k:6s}  модель {v:6.2%}   покрытие тегов {cov:6.2%}   Δ {v - cov:+.2%}")
    print(f"\nпо всем {len(profiles)} ученикам (неразмеченное = промах):")
    print(f"  {report['top1_over_all_students']:6.2%}")
    print(f"  без подходящей программы вовсе: {report['students_without_match']} "
          f"({report['students_without_match'] / len(profiles):.1%})")
    print("\nпо GPA:", ", ".join(f"{k} {v:.1%}" for k, v in report["by_gpa"].items()))
    print("по уровню:", ", ".join(f"{k} {v:.1%}" for k, v in report["by_tier"].items()))
    print(f"\nотчёт: {out}")


if __name__ == "__main__":
    main()
