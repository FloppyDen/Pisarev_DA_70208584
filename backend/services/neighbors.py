"""Сравнение с РЕАЛЬНЫМИ учениками из students.csv (а не с требованиями программы).

Зачем: до этого скор считался только как «насколько теги ученика покрывают
теги программы». Такой скор не знает, с кем ученика реально сравнивать.
Здесь мы берём настоящие записи из CSV и ищем k ближайших реальных учеников,
показывая, на каких программах они фактически учатся.

Метрика похожести (0..1):
    0.55 * jaccard(tags)      — пересечение профилей
    0.20 * cosine(tags)       — близость при разном размере набора
    0.15 * gpa_closeness      — 1 - |Δgpa| / 1.0
    0.05 * same_tier
    0.05 * same_year

Важно: при запросе, собранном из строки датасета, саму эту строку надо
исключать (exclude_uuid), иначе ближайшим «соседом» окажется сам ученик
и сравнение выродится в тавтологию.
"""

import threading
from typing import Dict, List, Optional

import pandas as pd

from ..config import NEIGHBOR_K, STUDENTS_CSV

_cache: Dict[str, object] = {}
_lock = threading.Lock()

W_JACCARD = 0.55
W_COSINE = 0.20
W_GPA = 0.15
W_TIER = 0.05
W_YEAR = 0.05


def _norm(tags) -> set:
    if isinstance(tags, str):
        tags = tags.split("|")
    return {str(t).strip().lower() for t in tags if str(t).strip()}


def load_corpus() -> List[dict]:
    """Все реальные ученики из students.csv (кэш)."""
    if "corpus" not in _cache:
        with _lock:
            if "corpus" not in _cache:
                if not STUDENTS_CSV.exists():
                    _cache["corpus"] = []
                else:
                    df = pd.read_csv(STUDENTS_CSV)
                    df["tags"] = df.program_tags.fillna("").apply(_norm)
                    _cache["corpus"] = df.to_dict("records")
    return _cache["corpus"]  # type: ignore[return-value]


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def similarity(a: dict, b: dict) -> float:
    """Похожесть двух профилей 0..1. a — запрос, b — строка из CSV."""
    sa = a["tags"] if isinstance(a["tags"], set) else _norm(a["tags"])
    sb = b["tags"] if isinstance(b["tags"], set) else _norm(b["tags"])

    union = sa | sb
    jaccard = len(sa & sb) / len(union) if union else 0.0
    denom = (len(sa) ** 0.5) * (len(sb) ** 0.5)
    cosine = len(sa & sb) / denom if denom else 0.0

    gpa_close = max(0.0, 1.0 - abs(float(a["gpa"]) - float(b["gpa"])) / 1.0)
    same_tier = 1.0 if a["education_tier"] == b["education_tier"] else 0.0
    same_year = 1.0 if int(a["education_year"]) == int(b["education_year"]) else 0.0

    return round(
        W_JACCARD * jaccard
        + W_COSINE * cosine
        + W_GPA * gpa_close
        + W_TIER * same_tier
        + W_YEAR * same_year,
        4,
    )


def find_similar(
    profile: dict,
    k: int = NEIGHBOR_K,
    exclude_uuid: Optional[str] = None,
) -> List[dict]:
    """k ближайших реальных учеников к профилю запроса."""
    query = {
        "tags": _norm(profile.get("program_tags", [])),
        "gpa": float(profile.get("gpa", 0.0)),
        "education_tier": str(profile.get("education_tier", "")).lower(),
        "education_year": int(profile.get("education_year", 0)),
    }

    scored = []
    for rec in load_corpus():
        if exclude_uuid and rec.get("uuid") == exclude_uuid:
            continue
        scored.append(
            {
                "uuid": rec["uuid"],
                "program_id": rec["program_id"],
                "education_tier": rec["education_tier"],
                "education_year": int(rec["education_year"]),
                "gpa": float(rec["gpa"]),
                "program_tags": sorted(rec["tags"]),
                "similarity": similarity(query, rec),
                "shared_tags": sorted(query["tags"] & rec["tags"]),
            }
        )

    scored.sort(key=lambda r: (-r["similarity"], r["uuid"]))
    return scored[:k]


def program_votes(neighbors: List[dict]) -> Dict[str, float]:
    """Доля соседей, которые реально учатся на каждой программе (0..1)."""
    if not neighbors:
        return {}
    counts: Dict[str, int] = {}
    for n in neighbors:
        counts[n["program_id"]] = counts.get(n["program_id"], 0) + 1
    total = len(neighbors)
    return {pid: round(c / total, 4) for pid, c in counts.items()}


def evaluate_leave_one_out(k: int = NEIGHBOR_K) -> dict:
    """Честная проверка на реальных строках: убрать ученика и предсказать его программу.

    Это НЕ обучение на метках — просто голосование похожих записей.
    Если данные информативны, доля верных ответов будет заметно ниже 1.0.
    """
    corpus = load_corpus()
    if not corpus:
        return {"students": 0, "neighbor_recall_at_1": 0.0, "k": k}

    hit1 = hit3 = 0
    for rec in corpus:
        profile = {
            "program_tags": list(rec["tags"]),
            "gpa": rec["gpa"],
            "education_tier": rec["education_tier"],
            "education_year": rec["education_year"],
        }
        nb = find_similar(profile, k=k, exclude_uuid=rec["uuid"])
        votes = program_votes(nb)
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        truth = rec["program_id"]
        if ranked and ranked[0][0] == truth:
            hit1 += 1
        if truth in [pid for pid, _ in ranked[:3]]:
            hit3 += 1

    n = len(corpus)
    return {
        "students": n,
        "k": k,
        "neighbor_recall_at_1": round(hit1 / n, 4),
        "neighbor_recall_at_3": round(hit3 / n, 4),
        "baseline_random_at_1": round(1 / max(1, len({r['program_id'] for r in corpus})), 4),
    }
