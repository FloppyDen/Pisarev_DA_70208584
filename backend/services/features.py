"""Шаг 9: признаки пары (запрос ученика, проект) — аналог истории с резюме.

Формирует словарь признаков для ранжирования (Шаг 10) и списки
совпавших/недостающих навыков для карточки (Шаг 12).
"""

from typing import Dict, List, Tuple

from ..schemas import SearchRequest
from . import text as text_service

SKILL_MATCH_FLOOR = 30  # навык считается «подтянуть легко», если ниже требуемого не более чем на столько


def _norm_items(items: List[str]) -> List[str]:
    return [i.strip().lower() for i in items if i and i.strip()]


def skill_match(student: Dict[str, int], required: Dict[str, int]) -> Tuple[float, List[dict], List[dict]]:
    """Покрытие требуемых навыков учеником с учётом важности (0..1).

    matched  — навыки, где оценка ученика достаточно близка к требуемой;
    missing  — что реально нужно подтянуть (для итоговой карточки).
    """
    if not required:
        return 1.0, [], []

    total_weight = 0.0
    covered = 0.0
    matched: List[dict] = []
    missing: List[dict] = []

    for name, importance in required.items():
        name_l = name.strip().lower()
        total_weight += max(importance, 1)

        student_score = 0
        for s_name, s_score in student.items():
            if s_name.strip().lower() == name_l:
                student_score = s_score
                break

        if student_score >= importance:
            covered += max(importance, 1)
            matched.append({"name": name, "student": student_score, "required": importance})
        elif importance - student_score <= SKILL_MATCH_FLOOR:
            covered += max(importance, 1) * 0.6   # почти есть — частичное покрытие
            matched.append({"name": name, "student": student_score, "required": importance})
        else:
            missing.append({"name": name, "student": student_score, "required": importance})

    score = covered / total_weight if total_weight else 0.0
    return round(min(score, 1.0), 4), matched, missing


def keyword_overlap(query_keywords: List[str], project_keywords: List[str]) -> float:
    """Доля ключевых слов запроса, найденных в проекте (0..1)."""
    if not query_keywords:
        return 0.0
    q = {k.lower().strip() for k in query_keywords}
    p = " ".join(_norm_items(project_keywords))
    hit = sum(1 for k in q if k in p)
    return round(hit / len(q), 4)


def competency_overlap(skills: Dict[str, int], competencies: List[str]) -> float:
    """Пересечение навыков ученика с тегами-компетенциями проекта (0..1)."""
    comps = _norm_items(competencies)
    if not comps or not skills:
        return 0.0
    own = {s.strip().lower() for s in skills}
    hit = sum(1 for c in comps if c in own)
    return round(hit / len(comps), 4)


def field_match(query_field: str | None, project_field: str) -> float:
    """Совпадение области науки: 1 — точное, 0.5 — обе заданы и разные, 0 — не задана."""
    q = (query_field or "").strip().lower()
    p = (project_field or "").strip().lower()
    if not q or not p:
        return 0.0
    return 1.0 if q == p else 0.5


def extract_features(
    request: SearchRequest, project: dict, text_sim: float
) -> Tuple[Dict[str, float], List[dict], List[dict]]:
    """Все признаки пары + списки навыков. Вход для ранжирования (Шаг 10)."""
    sm, matched, missing = skill_match(request.skills, project.get("required_skills") or {})
    feats = {
        "text_sim": round(max(0.0, min(1.0, text_sim)), 4),
        "skill_match": sm,
        "keyword_overlap": keyword_overlap(request.keywords, project.get("keywords") or []),
        "competency_overlap": competency_overlap(request.skills, project.get("competencies") or []),
        "field_match": field_match(request.science_field, project.get("science_field", "")),
    }
    return feats, matched, missing


def vocabularies() -> Dict[str, list]:
    """Справочник слов запроса для отладки/проверки предобработки."""
    return {"stopwords_len": len(text_service._STOPWORDS)}
