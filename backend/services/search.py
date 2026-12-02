"""Шаги 7–8: поиск top-K кандидатов по косинусному сходству.

Роль «FAISS/pgvector» сейчас исполняет словарь {id: sim} из vectorizer.
Шаг 8: если после жёстких фильтров кандидатов меньше порога — ослабляем
фильтры по одному, пока не наберём достаточно (но не более одного прохода
на каждое правило).
"""

from typing import Dict, List, Tuple

from ..schemas import Filters

# Правила ослабления в порядке приоритета: (поле, «безопасное» значение).
_RELAX_RULES = (
    ("degree", "любая"),
    ("employment", "любая"),
    ("region", "любой"),
)


def _filters_pass(project: dict, f: Filters) -> bool:
    """Жёсткий фильтр: пересечение по фильтрам запроса."""
    f = f or Filters()
    if f.degree and f.degree != "любая":
        allowed = set(project.get("degrees") or []) | {"любая"}
        if f.degree not in allowed:
            return False
    if f.region and f.region != "любой" and project.get("region") not in (None, "", "любой", f.region):
        return False
    if f.employment and f.employment != "любая" and project.get("employment") not in (None, "", "любая", f.employment):
        return False
    return True


def find_candidates(
    projects: List[dict],
    filters: Filters,
    sims: Dict[int, float],
    top_k: int,
    min_k: int,
    sim_floor: float,
) -> Tuple[List[Tuple[dict, float]], List[str]]:
    """Возвращает [(проект, сходство)], отсортированных по убыванию сходства.

    Второй элемент — список применённых ослаблений (для meta.relaxed_filters).
    """
    relaxed: List[str] = []

    def _pick(f: Filters) -> List[Tuple[dict, float]]:
        picked = [
            (p, sims.get(p["id"], 0.0))
            for p in projects
            if sims.get(p["id"], 0.0) >= sim_floor and _filters_pass(p, f)
        ]
        picked.sort(key=lambda x: x[1], reverse=True)
        return picked[:top_k]

    active = Filters(**(filters.model_dump() if filters else {}))
    candidates = _pick(active)

    # Шаг 8: K >= порога? Если нет — ослабляем фильтры по одному.
    while len(candidates) < min_k:
        applied = False
        for field, relaxed_value in _RELAX_RULES:
            current = getattr(active, field)
            if current is not None and current not in (None, "", relaxed_value):
                setattr(active, field, relaxed_value)
                relaxed.append(f"фильтр «{field}» ослаблен до «{relaxed_value}»")
                candidates = _pick(active)
                applied = True
                break
        if not applied or len(candidates) >= min_k:
            break

    return candidates, relaxed
