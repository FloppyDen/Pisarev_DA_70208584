"""Семантический маппинг тегов профиля на концепты требований программ.

Задача. В корпусе (700 анкет) 46 атомарных тегов, а у программ — 29 концептов
требований. Пересечение — 29 тегов; остальные 17 (_leadership_, _art_, _gaming_,
_languages_, _hardware_ и т.д.) при точном сравнении множеств **не видны модели
вообще**: 458 из 1781 упоминаний (25.7%) выбрасывались, хотя профиль студента
на них опирается. Студент с тегом `hardware` и студент вообще без тегов давали
одинаковый req_coverage по EE210 — это потеря сигнала, а не «строгость».

Решение. Карта синонимов `backend/data/tag_map.json`: доменный тег -> концепты
требований с весами. Тег раскрывается в взвешенный вектор концептов, поэтому
совпадение становится градуированным, а не бинарным.

Почему именно так, а не эмбеддинги:
  * словарь крошечный и закрытый (46 тегов), обучать/скачивать модель не нужно;
  * веса объяснимы: в карточке результата видно «art ≈ design (0.8)» — это можно
    показать студенту и защитить перед комиссией;
  * нет утечки train/serve — одна и та же карта используется в ml/ и backend/.

Модуль намеренно не импортирует backend.db / backend.config: он используется и
скриптами обучения (ml/*), где пакет backend может не стоять на sys.path.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Set

TAG_MAP_FILE = Path(__file__).resolve().parent.parent / "data" / "tag_map.json"

# Минимальный вес отдельного концепта: ниже — считаем шумом.
MIN_WEIGHT = 0.2
# Якорь: тег активен, только если у него есть концепт не слабее этого порога.
# Проверено абляцией (ml/ablation.py): теги без якоря снижали Recall@1 на 0.6 п.п.,
# потому что давали одинаковый вклад всем 10 программам сразу.
ANCHOR_WEIGHT = 0.5


def _norm(tags: Iterable[str]) -> Set[str]:
    return {t.strip().lower() for t in tags if t and t.strip()}


@lru_cache(maxsize=8)
def _load(path: str, mtime: float) -> Dict[str, Dict[str, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, float]] = {}
    for tag, concepts in data.get("aliases", {}).items():
        clean = {
            c.strip().lower(): round(float(w), 3)
            for c, w in concepts.items()
            if float(w) >= MIN_WEIGHT
        }
        # Правило якоря: тег без сильного концепта не активируем, даже если он
        # остался в JSON по недосмотру.
        if clean and max(clean.values()) >= ANCHOR_WEIGHT:
            out[tag.strip().lower()] = clean
    return out


def aliases() -> Dict[str, Dict[str, float]]:
    """Карта синонимов; перечитывается при изменении файла (без рестарта API)."""
    if not TAG_MAP_FILE.exists():
        return {}
    return _load(str(TAG_MAP_FILE), TAG_MAP_FILE.stat().st_mtime)


def excluded() -> Dict[str, str]:
    """Теги, сознательно не попавшие в карту, с причинами (для отчёта и тестов)."""
    if not TAG_MAP_FILE.exists():
        return {}
    data = json.loads(TAG_MAP_FILE.read_text(encoding="utf-8"))
    active = aliases()
    return {
        t.lower(): reason
        for t, reason in data.get("excluded", {}).items()
        if t.lower() not in active
    }


def concept_vector(tags: Iterable[str]) -> Dict[str, float]:
    """Теги профиля -> взвешенный вектор концептов (агрегация max).

    Тег, которого нет в карте, остаётся сам собой с весом 1.0 — так точные
    совпадения сохраняют прежний вес и маппинг ничего не «размывает».
    """
    table = aliases()
    vec: Dict[str, float] = {}
    for tag in _norm(tags):
        targets = table.get(tag) or {tag: 1.0}
        for concept, weight in targets.items():
            if weight > vec.get(concept, 0.0):
                vec[concept] = weight
    return vec


def coverage(student_tags: Iterable[str], program_req: Iterable[str]) -> float:
    """Доля требований программы, покрытых тегами студента с учётом синонимов."""
    req = _norm(program_req)
    if not req:
        return 0.0
    vec = concept_vector(student_tags)
    return round(sum(vec.get(c, 0.0) for c in req) / len(req), 4)


def precision(student_tags: Iterable[str], program_req: Iterable[str]) -> float:
    """Доля смысловой «массы» профиля, попавшая в требования программы."""
    req = _norm(program_req)
    vec = concept_vector(student_tags)
    total = sum(vec.values())
    if not total:
        return 0.0
    return round(sum(v for c, v in vec.items() if c in req) / total, 4)


def semantic_matches(student_tags: Iterable[str], program_req: Iterable[str]) -> List[dict]:
    """Совпадения, полученные ТОЛЬКО через карту (тег не равен требованию буквально).

    Для объяснения в карточке: [{"tag": "art", "requirement": "design", "weight": 0.8}]
    """
    req = _norm(program_req)
    table = aliases()
    rows: List[dict] = []
    for tag in sorted(_norm(student_tags)):
        if tag in req:                      # точное совпадение — не семантика
            continue
        for concept, weight in sorted((table.get(tag) or {}).items()):
            if concept in req:
                rows.append({"tag": tag, "requirement": concept, "weight": weight})
    rows.sort(key=lambda r: (-r["weight"], r["tag"]))
    return rows


def unmatched_vocabulary(vocabulary: Iterable[str], requirement_atoms: Iterable[str]) -> List[str]:
    """Теги словаря, которых нет ни в карте, ни в требованиях программ.

    Это «слепые зоны»: новая анкета принесла тег, о котором система ничего не
    знает. Используется отчётом и тестом, чтобы дырки не копились молча.
    """
    table = aliases()
    req = _norm(requirement_atoms)
    return sorted(t for t in _norm(vocabulary) if t not in req and t not in table)
