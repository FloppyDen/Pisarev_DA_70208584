"""Шаг 9 диаграммы: признаки пары (ученик, НИР).

Признаки вычисляются ТОЛЬКО из полей датасетов:
  ученик   — education_tier, education_year, gpa, program_tags
  программа — skill_requirements, minimum_admission_gpa

Один и тот же код используется при обучении (ml/dataset.py) и в рантайме
(backend/pipeline.py), чтобы train/serve не разъехались.

Про семантический маппинг тегов (backend/services/tagmap.py). Замеры на корпусе
700 анкет (ml/ablation.py, ml/eval_tagmap.py) показали: добавлять «мягкое»
покрытие к точному НЕЛЬЗЯ — косвенный тег с несколькими концептами набирает
больше массы, чем одно точное совпадение, и Recall@1 падает с 0.9700 до 0.9643.
Поэтому семантика включена как строгий fallback: признак semantic_fallback
ненулевой только там, где точное покрытие равно нулю, то есть где профиль
студента вообще не пересекается со словарём требований. На текущем корпусе
таких анкет 0 из 700 (у каждой есть канонический тег), поэтому признак —
константа и на ранжирование не влияет; он страхует импорт новых данных, где
студент может описать интересы только доменными тегами.
"""

from typing import Dict, List, Tuple

from . import tagmap

TIERS = {"undergraduate": 0.0, "graduate": 0.5, "postgraduate": 1.0}

# Порядок признаков фиксирован: он же — колонки обучающего датасета.
FEATURES = (
    "req_coverage",       # доля требований программы, покрытых тегами ученика (точно)
    "tags_precision",     # доля тегов ученика, попавших в требования программы (точно)
    "semantic_fallback",  # покрытие по карте синонимов, ТОЛЬКО если точное = 0
    "gpa_margin",         # запас GPA до порога, нормированный и обрезанный в [-1, 1]
    "gpa_ok",             # 1.0, если gpa >= minimum_admission_gpa
    "year_norm",          # курс / 4
    "tier_ordinal",       # уровень образования 0..1
)

GPA_MARGIN_SCALE = 0.5  # ±0.5 балла GPA — насыщение признака gpa_margin


def semantic_fallback(student_tags: List[str], program_req: List[str]) -> float:
    """Покрытие по карте синонимов — но только когда точное покрытие нулевое.

    Возвращает 0.0 для обычных анкет: там точное совпадение уже несёт сигнал,
    и подмешивать к нему семантику означало бы размывать его.
    """
    s = {t.strip().lower() for t in student_tags if t and t.strip()}
    r = {t.strip().lower() for t in program_req if t and t.strip()}
    if not r or s & r:
        return 0.0
    return tagmap.coverage(s, r)


def pair_features(
    student_tags: List[str],
    tier: str,
    year: int,
    gpa: float,
    program_req: List[str],
    min_gpa: float,
) -> Dict[str, float]:
    """Вектор признаков пары (ученик, программа)."""
    s = {t.strip().lower() for t in student_tags if t and t.strip()}
    r = {t.strip().lower() for t in program_req if t and t.strip()}

    inter = s & r
    req_coverage = len(inter) / len(r) if r else 0.0
    tags_precision = len(inter) / len(s) if s else 0.0
    margin = max(-1.0, min(1.0, (gpa - min_gpa) / GPA_MARGIN_SCALE))

    return {
        "req_coverage": round(req_coverage, 4),
        "tags_precision": round(tags_precision, 4),
        "semantic_fallback": round(semantic_fallback(s, r), 4),
        "gpa_margin": round(margin, 4),
        "gpa_ok": 1.0 if gpa >= min_gpa else 0.0,
        "year_norm": round(year / 4.0, 4),
        "tier_ordinal": TIERS.get(tier, 0.0),
    }


def tag_gaps(
    student_tags: List[str], program_req: List[str]
) -> Tuple[List[str], List[str], List[str]]:
    """Совпавшие / недостающие / смежные теги для карточки результата."""
    s = {t.strip().lower() for t in student_tags if t and t.strip()}
    r = {t.strip().lower() for t in program_req if t and t.strip()}
    matched = sorted(s & r)
    missing = sorted(r - s)
    extra = sorted(s - r)
    return matched, missing, extra
