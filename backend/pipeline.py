"""Оркестратор: проводит анкету ученика через Шаги 4–12 (адаптировано под CSV-данные).

Шаги TF-IDF/векторизации здесь вырождены: роль «сходства текста» играет
req_coverage — пересечение тегов ученика с требованиями программы.

Итоговый скор = смесь двух источников:
  (1 - NEIGHBOR_BLEND) × модель на парах (студент, программа) из students.csv
+      NEIGHBOR_BLEND   × доля РЕАЛЬНЫХ учеников из students.csv, похожих на запрос
                         и фактически обучающихся на этой программе.
Вторая часть — это и есть «сравнение с реальными данными»: не с тегами программы,
а с живыми записями, у которых метка (program_id) известна из CSV.
"""

import time
from typing import List, Optional

from . import db
from .config import NEIGHBOR_BLEND, NEIGHBOR_K, TOP_N
from .schemas import (
    FeatureContribution,
    MatchMeta,
    MatchResponse,
    NeighborStudent,
    ProgramCard,
    StudentProfile,
)
from .services import neighbors as neighbors_service
from .services import ranking
from .services.features import pair_features, tag_gaps


def run_match(student: StudentProfile, exclude_uuid: Optional[str] = None) -> MatchResponse:
    t0 = time.perf_counter()
    programs = db.load_programs()
    model = ranking.get_model()

    profile = student.model_dump()
    similar = neighbors_service.find_similar(profile, k=NEIGHBOR_K, exclude_uuid=exclude_uuid)
    votes = neighbors_service.program_votes(similar)

    cards: List[ProgramCard] = []
    for p in programs:
        feats = pair_features(
            student_tags=student.program_tags,
            tier=student.education_tier,
            year=student.education_year,
            gpa=student.gpa,
            program_req=p["requirements"],
            min_gpa=float(p["minimum_admission_gpa"]),
        )
        model_score = model.predict_proba(feats)
        share = votes.get(p["program_id"], 0.0)
        support = sum(1 for n in similar if n["program_id"] == p["program_id"])

        score = round(
            (1.0 - NEIGHBOR_BLEND) * model_score + NEIGHBOR_BLEND * share, 4
        )
        matched, missing, extra = tag_gaps(student.program_tags, p["requirements"])

        cards.append(
            ProgramCard(
                program_id=p["program_id"],
                program_name=p["program_name"],
                skill_requirements=p["requirements"],
                minimum_admission_gpa=float(p["minimum_admission_gpa"]),
                match_score=score,
                match_percent=int(round(score * 100)),
                ranker=f"{model.name}+knn{NEIGHBOR_K}",
                matched_tags=matched,
                missing_tags=missing,
                extra_tags=extra,
                features=feats,
                explanation=[FeatureContribution(**c) for c in model.contributions(feats)],
                neighbor_support=support,
                neighbor_share=share,
            )
        )

    # Шаг 12: сортировка по скору соответствия, топ-N
    cards.sort(key=lambda c: (c.match_score, c.program_id), reverse=True)
    cards = cards[:TOP_N]

    meta = MatchMeta(
        ranker=f"{model.name}+knn{NEIGHBOR_K}",
        model_kind=model.kind,
        model_trained_on=getattr(model, "trained_on", None),
        students_in_dataset=len(neighbors_service.load_corpus()),
        programs_count=len(programs),
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        neighbor_k=len(similar),
        neighbor_blend=NEIGHBOR_BLEND,
        neighbors=[NeighborStudent(**n) for n in similar],
    )
    return MatchResponse(items=cards, meta=meta)
