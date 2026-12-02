"""Оркестратор: проводит запрос через Шаги 4–12 диаграммы.

Вызывается из POST /api/search (backend/main.py).
"""

import time
from typing import List

from . import db
from .config import MIN_K_THRESHOLD, SIMILARITY_FLOOR, TOP_K_RECALL, TOP_N_FINAL
from .schemas import (
    FeatureContribution,
    MatchedProject,
    SearchMeta,
    SearchRequest,
    SearchResponse,
    SkillMatchInfo,
)
from .services import features, postprocess, ranking, vectorizer
from .services import search as search_service


def run_search(request: SearchRequest) -> SearchResponse:
    t0 = time.perf_counter()
    projects = db.load_projects()

    # Шаги 4–5: предобработка и векторизация запроса.
    # Шаг 6: векторный индекс по корпусу уже построен при старте сервиса.
    q_text = vectorizer.query_text(request.query_topic, request.keywords)
    sims = vectorizer.get_similarities(q_text)

    # Шаги 7–8: top-K кандидатов по косинусу; при нехватке — ослабление фильтров.
    candidates, relaxed = search_service.find_candidates(
        projects,
        request.filters,
        sims,
        top_k=TOP_K_RECALL,
        min_k=MIN_K_THRESHOLD,
        sim_floor=SIMILARITY_FLOOR,
    )

    # Шаги 9–10: признаки пары (ученик, проект) и оценка релевантности 0..1.
    ranker = ranking.get_ranker()  # активная модель (Шаг 16: подменяется после дообучения)
    scored: List[dict] = []
    for project, sim in candidates:
        feats, matched, missing = features.extract_features(request, project, sim)
        scored.append(
            {
                "project": project,
                "feats": feats,
                "score": ranker.rank(feats),
                "contribs": ranker.contributions(feats),
                "matched": matched,
                "missing": missing,
                "sim": sim,
            }
        )

    # Шаг 11: пост-фильтры и бизнес-правила (доступность и т.п.).
    scored, dropped_closed = postprocess.apply_business_rules(scored)

    # Шаг 12: финальный топ-N + объяснения (вклад признаков).
    top = postprocess.build_top_n(scored, TOP_N_FINAL)

    items = [
        MatchedProject(
            project_id=s["project"]["id"],
            title=s["project"]["title"],
            description=s["project"].get("description", ""),
            science_field=s["project"].get("science_field", ""),
            keywords=s["project"].get("keywords", []),
            region=s["project"].get("region", ""),
            employment=s["project"].get("employment", ""),
            degrees=s["project"].get("degrees", []),
            is_open=s["project"].get("is_open", True),
            match_score=round(s["score"], 4),
            match_percent=int(round(s["score"] * 100)),
            text_similarity=round(s["sim"], 4),
            skill_match_score=s["feats"]["skill_match"],
            matched_skills=[SkillMatchInfo(**m) for m in s["matched"]],
            missing_skills=[SkillMatchInfo(**m) for m in s["missing"]],
            explanation=[FeatureContribution(**c) for c in s["contribs"]],
        )
        for s in top
    ]

    meta = SearchMeta(
        candidates_found=len(candidates),
        relaxed_filters=relaxed,
        dropped_closed=dropped_closed,
        ranker=ranker.name,
        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
    return SearchResponse(items=items, meta=meta)
