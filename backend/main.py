"""Точка входа FastAPI (Шаги 3, 13, 15).

Запуск (из корня проекта):
    uvicorn backend.main:app --reload --port 8000

Swagger UI: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import db, pipeline
from .config import API_DESCRIPTION, API_TITLE, API_VERSION
from .schemas import (
    DEGREES,
    EMPLOYMENTS,
    REGIONS,
    SCIENCE_FIELDS,
    FeedbackRequest,
    SearchRequest,
    SearchResponse,
)
from .services import vectorizer


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Шаг 6: строим векторный индекс по корпусу при старте сервиса
    projects = db.load_projects()
    vectorizer.build_index(projects)
    yield


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

# Streamlit ходит на бэкенд серверным кодом (requests), поэтому CORS не обязателен,
# но пригодится, если позже появится браузерный клиент.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["service"])
def health() -> dict:
    """Проверка живости + размер индекса."""
    return {"status": "ok", "version": API_VERSION, "projects_indexed": vectorizer.index_size()}


@app.get("/api/meta", tags=["service"])
def meta() -> dict:
    """Справочники для формы клиента (Шаг 1)."""
    return {
        "science_fields": list(SCIENCE_FIELDS),
        "degrees": list(DEGREES),
        "regions": list(REGIONS),
        "employments": list(EMPLOYMENTS),
    }


@app.get("/api/projects", tags=["db"])
def projects() -> list:
    """Дамп БД проектов — для отладки и сверки данных."""
    return db.load_projects()


@app.post("/api/search", response_model=SearchResponse, tags=["search"])
def search(request: SearchRequest) -> SearchResponse:
    """Шаги 4–12: полный конвейер подбора под профиль ученика."""
    try:
        return pipeline.run_search(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/feedback", tags=["feedback"])
def feedback(payload: FeedbackRequest) -> dict:
    """Шаг 15: сохраняем оценку релевантности для будущего дообучения (Шаг 16)."""
    db.append_feedback(payload.model_dump())
    return {"ok": True, "stats": db.feedback_stats()}


@app.get("/api/feedback/stats", tags=["feedback"])
def feedback_stats() -> dict:
    """Сколько размеченных пар уже накоплено."""
    return db.feedback_stats()
