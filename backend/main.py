"""BACKEND: HTTP-API НИР Matcher.

Только маршруты и валидация входа. Логики матчинга здесь нет — каждый
маршрут вызывает сервисный слой (`pipeline`, `db`, `ranking`) и возвращает
результат. Модель backend читает с диска, но никогда не пишет: обучение
живёт отдельно, в `ml/train.py`.

Запуск (из корня проекта):
    python app.py api                  # рекомендовано
    uvicorn backend.main:app --reload --port 8000

Swagger: http://localhost:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import admin, db, pipeline
from .config import API_DESCRIPTION, API_TITLE, API_VERSION, METRICS_FILE, STUDENTS_CSV
from .schemas import FeedbackRequest, MatchRequest, MatchResponse, TrainInfo
from .services import neighbors, ranking


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.load_programs()                      # БД программ в кэш
    db.load_tag_vocabulary()                # словарь тегов для формы
    model_name = ranking.registry.load_from_disk()   # ML-модель с диска
    print(f"[startup] active ranker: {model_name}")
    yield


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Управление данными и версиями моделей живёт отдельным роутером: маршрутов там
# больше, чем во всём остальном API, и держать их здесь означало бы превратить
# основной файл в свалку.
app.include_router(admin.router)


@app.get("/api/health", tags=["service"])
def health() -> dict:
    model = ranking.get_model()
    return {
        "status": "ok",
        "version": API_VERSION,
        "ranker": model.name,
        "model_kind": model.kind,
        "programs": len(db.load_programs()),
        "tags": len(db.load_tag_vocabulary()),
    }


@app.get("/api/meta", tags=["service"])
def meta() -> dict:
    """Справочники для формы опроса: только поля из датасета студентов."""
    return {
        "tiers": ["undergraduate", "graduate", "postgraduate"],
        "years": [1, 2, 3, 4],
        "tags": db.load_tag_vocabulary(),
        "programs": [
            {"program_id": p["program_id"], "program_name": p["program_name"]}
            for p in db.load_programs()
        ],
    }


@app.get("/api/students", tags=["service"])
def students() -> dict:
    """Реальные записи из students.csv — для выбора профиля и для сравнения."""
    corpus = neighbors.load_corpus()
    names = {p["program_id"]: p["program_name"] for p in db.load_programs()}
    return {
        "count": len(corpus),
        "source": str(STUDENTS_CSV),
        "items": [
            {
                "uuid": r["uuid"],
                "program_id": r["program_id"],
                "program_name": names.get(r["program_id"], r["program_id"]),
                "education_tier": r["education_tier"],
                "education_year": int(r["education_year"]),
                "gpa": float(r["gpa"]),
                "program_tags": sorted(r["tags"]),
            }
            for r in corpus
        ],
    }


@app.post("/api/match", response_model=MatchResponse, tags=["match"])
def match(request: MatchRequest) -> MatchResponse:
    """Шаги 4–12: оценка соответствия ученика каждой НИР-программе."""
    return pipeline.run_match(request.student, exclude_uuid=request.exclude_uuid)


@app.post("/api/feedback", tags=["feedback"])
def feedback(payload: FeedbackRequest) -> dict:
    """Шаг 15: оценка релевантности — топливо для дообучения (Шаг 16)."""
    record = {
        "program_id": payload.program_id,
        "relevant": payload.relevant,
        "comment": payload.comment,
    }
    if payload.student is not None:
        record["student"] = payload.student.model_dump()
    db.append_feedback(record)
    return {"ok": True, "stats": db.feedback_stats()}


@app.get("/api/feedback/stats", tags=["feedback"])
def feedback_stats() -> dict:
    return db.feedback_stats()


@app.get("/api/model/info", tags=["model"])
def model_info() -> dict:
    """Какая модель активна, когда обучена, метрики."""
    model = ranking.get_model()
    info = {
        "name": model.name,
        "kind": model.kind,
        "trained_on": getattr(model, "trained_on", None),
    }
    if METRICS_FILE.exists():
        import json

        info["metrics"] = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        info["metrics_path"] = str(METRICS_FILE)
    if STUDENTS_CSV.exists():
        info["students_csv"] = str(STUDENTS_CSV)
        with STUDENTS_CSV.open(encoding="utf-8") as fh:
            info["students_in_dataset"] = sum(1 for _ in fh) - 1
    return info


@app.post("/api/model/reload", tags=["model"])
def model_reload() -> dict:
    """Шаг 16: перезагрузить модель с диска (после переобучения)."""
    name = ranking.registry.load_from_disk()
    if name == "heuristic-linear-v1":
        raise HTTPException(
            status_code=404,
            detail="Обученной модели нет: сначала запустите ml/train.py (python -m ml.train)",
        )
    return {"ok": True, "ranker": name}
