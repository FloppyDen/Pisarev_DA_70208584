"""Админ-маршруты: данные для обучения, запуск обучения, версии моделей.

Маршруты вынесены отдельным роутером, а не дописаны в `main.py`, по той же причине,
по которой разнесены остальные слои: `main.py` должен читаться как оглавление API.
Здесь только разбор запроса, вызов сервиса и перевод исключений сервиса в
HTTP-коды — никакой логики работы с файлами.

Граница «backend не пишет модель» остаётся: пишет `ml/train.py`, а этот модуль
только запускает его отдельным процессом и складывает копии в
`ml/model/versions/`.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import MODEL_FILE, PROJECT_ROOT
from .services import datasets, models, ranking, scraper, training

router = APIRouter(prefix="/api/admin", tags=["admin"])


# ---------------------------------------------------------------- схемы запросов
# Живут здесь, а не в schemas.py: schemas.py описывает контракт подбора анкеты,
# и смешивать его с админскими запросами незачем.


class PathRequest(BaseModel):
    path: str = Field(description="Путь внутри проекта, например ml/incoming/pairs_adapted.csv")


class SaveCopyRequest(BaseModel):
    path: str
    name: str = Field(description="Имя рабочей копии в ml/incoming/")


class FetchRequest(BaseModel):
    url: Optional[str] = Field(default=None, description="Прямая ссылка HTTP(S) на CSV/JSONL")
    kaggle: Optional[str] = Field(default=None, description="Slug датасета Kaggle: owner/name")
    filename: Optional[str] = Field(default=None, description="Имя файла внутри датасета Kaggle")
    name: Optional[str] = None


class TrainRequest(BaseModel):
    pairs: str = Field(description="Путь к CSV/JSONL с парами или 'canonical'")
    folds: int = Field(default=5, ge=2, le=10)
    with_loo: bool = True
    label: Optional[str] = Field(default=None, description="Метка версии, попадёт в имя файла")
    activate_after: bool = True


class SnapshotRequest(BaseModel):
    label: Optional[str] = None


class ActivateRequest(BaseModel):
    name: str


class ScrapeRequest(BaseModel):
    target: int = Field(default=400, ge=20, le=2000, description="сколько записей собрать")
    season: Optional[str] = Field(default=None, description="например 'Fall 2026'; пусто — любой")
    degree: Optional[str] = Field(default=None, description="PhD | Masters | MFA; пусто — любой")
    decision: Optional[str] = Field(default=None, description="Accepted | Rejected; пусто — любое")
    delay: float = Field(default=1.5, ge=1.0, le=10.0, description="пауза между запросами, сек")


def _fail(exc: Exception) -> HTTPException:
    """Единый перевод ошибок сервисов в ответы API."""
    return HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------- обзор


@router.get("/overview")
def overview() -> dict:
    """Одно место, откуда интерфейс узнаёт состояние управления."""
    return {
        "active": models.active_info(),
        "ranker": ranking.get_model().name,
        "model_kind": ranking.get_model().kind,
        "project_root": str(PROJECT_ROOT),
        "versions": len(list(models.VERSIONS_DIR.glob("*.joblib"))) if models.VERSIONS_DIR.exists() else 0,
        "datasets": len(datasets.scan()),
        "kaggle": datasets.kaggle_status(),
        "training_running": training.running(),
        "jobs": training.history()[:5],
        "uploads_dir": datasets.rel(datasets.UPLOAD_DIR),
    }


# ---------------------------------------------------------------- данные


@router.get("/datasets")
def datasets_list() -> dict:
    """Файлы, доступные для выбора: что лежит в проекте и что уже загружали."""
    return {
        "items": datasets.scan(),
        "uploads_dir": datasets.rel(datasets.UPLOAD_DIR),
        "kaggle": datasets.kaggle_status(),
    }


@router.post("/datasets/inspect")
def datasets_inspect(req: PathRequest) -> dict:
    try:
        return datasets.inspect(req.path)
    except ValueError as exc:
        raise _fail(exc)


@router.post("/datasets/upload")
async def datasets_upload(file: UploadFile = File(...)) -> dict:
    """Загрузка файла с диска пользователя (multipart)."""
    data = await file.read()
    try:
        saved = datasets.save_bytes(file.filename or "upload.csv", data)
        saved["inspect"] = datasets.inspect(saved["path"])
        return saved
    except ValueError as exc:
        raise _fail(exc)


@router.post("/datasets/fetch")
def datasets_fetch(req: FetchRequest) -> dict:
    """Скачать по прямой ссылке или из Kaggle."""
    try:
        if req.kaggle:
            saved = datasets.fetch_kaggle(req.kaggle, req.filename)
        elif req.url:
            saved = datasets.fetch_url(req.url, req.name)
        else:
            raise ValueError("Укажите либо url, либо kaggle")
        saved["inspect"] = datasets.inspect(saved["path"])
        return saved
    except ValueError as exc:
        raise _fail(exc)


@router.post("/datasets/save")
def datasets_save(req: SaveCopyRequest) -> dict:
    """Сохранить рабочую копию под своим именем в ml/incoming/."""
    try:
        return datasets.save_copy(req.path, req.name)
    except ValueError as exc:
        raise _fail(exc)


# ---------------------------------------------------------------- обучение


@router.post("/train")
def train_start(req: TrainRequest) -> dict:
    try:
        if req.pairs != "canonical":
            req.pairs = datasets.rel(datasets.resolve_path(req.pairs))
        return training.start(
            req.pairs,
            folds=req.folds,
            with_loo=req.with_loo,
            label=req.label,
            activate_after=req.activate_after,
        )
    except ValueError as exc:
        raise _fail(exc)


@router.get("/train")
def train_history() -> dict:
    return {"items": training.history(), "running": training.running()}


@router.get("/train/{job_id}")
def train_status(job_id: str) -> dict:
    try:
        return training.status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ---------------------------------------------------------------- модели


@router.get("/models")
def models_list() -> dict:
    return {
        "active": models.active_info(),
        "items": models.list_versions(),
        "versions_dir": str(models.VERSIONS_DIR.relative_to(PROJECT_ROOT)),
    }


@router.post("/models/save")
def models_save(req: SnapshotRequest) -> dict:
    """Сохранить текущую активную модель как версию."""
    try:
        return models.snapshot(label=req.label)
    except ValueError as exc:
        raise _fail(exc)


@router.post("/models/activate")
def models_activate(req: ActivateRequest) -> dict:
    """Сделать версию активной и перезагрузить ранжировщик без рестарта."""
    try:
        return models.activate(req.name)
    except ValueError as exc:
        raise _fail(exc)


@router.post("/models/upload")
async def models_upload(file: UploadFile = File(...), activate: bool = False) -> dict:
    """Загрузить обученную модель из файла .joblib."""
    data = await file.read()
    try:
        saved = models.register_bytes(file.filename or "uploaded.joblib", data)
        if activate:
            saved["activated"] = models.activate(saved["name"])
        return saved
    except ValueError as exc:
        raise _fail(exc)


@router.delete("/models/{name}")
def models_delete(name: str) -> dict:
    try:
        return models.delete(name)
    except ValueError as exc:
        raise _fail(exc)


@router.post("/models/reload")
def models_reload() -> dict:
    """Перечитать ranker.joblib с диска (после обучения в терминале)."""
    try:
        return models.reload_active()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Модель на диске не читается: {exc}")


@router.get("/models/active/file")
def models_active_exists() -> dict:
    """Мелочь для интерфейса: есть ли вообще файл активной модели."""
    return {"exists": MODEL_FILE.exists(), "path": datasets.rel(MODEL_FILE)}

# ---------------------------------------------------------------- скрапер GradCafe
# Отдельный вид данных: витрина результатов зарубежных программ. Нужен не как
# обучающие пары, а как внешний ориентир по GPA — см. services/scraper.py.


@router.get("/datasets/download")
def datasets_download(path: str):
    """Отдать файл данных как скачивание.

    GET с параметром в строке запроса, а не POST с JSON: по этой ссылке ходит
    `download_button` Streamlit, а ему нужен обычный GET.
    """
    try:
        resolved = datasets.resolve_path(path)
    except ValueError as exc:
        raise _fail(exc)
    return FileResponse(resolved, filename=resolved.name, media_type="text/csv")


@router.get("/scrape")
def scrape_history() -> dict:
    return {"items": scraper.history(), "running": scraper.running()}


@router.post("/scrape")
def scrape_start(req: ScrapeRequest) -> dict:
    try:
        return scraper.start(
            target=req.target,
            season=req.season or None,
            degree=req.degree or None,
            decision=req.decision or None,
            delay=req.delay,
        )
    except ValueError as exc:
        raise _fail(exc)


@router.get("/scrape/{job_id}")
def scrape_status(job_id: str) -> dict:
    try:
        return scraper.status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/scrape/aggregate")
def scrape_aggregate(req: PathRequest) -> dict:
    """Пересобрать сводку по уже собранному файлу, не заходя на сайт повторно."""
    try:
        rows = scraper.load_rows(req.path)
        stats = scraper.aggregate(rows)
        saved = scraper.save_stats(stats, req.path)
        return {**stats, "stats_path": saved["path"], "source": req.path}
    except ValueError as exc:
        raise _fail(exc)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Файл не похож на выгрузку GradCafe: {exc}")

@router.post("/scrape/propose")
def scrape_propose(req: PathRequest) -> dict:
    """Предложить пересчитанные пороги GPA по собранной выгрузке.

    Пишет отдельный `programs_suggested_*.csv` и не трогает `programs.csv`:
    порог — это то, на чём обучена модель, и менять его молча нельзя.
    """
    try:
        rows = scraper.load_rows(req.path)
        stats = scraper.aggregate(rows)
        return scraper.propose_thresholds(stats)
    except ValueError as exc:
        raise _fail(exc)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не удалось собрать предложение: {exc}")
