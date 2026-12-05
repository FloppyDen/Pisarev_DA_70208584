"""Версии обученных моделей: снимки, активация, загрузка из файла.

Идея простая: `ml/model/ranker.joblib` остаётся единственной активной моделью,
поэтому весь остальной код (`ml/evaluate.py`, backend, `ml/eval_pairs.py`) не
знает про версии вообще. Версия — это копия этого файла в `ml/model/versions/`
плюс сайдкар с метриками на момент снимка.

Активация версии — это копирование файла обратно в `ranker.joblib` и перезагрузка
реестра. Я выбрал копирование вместо «пути к активной модели» сознательно: путь
пришлось бы хранить в конфиге, читать при старте, синхронизировать между
процессами и объяснять в документации. Копия этих вопросов не создаёт, а стоит
полмегабайта.

Метрики переезжают вместе с моделью. Иначе `/api/model/info` показывает цифры от
последнего обучения рядом с моделью, обученной на прошлой неделе, — и это враньё
выглядит правдоподобно.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from ..config import METRICS_FILE, MODEL_FILE, PROJECT_ROOT
from .features import FEATURES
from .ranking import GradientBoostingModel, registry

VERSIONS_DIR = PROJECT_ROOT / "ml" / "model" / "versions"
MODEL_SUFFIX = {".joblib", ".pkl"}
MAX_MODEL_MB = 200

# Какая версия активирована последней. Сравнивать только по sha256 нельзя:
# снимок, сделанный сразу после активации, побайтово совпадает с активной
# моделью, и в таблице появлялось бы три «активных» строки. Запись снимает
# неоднозначность, а если её нет (модель обучена из терминала) — откатываемся
# к сравнению по содержимому.
ACTIVE_RECORD = PROJECT_ROOT / "ml" / "model" / "active_version.json"


# ------------------------------------------------------------------ утилиты


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _slug(text: str | None) -> str:
    s = re.sub(r"[^\w\-]+", "_", (text or "").strip(), flags=re.UNICODE).strip("._")
    return s[:40]


def _read_active_name() -> str | None:
    if not ACTIVE_RECORD.exists():
        return None
    try:
        data = json.loads(ACTIVE_RECORD.read_text(encoding="utf-8"))
    except Exception:
        return None
    name = data.get("name")
    return name if name and (VERSIONS_DIR / name).exists() else None


def _write_active_name(name: str) -> None:
    ACTIVE_RECORD.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_RECORD.write_text(
        json.dumps({"name": name, "at": datetime.now().isoformat(timespec="seconds")},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _sidecar(name: str) -> Path:
    return VERSIONS_DIR / (Path(name).stem + ".json")


def _version_path(name: str) -> Path:
    """Имя версии → путь. Только имя файла, никаких подкаталогов."""
    candidate = VERSIONS_DIR / Path(str(name)).name
    if candidate.suffix.lower() not in MODEL_SUFFIX:
        candidate = candidate.with_suffix(".joblib")
    if not candidate.exists():
        raise ValueError(f"Версия не найдена: {candidate.name}")
    return candidate


def check_model(path: Path) -> dict:
    """Проверить, что файл — это действительно та модель, которую ждёт рантайм.

    Битый joblib падает не одним исключением, а чем придётся: `KeyError` из
    распаковщика pickle, `AttributeError` при несовпадении класса, `EOFError` на
    обрезанном файле. Все они означают одно — «это не наша модель», поэтому здесь
    они приводятся к `ValueError`, и маршрут отвечает 400, а не 500 с трейсбеком.
    """
    try:
        model = GradientBoostingModel.load(path)
    except Exception as exc:
        raise ValueError(f"Файл не читается как модель ранжировщика: {str(exc)[:160]}") from exc
    n = int(getattr(model.pipeline, "n_features_in_", 0) or 0)
    if n != len(FEATURES):
        raise ValueError(
            f"Модель ждёт {n} признаков, в рантайме {len(FEATURES)} — "
            "обучена другим кодом признаков, подменять её нельзя"
        )
    return {"name": model.name, "features": n}


# ------------------------------------------------------------------ список


def active_info() -> dict:
    if not MODEL_FILE.exists():
        return {"exists": False, "ranker": "heuristic-linear-v1"}
    stat = MODEL_FILE.stat()
    return {
        "exists": True,
        "path": str(MODEL_FILE.relative_to(PROJECT_ROOT)),
        "size_mb": round(stat.st_size / 1e6, 2),
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="minutes"),
        "sha": _sha(MODEL_FILE),
    }


def list_versions() -> list[dict]:
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    active_sha = _sha(MODEL_FILE) if MODEL_FILE.exists() else None
    recorded = _read_active_name()
    items: list[dict] = []
    for path in sorted(VERSIONS_DIR.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True):
        meta: dict = {}
        sc = _sidecar(path.name)
        if sc.exists():
            try:
                meta = json.loads(sc.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        sha = _sha(path)
        items.append(
            {
                "name": path.name,
                "label": meta.get("label") or path.stem,
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "created_at": meta.get("created_at")
                or datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes"),
                "sha": sha,
                "active": (recorded == path.name) if recorded else bool(active_sha and sha == active_sha),
                "same_content": bool(active_sha and sha == active_sha),
                "metrics": meta.get("metrics") or {},
                "trained_on": meta.get("trained_on"),
            }
        )
    return items


# ------------------------------------------------------------------ снимок


def snapshot(label: str | None = None, trained_on: str | None = None) -> dict:
    """Сохранить текущую модель как версию с метриками рядом."""
    if not MODEL_FILE.exists():
        raise ValueError("Активной модели нет: сначала обучите или загрузите файл")
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = _slug(label) or "manual"
    name = f"ranker_{stamp}_{slug}.joblib"
    dest = VERSIONS_DIR / name
    shutil.copy2(MODEL_FILE, dest)

    metrics = {}
    if METRICS_FILE.exists():
        try:
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    _sidecar(name).write_text(
        json.dumps(
            {
                "name": name,
                "label": label or "ручной снимок",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "trained_on": trained_on,
                "sha": _sha(dest),
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    # Если записи об активной версии ещё нет (модель обучена из терминала), первый
    # снимок становится её началом: иначе свежая копия активной модели помечалась
    # бы активной в таблице, но удалялась бы без предупреждения.
    if _read_active_name() is None:
        _write_active_name(name)

    return {"name": name, "path": str(dest.relative_to(PROJECT_ROOT)), "metrics": metrics}


# ------------------------------------------------------------------ активация


def activate(name: str) -> dict:
    """Сделать версию активной: копия в ranker.joblib + перезагрузка реестра."""
    src = _version_path(name)
    check_model(src)                                   # не портим активную модель битым файлом

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, MODEL_FILE)

    sc = _sidecar(src.name)
    metrics = None
    if sc.exists():
        try:
            payload = json.loads(sc.read_text(encoding="utf-8"))
            metrics = payload.get("metrics") or None
        except Exception:
            metrics = None
    if metrics:
        METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_active_name(src.name)
    ranker = registry.load_from_disk()
    return {"ok": True, "ranker": ranker, "version": src.name, "metrics": metrics}


def reload_active() -> dict:
    ranker = registry.load_from_disk()
    return {"ok": True, "ranker": ranker}


# ------------------------------------------------------------------ загрузка из файла


def register_bytes(filename: str, data: bytes) -> dict:
    """Положить присланный файл модели в versions/ (без активации)."""
    if not data:
        raise ValueError("Пустой файл")
    if len(data) > MAX_MODEL_MB * 1024 * 1024:
        raise ValueError(f"Файл больше {MAX_MODEL_MB} МБ")

    name = Path(str(filename or "uploaded.joblib")).name
    name = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE).strip("._") or "uploaded.joblib"
    if Path(name).suffix.lower() not in MODEL_SUFFIX:
        raise ValueError(f"Ожидается {' или '.join(sorted(MODEL_SUFFIX))}, получено {Path(name).suffix}")

    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    dest = VERSIONS_DIR / name
    if dest.exists():
        dest = VERSIONS_DIR / f"{dest.stem}_{datetime.now():%Y%m%d_%H%M%S}{dest.suffix}"
    dest.write_bytes(data)

    try:
        info = check_model(dest)                       # мусор не оставляем на диске
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    _sidecar(dest.name).write_text(
        json.dumps(
            {
                "name": dest.name,
                "label": f"загружен из файла: {name}",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "sha": _sha(dest),
                "metrics": {},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"name": dest.name, "size_mb": round(dest.stat().st_size / 1e6, 2), "model": info}


def delete(name: str) -> dict:
    path = _version_path(name)
    recorded = _read_active_name()
    is_active = recorded == path.name if recorded else (
        MODEL_FILE.exists() and _sha(path) == _sha(MODEL_FILE)
    )
    if is_active:
        raise ValueError("Эта версия сейчас активна — сначала переключитесь на другую")
    path.unlink()
    _sidecar(path.name).unlink(missing_ok=True)
    return {"ok": True, "deleted": path.name}
