"""Данные для обучения: что лежит локально, проверка файла, загрузка извне.

Задача модуля — привести все источники данных к одному виду: файл на диске внутри
проекта, который можно отдать в `ml/train.py`. Откуда он взялся — из `ml/incoming`,
с диска пользователя или из интернета — дальше не важно.

Внешние источники сведены к трём путям, потому что остальные являются надстройкой
над ними:

1. **Прямая ссылка HTTP(S).** Покрывает Kaggle download URL, HuggingFace, GitHub
   raw, S3/GCS/Azure по presigned URL. Облачного SDK в зависимостях нет намеренно:
   `boto3` ради одной кнопки тянет половину AWS, а presigned ссылку выдаёт сам бакет.
2. **Kaggle CLI.** Требует токен в `~/.kaggle/kaggle.json` или переменные
   `KAGGLE_USERNAME` / `KAGGLE_KEY`. Если токена нет — говорим об этом прямо, а не
   падаем трейсбеком.
3. **Загрузка файла через браузер.** Для того, что лежит локально у пользователя.

Проверка файла (`inspect`) не доверяет расширению: читает заголовок, ищет
обязательные колонки `program_id` / `label` и считает статистику. Файл анкет без
меток распознаётся отдельно — его нельзя отдать в обучение как пары, и сказать об
этом нужно до запуска обучения, а не после.

Все пути из интерфейса проходят через `resolve_path`: он проверяет, что файл лежит
внутри проекта. Без этого поле «путь к датасету» превращается в чтение любого файла
на машине.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT
from ml.dataset import REQUIRED_PAIR_COLUMNS

# Где ищем готовые файлы для выпадающего списка (рекурсия — один уровень).
SEARCH_DIRS = (
    PROJECT_ROOT / "ml" / "incoming",
    PROJECT_ROOT / "ml" / "datasets",
    PROJECT_ROOT / "backend" / "data",
)
UPLOAD_DIR = PROJECT_ROOT / "ml" / "incoming" / "uploads"
ALLOWED_SUFFIX = {".csv", ".jsonl", ".json"}

MAX_UPLOAD_MB = 200          # больше в браузер не отдаём и на диск не пишем
MAX_FETCH_MB = 500           # скачивание по ссылке — с запасом, но с потолком
HTTP_TIMEOUT = 60

# Колонки, по которым файл опознаётся как анкеты, а не как пары.
PROFILE_COLUMNS = ("education_tier", "education_year", "gpa", "program_tags")


# ------------------------------------------------------------------ пути


def rel(path: Path) -> str:
    """Путь относительно корня проекта — так показываем и принимаем в интерфейсе."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve_path(raw: str) -> Path:
    """Путь из интерфейса → абсолютный путь внутри проекта.

    Принимает и абсолютный, и относительный от корня путь. Всё, что оказалось
    снаружи проекта, отбивается.
    """
    if not raw or not str(raw).strip():
        raise ValueError("Пустой путь к файлу")
    p = Path(str(raw).strip()).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p = p.resolve()
    root = PROJECT_ROOT.resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"Путь вне проекта: {p}")
    if not p.exists():
        raise ValueError(f"Файл не найден: {rel(p)}")
    if p.is_dir():
        raise ValueError(f"Это папка, а не файл: {rel(p)}")
    return p


def safe_name(raw: str, fallback: str = "dataset.csv") -> str:
    """Имя файла без сюрпризов: буквы, цифры, точка, дефис, подчёркивание."""
    stem = Path(str(raw or "")).name
    stem = re.sub(r"[^\w.\-]+", "_", stem, flags=re.UNICODE).strip("._")
    return stem or fallback


# ------------------------------------------------------------------ чтение


def _read(path: Path, nrows: int | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True, nrows=nrows)
    if suffix == ".json":
        return pd.read_json(path, nrows=nrows)
    return pd.read_csv(path, nrows=nrows)


def _detect_kind(columns) -> str:
    cols = set(str(c) for c in columns)
    if set(REQUIRED_PAIR_COLUMNS) <= cols:
        return "pairs"
    if set(PROFILE_COLUMNS) <= cols:
        return "students"
    return "unknown"


def scan() -> list[dict]:
    """Все файлы, которые можно выбрать в интерфейсе.

    Читаем только заголовок: разбирать 108 960 строк ради списка незачем.
    """
    seen: set[Path] = set()
    items: list[dict] = []
    for base in SEARCH_DIRS + (UPLOAD_DIR,):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in ALLOWED_SUFFIX:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            size_mb = round(path.stat().st_size / 1e6, 2)
            try:
                head = _read(path, nrows=2)
                columns = [str(c) for c in head.columns]
            except Exception as exc:
                # Битый CSV показываем — его хотя бы можно попробовать починить.
                # А .json, который не таблица, это конфиг вроде tag_map.json:
                # в списке датасетов ему делать нечего.
                if path.suffix.lower() == ".json":
                    continue
                items.append(
                    {
                        "path": rel(path),
                        "name": path.name,
                        "size_mb": size_mb,
                        "kind": "broken",
                        "columns": [],
                        "error": str(exc)[:200],
                    }
                )
                continue
            items.append(
                {
                    "path": rel(path),
                    "name": path.name,
                    "size_mb": size_mb,
                    "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes"),
                    "kind": _detect_kind(columns),
                    "columns": columns[:20],
                }
            )
    items.sort(key=lambda i: (i.get("kind") != "pairs", i["path"]))
    return items


def inspect(raw_path: str) -> dict:
    """Разобрать файл и сказать, годится ли он для обучения.

    Проблемы возвращаются списком, а не исключением: интерфейсу нужно показать их
    рядом с цифрами, а не вместо них.
    """
    path = resolve_path(raw_path)
    out: dict = {
        "path": rel(path),
        "name": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 2),
        "ok": False,
        "problems": [],
        "warnings": [],
        "stats": {},
        "preview": [],
    }

    try:
        df = _read(path)
    except Exception as exc:
        out["problems"].append(f"Не читается как таблица: {exc}")
        return out

    columns = [str(c) for c in df.columns]
    kind = _detect_kind(columns)
    out["kind"] = kind
    out["columns"] = columns[:30]
    out["stats"]["rows"] = int(len(df))

    if len(df) == 0:
        out["problems"].append("Файл пустой")
        return out

    if kind == "pairs":
        missing = [c for c in REQUIRED_PAIR_COLUMNS if c not in df.columns]
        if missing:
            out["problems"].append(f"Нет обязательных колонок: {', '.join(missing)}")
        labels = pd.to_numeric(df.get("label"), errors="coerce")
        bad = int(labels.isna().sum())
        if bad:
            out["problems"].append(f"В колонке label {bad} значений не 0/1")
        filled = labels.fillna(0).astype(int)
        pos = float(filled.mean()) if len(filled) else 0.0
        out["stats"].update(
            {
                "positives": int(filled.sum()),
                "positive_rate": round(pos, 4),
                "programs": int(df["program_id"].nunique()) if "program_id" in df.columns else None,
                "students": int(df["uuid"].nunique()) if "uuid" in df.columns else None,
            }
        )
        has_profile = set(PROFILE_COLUMNS) <= set(columns)
        if "uuid" not in columns and not has_profile:
            out["problems"].append(
                "Нет ни `uuid` (ссылка на students.csv), ни инлайн-профиля "
                f"({', '.join(PROFILE_COLUMNS)}) — профиль каждой пары неоткуда взять"
            )
        if 0 < pos < 0.01:
            out["warnings"].append("Позитивов меньше 1% — модель выучит «всегда нет»")
        if pos > 0.9:
            out["warnings"].append("Позитивов больше 90% — метки похожи на ошибку")
        if {"uuid", "program_id"} <= set(columns):
            dup = int(df.duplicated(subset=["uuid", "program_id"]).sum())
            if dup:
                out["warnings"].append(f"{dup} повторяющихся пар uuid × program_id")
        out["ok"] = not out["problems"]

    elif kind == "students":
        out["stats"].update(
            {
                "students": int(len(df)),
                "programs": int(df["program_id"].nunique()) if "program_id" in df.columns else None,
            }
        )
        out["problems"].append(
            "Это корпус анкет, а не размеченные пары: нет колонки `label`. "
            "В `--pairs` он не годится — метки для него собираются из `students.csv` "
            "(режим canonical)."
        )

    else:
        out["problems"].append(
            "Не похоже ни на пары (`program_id` + `label`), ни на анкеты. "
            f"Колонки: {', '.join(columns[:10])}"
        )

    try:
        preview = df.head(5)
        out["preview"] = [
            {str(k): (None if pd.isna(v) else v) for k, v in row.items()}
            for row in preview.to_dict("records")
        ]
    except Exception:
        out["preview"] = []
    return out


# ------------------------------------------------------------------ запись


def save_bytes(filename: str, data: bytes) -> dict:
    """Сохранить загруженный файл в `ml/incoming/uploads`."""
    if not data:
        raise ValueError("Пустой файл")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Файл больше {MAX_UPLOAD_MB} МБ")
    name = safe_name(filename, "upload.csv")
    if Path(name).suffix.lower() not in ALLOWED_SUFFIX:
        raise ValueError(f"Поддерживаются только {', '.join(sorted(ALLOWED_SUFFIX))}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / name
    if dest.exists():                                     # не перетираем молча
        dest = UPLOAD_DIR / f"{dest.stem}_{datetime.now():%Y%m%d_%H%M%S}{dest.suffix}"
    dest.write_bytes(data)
    return {"path": rel(dest), "name": dest.name, "size_mb": round(len(data) / 1e6, 2)}


def save_copy(raw_path: str, new_name: str) -> dict:
    """Сохранить рабочую копию файла под своим именем.

    Нужно, когда файл пришёл в uploads или скачан по ссылке, а обучать хочется на
    стабильном имени, которое не перетрётся следующим импортом.
    """
    src = resolve_path(raw_path)
    name = safe_name(new_name or "")
    if not name or name == "dataset.csv":
        name = f"{src.stem}_copy{src.suffix}"
    if Path(name).suffix.lower() not in ALLOWED_SUFFIX:
        name += src.suffix
    dest = (PROJECT_ROOT / "ml" / "incoming" / name).resolve()
    if dest == src:
        raise ValueError("Источник и копия совпадают — сохранять нечего")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return {"path": rel(dest), "name": dest.name, "size_mb": round(dest.stat().st_size / 1e6, 2)}


def fetch_url(url: str, name: str | None = None) -> dict:
    """Скачать датасет по прямой ссылке.

    Один вызов покрывает Kaggle download URL, HuggingFace, GitHub raw и
    presigned-ссылки облачных бакетов: для всех это обычный GET, отдающий байты.
    """
    import requests

    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("Ссылка должна начинаться с http:// или https://")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = name or Path(url.split("?")[0]).name or "download.csv"
    filename = safe_name(filename, "download.csv")
    if Path(filename).suffix.lower() not in ALLOWED_SUFFIX:
        raise ValueError(
            "По ссылке приходит архив или файл другого типа. Скачайте его сами, "
            f"распакуйте и загрузите CSV/JSONL. Поддерживается: {', '.join(sorted(ALLOWED_SUFFIX))}"
        )
    dest = UPLOAD_DIR / filename

    try:
        with requests.get(url, stream=True, timeout=HTTP_TIMEOUT) as resp:
            resp.raise_for_status()
            written = 0
            with dest.open("wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    written += len(chunk)
                    if written > MAX_FETCH_MB * 1024 * 1024:
                        raise ValueError(f"Файл больше {MAX_FETCH_MB} МБ")
                    fh.write(chunk)
    except requests.RequestException as exc:
        dest.unlink(missing_ok=True)
        raise ValueError(f"Не удалось скачать: {exc}") from exc
    except ValueError:
        dest.unlink(missing_ok=True)
        raise

    return {
        "path": rel(dest),
        "name": dest.name,
        "size_mb": round(dest.stat().st_size / 1e6, 2),
        "source": url,
    }


def kaggle_status() -> dict:
    """Готов ли Kaggle CLI: без токена кнопку в интерфейсе показывать незачем."""
    token = Path.home() / ".kaggle" / "kaggle.json"
    env_ok = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    ready = token.exists() or env_ok
    return {
        "ready": ready,
        "token_file": str(token) if token.exists() else None,
        "env": env_ok,
        "hint": None if ready else "Положите kaggle.json в ~/.kaggle/ или задайте KAGGLE_USERNAME и KAGGLE_KEY",
    }


def fetch_kaggle(slug: str, filename: str | None = None) -> dict:
    """Скачать датасет через Kaggle CLI (нужен токен)."""
    slug = (slug or "").strip()
    if not slug or "/" not in slug:
        raise ValueError("Slug датасета пишется как owner/name, например 'zynicide/wine-reviews'")
    status = kaggle_status()
    if not status["ready"]:
        raise ValueError(f"Kaggle не настроен. {status['hint']}")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(UPLOAD_DIR), "--unzip"]
    if filename:
        cmd += ["-f", safe_name(filename)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError as exc:
        raise ValueError("CLI kaggle не установлен: pip install kaggle") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Kaggle не ответил за 10 минут") from exc

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise ValueError("Kaggle вернул ошибку: " + " | ".join(tail))

    if filename:
        dest = UPLOAD_DIR / safe_name(filename)
    else:
        found = [p for p in UPLOAD_DIR.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_SUFFIX]
        if not found:
            raise ValueError("Kaggle скачал только архивы — распакуйте и загрузите CSV вручную")
        dest = max(found, key=lambda p: p.stat().st_mtime)
    return {
        "path": rel(dest),
        "name": dest.name,
        "size_mb": round(dest.stat().st_size / 1e6, 2),
        "source": f"kaggle:{slug}",
    }
