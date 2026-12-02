"""«База данных» проекта (блок «База данных» диаграммы).

Сейчас: JSON-файл с демо-проектами + JSONL-накопитель обратной связи.
Фаза 3: PostgreSQL + pgvector — интерфейс функций сохраняем.
"""

import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Dict, List

from .config import DATA_DIR, FEEDBACK_FILE
from .schemas import ProjectModel


@lru_cache(maxsize=1)
def load_projects() -> List[Dict]:
    """Читает и валидирует схемой все проекты из data/projects.json."""
    path = DATA_DIR / "projects.json"
    if not path.exists():
        raise FileNotFoundError(f"Файл с проектами не найден: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    projects = [ProjectModel.model_validate(p).model_dump() for p in raw]
    if not projects:
        raise ValueError("projects.json пуст — индексировать нечего")
    return projects


def append_feedback(record: Dict) -> None:
    """Шаг 15 → 16: дописывает оценку пользователя в feedback.jsonl."""
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def feedback_stats() -> Dict:
    """Сколько отметок уже накоплено для будущего дообучения."""
    total = relevant = 0
    if FEEDBACK_FILE.exists():
        for line in FEEDBACK_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            if rec.get("relevant"):
                relevant += 1
    return {"total": total, "relevant": relevant, "irrelevant": total - relevant}
