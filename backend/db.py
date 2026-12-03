"""«База данных» НИР-программ (блок «База данных» диаграммы).

Сейчас: programs.csv + students.csv (теги — словарь для формы опроса).
Фаза 3: Postgres — интерфейс функций сохраняем.
"""

import pandas as pd

from .config import PROGRAMS_CSV, STUDENTS_CSV

_cache: dict = {}


def load_programs() -> list:
    """Список программ-НИР из CSV (кэш на чтение)."""
    if "programs" not in _cache:
        df = pd.read_csv(PROGRAMS_CSV)
        df["requirements"] = df.skill_requirements.str.split("|").apply(
            lambda xs: [x.strip() for x in xs]
        )
        _cache["programs"] = df.to_dict("records")
    return _cache["programs"]


def load_tag_vocabulary() -> list:
    """Все допустимые теги профиля: из требований программ + тегов студентов."""
    if "vocab" not in _cache:
        vocab = set()
        for p in load_programs():
            vocab.update(p["requirements"])
        if STUDENTS_CSV.exists():
            df = pd.read_csv(STUDENTS_CSV, usecols=["program_tags"])
            for tags in df.program_tags.dropna():
                vocab.update(t.strip() for t in str(tags).split("|") if t.strip())
        _cache["vocab"] = sorted(vocab)
    return _cache["vocab"]


def append_feedback(record: dict) -> None:
    """Шаг 15: дописываем оценку пользователя в feedback.jsonl."""
    from .config import FEEDBACK_FILE
    import json
    from datetime import datetime, timezone

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def feedback_stats() -> dict:
    """Сколько размеченных пар накоплено для дообучения (Шаг 16)."""
    import json
    from .config import FEEDBACK_FILE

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
