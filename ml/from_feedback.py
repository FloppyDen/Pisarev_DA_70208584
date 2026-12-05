"""ML: превращение пользовательских оценок в обучающий датасет.

Оценки из интерфейса копятся в backend/storage/feedback.jsonl — по строке на
отзыв. Скрипт переводит их в пары в том же формате, что pairs_adapted.csv,
чтобы ml/train.py съел результат без правок.

    python -m ml.from_feedback                  # только отчёт, файл не пишем
    python -m ml.from_feedback --out ml/incoming/pairs_feedback.csv
    python -m ml.from_feedback --out ml/incoming/pairs_feedback.csv \
        --merge ml/incoming/pairs_adapted.csv   # base + отзывы -> один файл

Дальше:
    python -m ml.train --pairs ml/incoming/pairs_with_feedback.csv
    curl -X POST http://localhost:8000/api/model/reload

Про метки. Отзыв «подходит» — положительная пара, «не подходит» —
отрицательная. Оценённая программа одна, поэтому одна строка даёт одну пару:
остальные программы из выдачи мы не знаем и в отрицательные не пишем — иначе
модель выучит «все, кроме выбранной, плохие», а это неправда.

Про вес. Реальный отзыв весомее синтетики: там метка — просто совпадение
program_id, то есть утечка целевой переменной. По умолчанию вес 5.0.

Про шкалу GPA. Фронтенд пересчитывает пятибалльный балл в четырёхбалльный до
отправки, поэтому в feedback.jsonl лежит уже 0-4 — ровно та шкала, на которой
обучена модель. Пересчитывать здесь нечего и не нужно.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_FILE = PROJECT_ROOT / "backend" / "storage" / "feedback.jsonl"

# Ориентиры, ниже которых переобучение почти наверняка ничего не сдвинет.
THRESHOLDS = (
    (100, "мало: на общую метрику не повлияет, но скрипт уже отработает"),
    (500, "первый осмысленный объём: модель начнёт реагировать"),
    (2000, "достаточно, чтобы говорить о собственном сигнале в отзывах"),
)


def profile_uuid(student: dict) -> str:
    """Стабильный псевдо-id профиля по его содержимому.

    Нужен не для идентификации человека, а чтобы отзывы одного и того же
    профиля попали в одну группу кросс-валидации — иначе train.py разложит их
    по разным фолдам и метрика окажется завышенной.
    """
    key = json.dumps(
        {
            "tier": student.get("education_tier"),
            "year": student.get("education_year"),
            "gpa": round(float(student.get("gpa", 0.0)), 2),
            "tags": sorted(student.get("program_tags") or []),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return "fb-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def read_feedback(path: Path, skip_comments: set[str] | None = None) -> tuple[list[dict], int]:
    """Читает jsonl, возвращает записи и число битых строк."""
    records: list[dict] = []
    broken = 0
    skip = skip_comments or set()
    if not path.exists():
        return records, broken

    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                broken += 1
                continue

            student = row.get("student") or {}
            if not row.get("program_id") or not student.get("program_tags"):
                broken += 1
                continue
            # Проверочные прогоны помечаются комментарием (smoke и подобные).
            # Такие записи — не мнение человека, и учиться на них нельзя.
            if str(row.get("comment", "")).strip().lower() in skip:
                broken += 1
                continue
            records.append(row)

    return records, broken


def to_pairs(records: list[dict], weight: float) -> pd.DataFrame:
    """Записи feedback.jsonl -> DataFrame в схеме pairs_adapted.csv.

    Повторная оценка той же пары «профиль x программа» перетирается последней:
    человек мог передумать, и верить надо свежему мнению.
    """
    rows: dict[tuple[str, str], dict] = {}

    for row in records:
        student = row["student"]
        uuid = profile_uuid(student)
        program_id = str(row["program_id"])

        rows[(uuid, program_id)] = {
            "uuid": uuid,
            "education_tier": student.get("education_tier"),
            "education_year": int(student.get("education_year", 1)),
            "gpa": round(float(student.get("gpa", 0.0)), 3),
            "program_tags": "|".join(student.get("program_tags") or []),
            "program_id": program_id,
            "label": 1 if row.get("relevant") else 0,
            # Оценка выставляется «в моменте», и перезапись должна сохранять
            # порядок по времени: последняя по файлу строка побеждает.
            "weight": weight,
            "group": uuid,
            "source": "feedback",
        }

    return pd.DataFrame(list(rows.values()))


def report(pairs: pd.DataFrame, broken: int, total_raw: int) -> None:
    n = len(pairs)
    print(f"\nстрок в feedback.jsonl: {total_raw}")
    if broken:
        print(f"битых или неполных пропущено: {broken}")

    if pairs.empty:
        print("пригодных отзывов нет — нечего конвертировать")
        return

    pos = int(pairs.label.sum())
    neg = n - pos
    print(f"пар после дедупликации: {n} (подходит {pos}, не подходит {neg})")
    print(f"уникальных профилей:   {pairs.uuid.nunique()}")
    print(f"программ с оценками:   {pairs.program_id.nunique()}")

    spread = pairs.groupby("program_id").size()
    print(f"отзывов на программу:  медиана {int(spread.median())}, "
          f"максимум {int(spread.max())}")

    if pos and neg:
        ratio = pos / neg
        print(f"перекос классов:       {ratio:.2f}:1 в пользу «подходит»")
        if ratio > 3 or ratio < 1 / 3:
            print("  → перекос большой: добавьте отрицательных оценок, иначе "
                  "модель начнёт соглашаться почти со всем")

    for limit, verdict in THRESHOLDS:
        if n < limit:
            print(f"\nобъём {n}: {verdict}")
            break
    else:
        print(f"\nобъём {n}: {THRESHOLDS[-1][1]}")

    tiers = Counter(pairs.education_tier.fillna("—"))
    print(f"\nпо уровням обучения: {dict(tiers)}")


def merge_with_base(pairs: pd.DataFrame, base_path: Path, out_path: Path) -> None:
    base = pd.read_csv(base_path)
    missing = {"program_id", "label"} - set(base.columns)
    if missing:
        raise SystemExit(f"в {base_path.name} нет колонок: {sorted(missing)}")

    # Отзывы кладём последними: так в отчёте train.py видно, что датасет вырос.
    merged = pd.concat([base, pairs], ignore_index=True)
    merged.to_csv(out_path, index=False)
    print(f"\nбаза:      {len(base)} пар из {base_path.name}")
    print(f"отзывы:    {len(pairs)} пар")
    print(f"итого:     {len(merged)} пар -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Отзывы пользователей -> обучающие пары")
    ap.add_argument("--feedback", default=str(FEEDBACK_FILE),
                    help="путь к feedback.jsonl")
    ap.add_argument("--out", default=None,
                    help="куда писать пары (без флага файл не создаётся)")
    ap.add_argument("--merge", default=None,
                    help="базовый датасет, с которым склеить отзывы")
    ap.add_argument("--weight", type=float, default=5.0,
                    help="вес пары из отзыва (по умолчанию 5.0)")
    ap.add_argument("--skip-comment", default="smoke",
                    help="комментарии-маркеры проверочных прогонов, через запятую "
                         "(по умолчанию 'smoke'; пустая строка — не фильтровать)")
    args = ap.parse_args()

    skip = {c.strip().lower() for c in args.skip_comment.split(",") if c.strip()}
    fb_path = Path(args.feedback)
    records, broken = read_feedback(fb_path, skip)

    total_raw = 0
    if fb_path.exists():
        with fb_path.open(encoding="utf-8") as fh:
            total_raw = sum(1 for line in fh if line.strip())

    pairs = to_pairs(records, args.weight)
    report(pairs, broken, total_raw)

    if not args.out:
        print("\nфайл не создан: укажите --out, чтобы сохранить пары")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_with_base(pairs, Path(args.merge), out_path)
    else:
        pairs.to_csv(out_path, index=False)
        print(f"\nпары -> {out_path}")

    print("\nдальше:\n"
          f"  python -m ml.train --pairs {out_path}\n"
          "  curl -X POST http://localhost:8000/api/model/reload")


if __name__ == "__main__":
    main()
