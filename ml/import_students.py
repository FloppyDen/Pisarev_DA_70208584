"""Замена students.csv на новый файл с проверками и пересборкой модели.

Зачем: students.csv — единственный источник и для обучения, и для сравнения
с реальными учениками. Если просто подменить файл, легко получить тихий баг:
не та схема колонок, пустые теги, program_id, которого нет в programs.csv,
и модель обучена на старых данных.

Что делает:
  1. проверяет схему и значения (падает до изменений, если что-то не так);
  2. делает бэкап текущего файла в ml/datasets/students_prev.csv;
  3. кладёт новый файл как ml/datasets/students.csv;
  4. переобучает модель (ml.train) и считает честную оценку (ml.evaluate).

Использование (из корня проекта):
    python -m ml.import_students new_students.csv
    python -m ml.import_students new_students.csv --no-retrain   # только заменить
    python -m ml.import_students --check new_students.csv        # только проверить

После замены перезапустите uvicorn: кэш учеников и словаря тегов живёт в памяти
процесса (backend/services/neighbors.py, backend/db.py).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from backend.config import PROGRAMS_CSV, STUDENTS_CSV
from backend.services.features import TIERS

REQUIRED = ("uuid", "education_tier", "education_year", "program_id", "gpa", "program_tags")
BACKUP = STUDENTS_CSV.parent / "students_prev.csv"


def validate(path: Path) -> tuple[bool, list[str], list[str]]:
    """(валидно, ошибки, предупреждения). Ошибки блокируют замену."""
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        return False, [f"файл не найден: {path}"], []

    df = pd.read_csv(path)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"нет колонок: {missing}. Ожидаются: {list(REQUIRED)}")
        return False, errors, warnings
    extra = [c for c in df.columns if c not in REQUIRED]
    if extra:
        warnings.append(f"лишние колонки игнорируются: {extra}")

    if df.empty:
        return False, ["файл пуст"], warnings

    nulls = df[list(REQUIRED)].isna().sum()
    if nulls.any():
        errors.append(f"пустые значения: {nulls[nulls > 0].to_dict()}")

    dup = int(df.uuid.duplicated().sum())
    if dup:
        errors.append(f"дубликаты uuid: {dup}")

    programs = pd.read_csv(PROGRAMS_CSV)
    known = set(programs.program_id)
    unknown_prog = sorted(set(df.program_id) - known)
    if unknown_prog:
        errors.append(f"program_id нет в programs.csv: {unknown_prog}")

    bad_tier = sorted(set(df.education_tier) - set(TIERS))
    if bad_tier:
        errors.append(f"неизвестные education_tier: {bad_tier} (допустимо {list(TIERS)})")

    years = pd.to_numeric(df.education_year, errors="coerce")
    if years.isna().any():
        errors.append("education_year содержит не числа")
    elif not years.between(1, 4).all():
        errors.append(f"education_year вне 1..4: {sorted(set(years[~years.between(1, 4)]))}")

    gpa = pd.to_numeric(df.gpa, errors="coerce")
    if gpa.isna().any():
        errors.append("gpa содержит не числа")
    elif not gpa.between(0, 4).all():
        errors.append(f"gpa вне 0..4: min={gpa.min()}, max={gpa.max()}")

    blank = df.program_tags.astype(str).str.strip().isin(["", "nan"]).sum()
    if blank:
        errors.append(f"пустые program_tags: {int(blank)}")

    # --- предупреждения: не блокируют, но влияют на качество ---
    req_tags = {t.strip() for v in programs.skill_requirements.astype(str) for t in v.split("|")}
    student_tags = {t.strip().lower() for v in df.program_tags.astype(str) for t in v.split("|") if t.strip()}
    outside = sorted(student_tags - {r.lower() for r in req_tags})
    if outside:
        share = len(outside) / max(len(student_tags), 1)
        warnings.append(
            f"{len(outside)} тегов вне требований программ ({share:.0%} словаря): "
            f"{outside[:8]}{'...' if len(outside) > 8 else ''}"
        )

    n_tags = df.program_tags.astype(str).str.split("|").apply(len)
    if (n_tags == 1).mean() > 0.5:
        warnings.append(f"у {(n_tags == 1).mean():.0%} учеников всего 1 тег — сигнала мало")

    return not errors, errors, warnings


def describe(path: Path) -> None:
    df = pd.read_csv(path)
    print(f"\nстрок: {len(df)} | уникальных uuid: {df.uuid.nunique()}")
    print("по программам:")
    print(df.program_id.value_counts().sort_index().to_string())
    print(f"GPA: mean={df.gpa.mean():.2f} | median={df.gpa.median():.2f} | min={df.gpa.min()} max={df.gpa.max()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Импорт нового students.csv")
    ap.add_argument("csv", type=Path, help="путь к новому файлу студентов")
    ap.add_argument("--check", action="store_true", help="только проверить, не менять")
    ap.add_argument("--no-retrain", action="store_true", help="не переобучать модель")
    args = ap.parse_args()

    ok, errors, warnings = validate(args.csv)

    for w in warnings:
        print(f"⚠️  {w}")
    if not ok:
        print("\n❌ ФАЙЛ НЕ ПОДХОДИТ, замена отменена:")
        for e in errors:
            print(f"   • {e}")
        return 1

    print("✅ схема и значения в порядке")
    describe(args.csv)

    if args.check:
        print("\n(--check: файл не заменён)")
        return 0

    if STUDENTS_CSV.exists():
        shutil.copy2(STUDENTS_CSV, BACKUP)
        print(f"\nбэкап прежнего файла: {BACKUP}")

    shutil.copy2(args.csv, STUDENTS_CSV)
    print(f"заменён: {STUDENTS_CSV}")

    if not args.no_retrain:
        for cmd in (["python", "-m", "ml.train"], ["python", "-m", "ml.evaluate"]):
            print(f"\n$ {' '.join(cmd)}", flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True)
            print(res.stdout.strip())
            if res.returncode != 0:
                print(res.stderr.strip())
                print(f"❌ команда упала с кодом {res.returncode}")
                return res.returncode

    print(
        "\nГотово. Не забудьте перезапустить бэкенд — ученики и словарь тегов "
        "кэшируются в памяти процесса."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
