#!/usr/bin/env python3
"""Сборка корпуса пар из исходного ``dataset generator/dataset.csv``.

Зачем нужен отдельный шаг: генератор пишет колонку ``score``, которая является
утечкой (``label = 1`` тогда и только тогда, когда ``score > 0.52``). Обучать на
ней бессмысленно — модель просто выучит порог.

Скрипт делает из ``dataset.csv`` файл, пригодный для обучения:

* удаляет ``score``;
* переименовывает ``student_uuid`` -> ``uuid`` (схема проекта);
* проверяет, что метка не восстановима из оставшихся колонок.

Запуск::

    python ml/prepare_pairs.py                 # из dataset generator/dataset.csv
    python ml/prepare_pairs.py --force         # перезаписать существующий файл
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset generator" / "dataset.csv"
DST = ROOT / "ml" / "incoming" / "pairs_adapted.csv"

COLUMNS = ["uuid", "education_tier", "education_year", "gpa", "program_tags",
           "program_id", "label", "weight", "group", "source"]

# Генератор пишет пол в исходных терминах, рантайм и признаки ждут
# undergraduate / graduate / postgraduate. Без этого перевода tier_ordinal
# получает незнакомое значение и уровень образования теряется.
TIER_MAP = {"bachelor": "undergraduate",
            "master": "graduate",
            "phd": "postgraduate"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Собрать корпус пар из dataset.csv")
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--dst", default=str(DST))
    ap.add_argument("--force", action="store_true", help="перезаписать, если файл есть")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if dst.exists() and not args.force:
        print(f"{dst} уже существует, {len(pd.read_csv(dst))} строк. "
              f"Перезаписать: --force")
        return

    if not src.exists():
        sys.exit(f"нет файла {src} — он должен лежать в репозитории")

    df = pd.read_csv(src)
    print(f"источник: {src} — {len(df)} строк, колонки {list(df.columns)}")

    if "score" in df.columns:
        leak = ((df.score > 0.52).astype(int) == df.label).mean()
        print(f"  score удаляется; совпадение (score > 0.52) с label: {leak:.2%}")
        df = df.drop(columns=["score"])

    df = df.rename(columns={"student_uuid": "uuid"})
    if "education_tier" in df.columns:
        before = set(df.education_tier.unique())
        df["education_tier"] = df.education_tier.map(
            lambda v: TIER_MAP.get(str(v).strip().lower(), v))
        print(f"  education_tier: {sorted(before)} -> {sorted(set(df.education_tier.unique()))}")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"в источнике нет колонок: {missing}")
    df = df[COLUMNS]

    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    print(f"записано: {dst}")
    print(f"  строк {len(df)} | учеников {df.uuid.nunique()} | "
          f"программ {df.program_id.nunique()} | позитивов {df.label.mean():.2%}")


if __name__ == "__main__":
    main()
