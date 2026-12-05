"""Сборка обучающих пар (студент, программа).

Это единственное место в проекте, где решается, ОТКУДА берётся метка пары.
Два источника:

1. ``canonical`` (по умолчанию) — метка выводится из ``students.csv``:
   пара положительна, если ``program_id`` программы совпадает с ``program_id``
   студента. Именно на этих метках обучена текущая модель. Чем они плохи —
   в ``ml/DATASET.md``, раздел «Почему текущая метка не учит сходству».

2. Внешний файл (``--pairs`` в ``ml/train.py``) — пары с готовыми метками,
   CSV или JSONL. Профиль студента либо ссылается на ``students.csv`` по
   ``uuid``, либо описан целиком в самой строке файла. Схема и примеры —
   в ``ml/DATASET.md``.

Признаки пары ВСЕГДА считаются одной и той же функцией
``backend/services/features.py::pair_features`` — и при обучении, и в рантайме.
Это гарантия, что train и serve не разъедутся при смене датасета.
"""

from pathlib import Path

import pandas as pd

from backend.services.features import FEATURES, pair_features

ML_DIR = Path(__file__).resolve().parent
DATASETS_DIR = ML_DIR / "datasets"
STUDENTS_CSV = DATASETS_DIR / "students.csv"
PROGRAMS_CSV = ML_DIR.parent / "backend" / "data" / "programs.csv"

TIERS = ("undergraduate", "graduate", "postgraduate")

REQUIRED_PAIR_COLUMNS = ("program_id", "label")
INLINE_PROFILE_COLUMNS = ("education_tier", "education_year", "gpa", "program_tags")


# ---------------------------------------------------------------- загрузка


def _split_tags(value) -> list:
    """'a|b|c' / ['a','b'] / NaN -> ['a','b','c']."""
    if isinstance(value, (list, tuple, set)):
        return [str(t).strip() for t in value if str(t).strip()]
    if value is None or pd.isna(value):
        return []
    return [t.strip() for t in str(value).split("|") if t.strip()]


def load_students(path: Path | str = STUDENTS_CSV) -> pd.DataFrame:
    """Анкеты из students.csv. Добавляет колонку ``tags`` (список)."""
    df = pd.read_csv(path)
    df["tags"] = df.program_tags.apply(_split_tags)
    return df


def load_programs(path: Path | str = PROGRAMS_CSV) -> pd.DataFrame:
    """НИР-программы из programs.csv. Добавляет колонку ``requirements`` (список)."""
    df = pd.read_csv(path)
    df["requirements"] = df.skill_requirements.apply(_split_tags)
    return df


# ---------------------------------------------------------------- признаки


def _pair_row(
    uuid: str,
    program_id: str,
    label: int,
    tags: list,
    tier: str,
    year: int,
    gpa: float,
    requirements: list,
    min_gpa: float,
    *,
    weight: float = 1.0,
    group: str | None = None,
    source: str = "canonical",
) -> dict:
    feats = pair_features(
        student_tags=tags,
        tier=tier,
        year=int(year),
        gpa=float(gpa),
        program_req=requirements,
        min_gpa=float(min_gpa),
    )
    return {
        "uuid": uuid,
        "program_id": program_id,
        "label": int(label),
        "weight": float(weight),
        "group": group or uuid,
        "source": source,
        **feats,
    }


# ---------------------------------------------------------------- источник 1


def canonical_pairs(students: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    """Декартово произведение студент × программа с меткой по совпадению program_id.

    Внимание: это метка «студент учится на этой программе», а НЕ «программа ему
    подходит». Разница принципиальна — см. ml/DATASET.md.
    """
    rows = []
    for _, s in students.iterrows():
        for _, p in programs.iterrows():
            rows.append(
                _pair_row(
                    uuid=s.uuid,
                    program_id=p.program_id,
                    label=int(s.program_id == p.program_id),
                    tags=s.tags,
                    tier=s.education_tier,
                    year=int(s.education_year),
                    gpa=float(s.gpa),
                    requirements=p.requirements,
                    min_gpa=float(p.minimum_admission_gpa),
                    source="canonical",
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- источник 2


def _read_pairs_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def _resolve_profile(row: pd.Series, students_by_uuid: dict) -> dict:
    """Профиль пары: из students.csv по uuid либо из инлайн-колонок строки."""
    if all(col in row.index and not pd.isna(row.get(col)) for col in INLINE_PROFILE_COLUMNS):
        return {
            "uuid": str(row.get("uuid") or row.get("student_id") or f"row{row.name}"),
            "tags": _split_tags(row["program_tags"]),
            "education_tier": str(row["education_tier"]),
            "education_year": int(row["education_year"]),
            "gpa": float(row["gpa"]),
        }

    key = row.get("uuid") or row.get("student_id")
    if key is None or pd.isna(key):
        raise ValueError(
            f"Строка {row.name}: нет ни uuid/student_id, ни инлайн-профиля "
            f"({', '.join(INLINE_PROFILE_COLUMNS)}). См. ml/DATASET.md."
        )
    key = str(key)
    if key not in students_by_uuid:
        raise KeyError(
            f"Строка {row.name}: uuid '{key}' отсутствует в students.csv. "
            "Либо добавьте анкету в students.csv, либо опишите профиль инлайн."
        )
    return students_by_uuid[key]


def load_pairs_file(
    path: Path | str,
    students: pd.DataFrame | None = None,
    programs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Пары с готовыми метками из CSV/JSONL.

    Обязательные колонки: ``program_id``, ``label`` (0/1).
    Профиль: либо ``uuid`` (ссылка на students.csv), либо все четыре колонки
    ``education_tier``, ``education_year``, ``gpa``, ``program_tags`` инлайн.
    Опциональные: ``weight`` (вес пары), ``group`` (группа для CV, по умолчанию uuid),
    ``source`` (метка происхождения данных).
    """
    path = Path(path)
    df = _read_pairs_file(path)

    missing = [c for c in REQUIRED_PAIR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: отсутствуют обязательные колонки {missing}")

    students = load_students() if students is None else students
    programs = load_programs() if programs is None else programs

    students_by_uuid = {str(r.uuid): {
        "uuid": str(r.uuid),
        "tags": list(r.tags),
        "education_tier": r.education_tier,
        "education_year": int(r.education_year),
        "gpa": float(r.gpa),
    } for r in students.itertuples()}

    programs_by_id = {str(p.program_id): p for p in programs.itertuples()}

    rows = []
    for _, row in df.iterrows():
        pid = str(row["program_id"]).strip()
        if pid not in programs_by_id:
            raise KeyError(
                f"{path.name}, строка {row.name}: program_id '{pid}' нет в programs.csv"
            )
        p = programs_by_id[pid]
        profile = _resolve_profile(row, students_by_uuid)

        rows.append(
            _pair_row(
                uuid=profile["uuid"],
                program_id=pid,
                label=row["label"],
                tags=profile["tags"],
                tier=profile["education_tier"],
                year=profile["education_year"],
                gpa=profile["gpa"],
                requirements=list(p.requirements),
                min_gpa=float(p.minimum_admission_gpa),
                weight=float(row["weight"]) if "weight" in df.columns and not pd.isna(row["weight"]) else 1.0,
                group=str(row["group"]) if "group" in df.columns and not pd.isna(row["group"]) else None,
                source=str(row["source"]) if "source" in df.columns and not pd.isna(row["source"]) else path.stem,
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- диспетчер


def build_training_pairs(
    source: str = "canonical",
    students: pd.DataFrame | None = None,
    programs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Единая точка сборки датасета.

    source="canonical" — метки из students.csv (текущее поведение).
    source=<путь>     — внешний файл пар, см. load_pairs_file.
    """
    students = load_students() if students is None else students
    programs = load_programs() if programs is None else programs

    if source == "canonical":
        return canonical_pairs(students, programs)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Датасет пар не найден: {path}")
    return load_pairs_file(path, students=students, programs=programs)


# ---------------------------------------------------------------- отчёт


def describe(pairs: pd.DataFrame) -> dict:
    """Сводка для лога обучения: что именно попало в модель."""
    dup = pairs.duplicated(subset=["uuid", "program_id"]).sum()
    per_student = pairs[pairs.label == 1].groupby("uuid").size()
    return {
        "pairs": int(len(pairs)),
        "students": int(pairs.uuid.nunique()),
        "programs": int(pairs.program_id.nunique()),
        "positives": int(pairs.label.sum()),
        "negatives": int((1 - pairs.label).sum()),
        "positives_per_student_mean": round(float(per_student.mean()), 3) if len(per_student) else 0.0,
        "positives_per_student_max": int(per_student.max()) if len(per_student) else 0,
        "duplicate_pairs": int(dup),
        "sources": pairs.source.value_counts().to_dict(),
    }


def tag_vocabulary(students: pd.DataFrame, programs: pd.DataFrame) -> list:
    vocab = set()
    for tags in students.tags:
        vocab.update(tags)
    for reqs in programs.requirements:
        vocab.update(reqs)
    return sorted(vocab)


if __name__ == "__main__":
    st = load_students()
    pr = load_programs()
    pairs = build_training_pairs("canonical", st, pr)
    info = describe(pairs)
    for k, v in info.items():
        print(f"{k:32} {v}")
    print("\nпризнаки:", FEATURES)
    print(pairs.groupby("label")[list(FEATURES)].mean().round(3).to_string())
