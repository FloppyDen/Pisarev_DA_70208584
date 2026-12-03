# Сборка обучающего датасета пар (студент, НИР) из students.csv.
#
# Разметка: пара позитивна, если НИР — родная программа студента (program_id
# совпадает), негативна — для всех остальных программ.
#
# Признаки пары вычисляются ТОЛЬКО из полей датасетов — те же функции
# использует бэкенд в рантайме (backend/services/features.py), чтобы
# train/serve не разъехались.

from pathlib import Path

import pandas as pd

from backend.services.features import FEATURES, pair_features

ML_DIR = Path(__file__).resolve().parent
DATASETS_DIR = ML_DIR / "datasets"
STUDENTS_CSV = DATASETS_DIR / "students.csv"

TIERS = ("undergraduate", "graduate", "postgraduate")


def load_students(path: Path = STUDENTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["tags"] = df.program_tags.str.split("|").apply(lambda xs: [x.strip() for x in xs])
    return df


def load_programs(path: Path = None) -> pd.DataFrame:
    path = path or ML_DIR.parent / "backend" / "data" / "programs.csv"
    df = pd.read_csv(path)
    df["requirements"] = df.skill_requirements.str.split("|").apply(
        lambda xs: [x.strip() for x in xs]
    )
    return df


def build_pairs(students: pd.DataFrame, programs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, s in students.iterrows():
        for _, p in programs.iterrows():
            feats = pair_features(
                student_tags=s.tags,
                tier=s.education_tier,
                year=int(s.education_year),
                gpa=float(s.gpa),
                program_req=p.requirements,
                min_gpa=float(p.minimum_admission_gpa),
            )
            rows.append(
                {
                    "uuid": s.uuid,
                    "program_id": p.program_id,
                    "label": int(s.program_id == p.program_id),
                    **feats,
                }
            )
    return pd.DataFrame(rows)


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
    pairs = build_pairs(st, pr)
    print(f"pairs: {len(pairs)} | positives: {pairs.label.sum()} | negatives: {(1 - pairs.label).sum()}")
    print("features:", FEATURES)
    print(pairs.groupby("label")[list(FEATURES)].mean().round(3).to_string())
