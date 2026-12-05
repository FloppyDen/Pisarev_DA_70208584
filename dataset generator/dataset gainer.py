import uuid
import random
import pandas as pd
import numpy as np

np.random.seed(42)
random.seed(42)

# Маппинг специальностей из Kaggle-датасета в ваши skill_requirements
MAJOR_TO_SKILLS = {
    "Computer Science": ["computer_science", "software", "data", "networks", "security"],
    "Data Science": ["data_science", "statistics", "machine_learning", "data", "analytics"],
    "Artificial Intelligence": ["artificial_intelligence", "deep_learning", "nlp", "machine_learning"],
    "Business": ["business", "management", "marketing", "finance", "economics"],
    "Economics": ["economics", "finance", "analytics", "statistics"],
    "Mechanical Engineering": ["mechanical_engineering", "design", "robotics", "automation"],
    "Electrical Engineering": ["electrical_engineering", "embedded", "automation", "robotics"],
    "Electronics": ["electrical_engineering", "embedded", "networks"],
    "Biology": ["biology", "biotech", "research", "data"],
    "Design": ["design", "ux", "product"],
    "Cybersecurity": ["cybersecurity", "networks", "security", "software"],
}

def infer_allowed_tiers(program_id: str) -> list:
    """Определяем допустимый уровень образования по цифровому индексу курса."""
    digits = "".join(filter(str.isdigit, program_id))
    if digits.startswith("1"):
        return ["bachelor"]
    elif digits.startswith("2"):
        return ["bachelor", "master"]  # Переходные программы
    else:
        return ["master"]              # Углубленные программы (3xx)

def generate_hybrid_dataset(
    programs_csv="programs.csv",
    kaggle_csv="University_Recommendation.csv",
    candidates_per_student=4
):
    # 1. Загружаем ваш справочник программ
    df_programs = pd.read_csv(programs_csv)
    programs_list = []
    for _, row in df_programs.iterrows():
        programs_list.append({
            "program_id": row["program_id"].strip(),
            "program_name": row["program_name"].strip(),
            "skills": set(row["skill_requirements"].strip().split("|")),
            "min_gpa": float(row["minimum_admission_gpa"]),
            "allowed_tiers": infer_allowed_tiers(row["program_id"].strip())
        })

    # Собираем общий пул всех навыков из вашего файла для добавления случайного шума
    all_skills_pool = list(set().union(*(p["skills"] for p in programs_list)))

    # 2. Загружаем профили из Kaggle
    raw_df = pd.read_csv(kaggle_csv)
    raw_df.columns = raw_df.columns.str.strip()

    students = []
    interactions = []

    for _, row in raw_df.iterrows():
        s_uuid = str(uuid.uuid4())

        # Приводим GPA к 4-балльной шкале (как в вашем programs.csv)
        raw_gpa = float(row.get("UG_GPA", row.get("CGPA", 3.1)))
        gpa = round(raw_gpa if raw_gpa <= 4.0 else (raw_gpa / 10.0) * 4.0, 2)

        tier = random.choices(["bachelor", "master"], weights=[0.55, 0.45])[0]
        year = random.randint(1, 4) if tier == "bachelor" else random.randint(1, 2)

        # Формируем навыки (program_tags) на основе специальности из Kaggle + 1 случайный интерес
        major = str(row.get("Major", "Computer Science")).strip()
        base_skills = MAJOR_TO_SKILLS.get(major, random.sample(all_skills_pool, 3))
        chosen_skills = set(random.sample(base_skills, k=min(len(base_skills), random.randint(2, 3))))
        if random.random() < 0.4:
            chosen_skills.add(random.choice(all_skills_pool))

        real_admit = int(row.get("Admit", 1))
        tags_str = "|".join(sorted(chosen_skills))

        students.append({
            "uuid": s_uuid,
            "education_tier": tier,
            "education_year": year,
            "gpa": gpa,
            "program_tags": tags_str
        })

        # 3. Оцениваем совместимость студента с выборкой ваших курсов
        sampled_programs = random.sample(programs_list, k=min(candidates_per_student, len(programs_list)))

        for prog in sampled_programs:
            score = 0.0

            # Совпадение навыков (главный фактор)
            overlap = len(chosen_skills.intersection(prog["skills"]))
            score += overlap * 0.45

            # Проверка уровня образования
            if tier in prog["allowed_tiers"]:
                score += 0.25
            else:
                score -= 0.45

            # Сравнение GPA с minimum_admission_gpa из вашего файла
            gpa_diff = gpa - prog["min_gpa"]
            if gpa_diff >= 0:
                score += 0.30 + min(gpa_diff * 0.2, 0.2)
            else:
                score -= 0.50  # Жесткий штраф за недобор GPA

            # Учет реального бэкграунда поступления из Kaggle
            if real_admit == 1:
                score += 0.10

            # Естественный шум
            score += np.random.normal(0, 0.12)

            label = 1 if score > 0.50 else 0

            interactions.append({
                "student_uuid": s_uuid,
                "education_tier": tier,
                "education_year": year,
                "gpa": gpa,
                "program_tags": tags_str,
                "program_id": prog["program_id"],
                "label": label,
                "weight": round(1.0 + overlap * 0.2, 2) if label == 1 else 1.0,
                "group": s_uuid,
                "source": "kaggle_hybrid_v1"
            })

    pd.DataFrame(students).to_csv("students.csv", index=False)
    df_out = pd.DataFrame(interactions)
    df_out.to_csv("dataset.csv", index=False)
    print(f"Готово! Создано {len(students)} профилей и {len(df_out)} записей.")
    print("Баланс классов (label):\n", df_out["label"].value_counts(normalize=True).round(3))

# Запуск:
# generate_hybrid_dataset("programs.csv", "University_Recommendation.csv")
