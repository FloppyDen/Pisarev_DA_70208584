import uuid
import random
import pandas as pd
import numpy as np

# Фиксируем seed для воспроизводимости
np.random.seed(42)
random.seed(42)

# 1. Задаем справочник доступных курсов (программ)
PROGRAMS = [
    {"program_id": "PRG_101", "req_tier": "bachelor", "min_gpa": 3.0, "tags": ["python", "data_science", "math"]},
    {"program_id": "PRG_102", "req_tier": "bachelor", "min_gpa": 2.5, "tags": ["web", "frontend", "js"]},
    {"program_id": "PRG_201", "req_tier": "master",   "min_gpa": 4.0, "tags": ["ml", "deep_learning", "python"]},
    {"program_id": "PRG_202", "req_tier": "master",   "min_gpa": 3.5, "tags": ["product", "management", "analytics"]},
    {"program_id": "PRG_301", "req_tier": "phd",      "min_gpa": 4.5, "tags": ["ai_research", "math", "ml"]},
]

ALL_TAGS = ["python", "data_science", "math", "web", "frontend", "js", "ml", "deep_learning", "product", "management", "analytics", "ai_research"]
TIERS = ["bachelor", "master", "phd"]

def generate_datasets(num_students=500, interactions_per_student=5):
    students = []
    interactions = []

    # Генерируем профили студентов
    for _ in range(num_students):
        s_uuid = str(uuid.uuid4())
        tier = random.choices(TIERS, weights=[0.6, 0.3, 0.1])[0]
        year = random.randint(1, 4) if tier == "bachelor" else random.randint(1, 2)
        gpa = round(np.clip(np.random.normal(3.8, 0.6), 2.0, 5.0), 2)
        # Студент интересуется 2-4 тегами
        tags = random.sample(ALL_TAGS, k=random.randint(2, 4))
        
        students.append({
            "uuid": s_uuid,
            "education_tier": tier,
            "education_year": year,
            "gpa": gpa,
            "program_tags": ",".join(tags)
        })

    df_students = pd.DataFrame(students)

    # Генерируем взаимодействия (студент <-> курс)
    for student in students:
        s_tags = set(student["program_tags"].split(","))
        sampled_programs = random.sample(PROGRAMS, k=min(interactions_per_student, len(PROGRAMS)))
        
        for prog in sampled_programs:
            # --- Скрытая логика формирования label ---
            score = 0.0
            
            # 1. Совпадение тегов (самый сильный фактор)
            overlap = len(s_tags.intersection(set(prog["tags"])))
            score += overlap * 0.35
            
            # 2. Соответствие ступени образования
            if student["education_tier"] == prog["req_tier"]:
                score += 0.3
            else:
                score -= 0.4
                
            # 3. Влияние GPA
            if student["gpa"] >= prog["min_gpa"]:
                score += 0.2
            else:
                score -= 0.3
                
            # Добавляем случайный шум (имитация реальных данных)
            score += np.random.normal(0, 0.15)
            
            # Переводим скор в бинарный label (0 или 1)
            label = 1 if score > 0.45 else 0
            
            # Опциональные поля
            weight = round(1.0 + overlap * 0.2, 2) if label == 1 else 1.0
            group = "train" if random.random() < 0.8 else "val"
            source = random.choice(["organic_search", "advisor_rec", "catalog_browse"])

            interactions.append({
                "student_uuid": student["uuid"],
                # Инлайн-профиль (можно удалить, если будете джойнить с students.csv)
                "education_tier": student["education_tier"],
                "education_year": student["education_year"],
                "gpa": student["gpa"],
                "program_tags": student["program_tags"],
                # Целевые и служебные поля
                "program_id": prog["program_id"],
                "label": label,
                "weight": weight,
                "group": group,
                "source": source
            })

    df_interactions = pd.DataFrame(interactions)
    
    df_students.to_csv("students.csv", index=False)
    df_interactions.to_csv("dataset.csv", index=False)
    print(f"Готово! Создано {len(df_students)} студентов и {len(df_interactions)} записей.")

generate_datasets(num_students=1000, interactions_per_student=4)
