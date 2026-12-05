import uuid
import random
import pandas as pd
import numpy as np

np.random.seed(42)
random.seed(42)

# 1. ВАШИ РЕАЛЬНЫЕ КУРСЫ И ТРЕБОВАНИЯ
MY_PROGRAMS = [
    {"program_id": "CS_101", "req_tier": "bachelor", "min_gpa": 3.5, "tags": ["cs", "python", "algorithms"]},
    {"program_id": "DS_201", "req_tier": "master",   "min_gpa": 4.2, "tags": ["data_science", "ml", "math", "python"]},
    {"program_id": "ENG_105", "req_tier": "bachelor", "min_gpa": 3.0, "tags": ["engineering", "physics", "cad"]},
    {"program_id": "MBA_301", "req_tier": "master",   "min_gpa": 3.8, "tags": ["management", "business", "analytics"]},
]

# Маппинг реальных специальностей из Kaggle в ваши теги
MAJOR_TO_TAGS = {
    "Computer Science": ["cs", "python", "algorithms", "ml"],
    "Data Science": ["data_science", "ml", "python", "analytics"],
    "Mechanical Engineering": ["engineering", "physics", "cad"],
    "Electronics": ["engineering", "physics", "algorithms"],
    "Business": ["management", "business", "analytics"],
}

def build_hybrid_dataset(kaggle_csv_path, samples_per_student=3):
    # Загружаем реальный датасет (укажите актуальное имя файла после скачивания)
    raw_df = pd.read_csv(kaggle_csv_path)
    
    # Очищаем названия колонок от лишних пробелов
    raw_df.columns = raw_df.columns.str.strip()
    
    students = []
    interactions = []

    for _, row in raw_df.iterrows():
        s_uuid = str(uuid.uuid4())
        
        # 1. Берем реальный GPA и масштабируем под 5-балльную шкалу (если в файле 4.0)
        raw_gpa = float(row.get("UG_GPA", row.get("CGPA", 3.5)))
        gpa = round(min(5.0, (raw_gpa / 4.0) * 5.0) if raw_gpa <= 4.0 else (raw_gpa / 10.0) * 5.0, 2)
        
        # 2. Определяем уровень и курс обучения
        tier = random.choices(["bachelor", "master"], weights=[0.55, 0.45])[0]
        year = random.randint(1, 4) if tier == "bachelor" else random.randint(1, 2)
        
        # 3. Превращаем реальный Major в ваши program_tags + немного вариативности
        major = str(row.get("Major", "Computer Science"))
        base_tags = MAJOR_TO_TAGS.get(major, ["cs", "math", "analytics"])
        student_tags = random.sample(base_tags, k=min(len(base_tags), random.randint(2, 3)))
        
        # Реальный флаг поступления из Kaggle используем как скрытый фактор мотивации/успешности
        real_admit = int(row.get("Admit", 1))

        students.append({
            "uuid": s_uuid,
            "education_tier": tier,
            "education_year": year,
            "gpa": gpa,
            "program_tags": ",".join(student_tags)
        })

        # 4. Генерируем пары (реальный студент <-> ваши курсы)
        candidate_programs = random.sample(MY_PROGRAMS, k=min(samples_per_student, len(MY_PROGRAMS)))
        
        for prog in candidate_programs:
            score = 0.0
            
            # Совпадение тегов
            overlap = len(set(student_tags).intersection(set(prog["tags"])))
            score += overlap * 0.4
            
            # Совпадение ступени образования
            if tier == prog["req_tier"]:
                score += 0.35
            else:
                score -= 0.5
                
            # Проверка GPA относительно порога курса
            if gpa >= prog["min_gpa"]:
                score += 0.25
            else:
                score -= 0.4
                
            # Бонус от реального бэкграунда из Kaggle (сильный абитуриент чаще тянет сложные курсы)
            if real_admit == 1:
                score += 0.15
                
            # Естественный шум
            score += np.random.normal(0, 0.12)
            
            label = 1 if score > 0.5 else 0
            
            interactions.append({
                "student_uuid": s_uuid,
                "education_tier": tier,
                "education_year": year,
                "gpa": gpa,
                "program_tags": ",".join(student_tags),
                "program_id": prog["program_id"],
                "label": label,
                "weight": round(1.0 + overlap * 0.15, 2) if label == 1 else 1.0,
                "group": s_uuid,  # Удобно, если будете учить Ranker (CatBoost/LightGBM)
                "source": "kaggle_hybrid"
            })

    pd.DataFrame(students).to_csv("students.csv", index=False)
    pd.DataFrame(interactions).to_csv("dataset_hybrid.csv", index=False)
    print(f"Готово! Обработано {len(students)} реальных профилей, создано {len(interactions)} строк.")

# Пример запуска:
# build_hybrid_dataset("University_Recommendation.csv")
