import os
import random
import uuid
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

KEYWORD_TO_SKILLS = {
    "computer science": ["computer_science", "software", "data"],
    "software": ["software", "computer_science", "product"],
    "data": ["data_science", "data", "statistics", "analytics"],
    "analytics": ["analytics", "data_science", "statistics", "business"],
    "machine learning": ["machine_learning", "data_science", "artificial_intelligence", "deep_learning"],
    "artificial intelligence": ["artificial_intelligence", "deep_learning", "nlp", "machine_learning"],
    "ai": ["artificial_intelligence", "deep_learning", "nlp", "machine_learning"],
    "nlp": ["nlp", "artificial_intelligence", "linguistics"],
    "vision": ["artificial_intelligence", "deep_learning", "signals"],
    "security": ["cybersecurity", "security", "networks"],
    "network": ["networks", "security", "cybersecurity"],
    "mis": ["business", "management", "analytics", "data"],
    "management": ["management", "business", "operations_research"],
    "business": ["business", "management", "marketing", "finance"],
    "finance": ["finance", "economics", "accounting", "analytics"],
    "economics": ["economics", "finance", "statistics"],
    "mechanical": ["mechanical_engineering", "design", "thermodynamics"],
    "robotics": ["robotics", "automation", "embedded", "mechanical_engineering"],
    "mechatronics": ["robotics", "automation", "embedded", "mechanical_engineering"],
    "automotive": ["mechanical_engineering", "design", "automation"],
    "aerospace": ["aerospace", "aerodynamics", "simulation", "mechanics"],
    "electrical": ["electrical_engineering", "embedded", "automation", "signals"],
    "electronics": ["electrical_engineering", "embedded", "signals"],
    "vlsi": ["electrical_engineering", "embedded", "hardware"],
    "embedded": ["embedded", "electrical_engineering", "automation"],
    "signal": ["signals", "instrumentation", "electrical_engineering"],
    "control": ["automation", "electrical_engineering", "robotics"],
    "biomedical": ["biomedical", "instrumentation", "biology", "health"],
    "biotech": ["biotech", "biology", "research", "laboratory"],
    "biology": ["biology", "biotech", "research"],
    "chemical": ["chemical_engineering", "process_design", "thermodynamics", "chemistry"],
    "chemistry": ["chemistry", "organic_chemistry", "lab_work"],
    "materials": ["materials_science", "nanotechnology", "laboratory"],
    "civil": ["civil_engineering", "structures", "surveying"],
    "structural": ["structures", "civil_engineering", "mechanics"],
    "environmental": ["environmental_science", "ecology", "sustainability"],
    "industrial": ["industrial_engineering", "optimization", "logistics", "supply_chain"],
    "operations research": ["operations_research", "optimization", "simulation", "statistics"],
    "supply chain": ["supply_chain", "logistics", "procurement"],
    "hci": ["ux", "design", "product", "psychology"],
    "human computer": ["ux", "design", "product"],
    "design": ["design", "ux", "architecture"],
    "architecture": ["architecture", "urban_planning", "drawing"],
    "mathematics": ["mathematics", "analysis", "proofs", "statistics"],
    "statistics": ["statistics", "data_science", "analytics", "mathematics"],
    "physics": ["physics", "mechanics", "experiment"],
    "pharmacy": ["pharmacy", "pharmacology", "pharmaceutical_chemistry", "chemistry"],
    "food": ["food_science", "culinary", "chemistry"],
}


def load_gre_converter(gre_csv_path: str):
    df_gre = pd.read_csv(gre_csv_path)
    return dict(zip(df_gre["old"], df_gre["newQ"])), dict(zip(df_gre["old"], df_gre["newV"]))


def convert_gre(val, mapping, default_val=155.0):
    try:
        v = float(val)
        if np.isnan(v) or v <= 0:
            return default_val
        if 130 <= v <= 170:
            return v
        if v >= 200:
            closest_old = min(mapping.keys(), key=lambda x: abs(x - v))
            return float(mapping[closest_old])
        return default_val
    except (ValueError, TypeError):
        return default_val


def normalize_gpa_to_4(cgpa, scale):
    try:
        val = float(cgpa)
        sc = float(scale)
        if np.isnan(val) or val <= 0:
            return None
        if sc <= 0 or np.isnan(sc):
            sc = 4.0 if val <= 4.0 else (5.0 if val <= 5.0 else (10.0 if val <= 10.0 else 100.0))
        if sc == 100.0 and val <= 10.0:
            sc = 10.0
        return round(float(np.clip((val / sc) * 4.0, 2.0, 4.0)), 2)
    except (ValueError, TypeError):
        return None


def safe_float(val, default=0.0):
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except (ValueError, TypeError):
        return default


def extract_student_skills(text_blob: str, all_valid_skills: list) -> list:
    text_lower = text_blob.lower()
    matched = set()
    for kw, skills in KEYWORD_TO_SKILLS.items():
        if kw in text_lower:
            matched.update(s for s in skills if s in all_valid_skills)
    if not matched:
        matched.update(random.sample(all_valid_skills, k=2))
    skills_list = list(matched)
    if len(skills_list) > 4:
        skills_list = random.sample(skills_list, k=4)
    elif len(skills_list) < 2:
        skills_list.append(random.choice([s for s in all_valid_skills if s not in skills_list]))
    return sorted(skills_list)


def infer_project_tiers(program_id: str) -> list:
    digits = "".join(filter(str.isdigit, program_id))
    if digits.startswith("1"):
        return ["bachelor", "master"]
    if digits.startswith("2"):
        return ["master"]
    return ["master", "phd"]


def generate_dataset(
    students_raw_csv="original_data.csv",
    projects_csv="research.csv",
    gre_csv="gre_conversion.csv",
    candidates_per_student=8,
):
    q_map, v_map = load_gre_converter(gre_csv)
    df_proj = pd.read_csv(projects_csv)
    df_proj.columns = df_proj.columns.str.strip()

    projects = []
    for _, row in df_proj.iterrows():
        pid = str(row["program_id"]).strip()
        skills = [s.strip() for s in str(row["skill_requirements"]).split("|") if s.strip()]
        projects.append({
            "program_id": pid,
            "skills": set(skills),
            "min_gpa": float(row["minimum_admission_gpa"]),
            "allowed_tiers": infer_project_tiers(pid),
        })

    all_valid_skills = sorted(list(set().union(*(p["skills"] for p in projects))))
    raw_df = pd.read_csv(students_raw_csv)
    raw_df.columns = raw_df.columns.str.strip()

    students_records = []
    interactions_records = []

    for username, group_df in raw_df.groupby("userName", dropna=True):
        first = group_df.iloc[0]
        gpa = normalize_gpa_to_4(first.get("cgpa"), first.get("cgpaScale"))
        if gpa is None:
            continue

        gre_q = convert_gre(first.get("greQ"), q_map, default_val=158.0)
        gre_v = convert_gre(first.get("greV"), v_map, default_val=150.0)
        gre_norm = ((gre_q - 130) / 40.0 + (gre_v - 130) / 40.0) / 2.0

        res_exp = safe_float(first.get("researchExp"))
        pubs = safe_float(first.get("journalPubs")) + safe_float(first.get("confPubs"))
        admit_series = pd.to_numeric(group_df["admit"], errors="coerce").dropna()
        admit_rate = float(admit_series.mean()) if not admit_series.empty else 0.5

        prog_str = str(first.get("program", "MS")).lower()
        if "phd" in prog_str:
            tier, year = "phd", random.randint(1, 3)
        else:
            tier = random.choices(["bachelor", "master"], weights=[0.35, 0.65])[0]
            year = random.randint(3, 4) if tier == "bachelor" else random.randint(1, 2)

        text_profile = f"{first.get('major', '')} {first.get('specialization', '')} {first.get('department', '')}"
        student_skills = extract_student_skills(text_profile, all_valid_skills)
        tags_str = "|".join(student_skills)
        s_uuid = str(uuid.uuid4())

        students_records.append({
            "uuid": s_uuid,
            "education_tier": tier,
            "education_year": year,
            "gpa": gpa,
            "program_tags": tags_str,
        })

        relevant_projs = [p for p in projects if set(student_skills).intersection(p["skills"])]
        other_projs = [p for p in projects if p not in relevant_projs]

        k_rel = min(len(relevant_projs), candidates_per_student // 2 + 1)
        k_oth = min(len(other_projs), candidates_per_student - k_rel)
        sampled = random.sample(relevant_projs, k=k_rel) + random.sample(other_projs, k=k_oth)

        for proj in sampled:
            overlap = len(set(student_skills).intersection(proj["skills"]))
            score = (overlap / max(len(proj["skills"]), 1)) * 0.45

            gpa_diff = gpa - proj["min_gpa"]
            score += (0.15 + min(gpa_diff * 0.15, 0.10)) if gpa_diff >= 0 else -min(abs(gpa_diff) * 0.45, 0.35)
            score += gre_norm * 0.12 + admit_rate * 0.10
            if res_exp > 0 or pubs > 0:
                score += 0.08
            score += 0.08 if tier in proj["allowed_tiers"] else -0.12

            score = float(np.clip(score + np.random.normal(0, 0.05), 0.0, 1.0))
            label = 1 if score >= 0.52 else 0
            weight = round(1.0 + (0.3 if res_exp > 0 else 0.0) + (0.2 if overlap >= 2 else 0.0), 2)

            interactions_records.append({
                "student_uuid": s_uuid,
                "education_tier": tier,
                "education_year": year,
                "gpa": gpa,
                "program_tags": tags_str,
                "program_id": proj["program_id"],
                "score": round(score, 4),
                "label": label,
                "weight": weight,
                "group": s_uuid,
                "source": "kaggle_edulix_hybrid",
            })

    df_students = pd.DataFrame(students_records)
    df_dataset = pd.DataFrame(interactions_records)
    df_students.to_csv("students.csv", index=False)
    df_dataset.to_csv("dataset.csv", index=False)
    print(f"Готово! Уникальных студентов: {len(df_students)} (students.csv)")
    print(f"Сгенерировано записей: {len(df_dataset)} (dataset.csv)")
    print("Баланс классов (label):\n", df_dataset["label"].value_counts(normalize=True).round(3))
    os.chdir(r"C:\Users\New\Documents\diplom\dataset generator")
    generate_dataset("original_data.csv", "research.csv", "gre_conversion.csv", candidates_per_student=8)