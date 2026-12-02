"""Конфигурация сервиса: пути, пороги конвейера, веса признаков."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent          # backend/
PROJECT_ROOT = BASE_DIR.parent                       # nir-matcher/
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
FEEDBACK_FILE = STORAGE_DIR / "feedback.jsonl"
ML_DIR = PROJECT_ROOT / "ml"
RANKER_MODEL_FILE = ML_DIR / "model" / "ranker.joblib"   # Фаза 2: обученная LTR-модель

# --- Параметры поиска (Шаги 7, 8, 12) ---
TOP_K_RECALL = 20          # Шаг 7: сколько кандидатов достаём из векторного индекса
MIN_K_THRESHOLD = 5        # Шаг 8: если кандидатов меньше — ослабляем фильтры
SIMILARITY_FLOOR = 0.03    # минимальный косинус, ниже которого кандидат не берётся
TOP_N_FINAL = 10           # Шаг 12: размер итоговой выдачи

# --- Признаки и ранжирование (Шаги 9–10) ---
# Веса эвристического бейзлайна. Фаза 2: заменяются обученной LTR-моделью.
RANKER_WEIGHTS = {
    "text_sim": 0.45,            # сходство текста запроса и проекта
    "skill_match": 0.30,         # покрытие требуемых навыков учеником
    "keyword_overlap": 0.10,     # пересечение ключевых слов
    "field_match": 0.10,         # совпадение области науки
    "competency_overlap": 0.05,  # пересечение компетенций (тегов)
}

API_TITLE = "НИР Matcher API"
API_DESCRIPTION = "Подбор научно-исследовательских проектов под профиль ученика."
API_VERSION = "0.1.0"
