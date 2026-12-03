"""Конфигурация: пути, параметры конвейера, веса эвристического фолбэка."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent          # backend/
PROJECT_ROOT = BASE_DIR.parent                       # nir-matcher/
DATA_DIR = BASE_DIR / "data"
PROGRAMS_CSV = DATA_DIR / "programs.csv"
STUDENTS_CSV = PROJECT_ROOT / "ml" / "datasets" / "students.csv"
STORAGE_DIR = BASE_DIR / "storage"
FEEDBACK_FILE = STORAGE_DIR / "feedback.jsonl"
MODEL_FILE = PROJECT_ROOT / "ml" / "model" / "ranker.joblib"
METRICS_FILE = PROJECT_ROOT / "ml" / "model" / "metrics.json"

# --- Сравнение с реальными учениками из students.csv ---
NEIGHBOR_K = 10          # сколько реальных учеников считаем «похожими» (k-NN)
NEIGHBOR_BLEND = 0.25    # доля голоса реальных соседей в итоговом скоре (0 — только модель)

# --- Конвейер ---
TOP_N = 10                 # размер итоговой выдачи (в базе программ меньше — отдаём все)
MIN_TAGS = 1               # минимум тегов в профиле ученика
GPA_SCALE = 4.0            # максимум GPA (для валидации и формы)

# --- Эвристический фолбэк (если обученной модели нет) ---
# Веса признаков пары; Фаза 2: заменяются обученной моделью GradientBoosting.
HEURISTIC_WEIGHTS = {
    "req_coverage": 0.55,     # покрытие требований программы тегами ученика
    "tags_precision": 0.10,   # доля тегов ученика, попавших в требования
    "gpa_margin": 0.15,       # нормированный запас GPA до порога программы
    "gpa_ok": 0.10,           # порог GPA выполнен (0/1)
    "year_norm": 0.05,        # курс
    "tier_ordinal": 0.05,     # уровень образования
}

API_TITLE = "НИР Matcher API"
API_DESCRIPTION = "Оценка соответствия ученика научно-исследовательским программам (НИР)."
API_VERSION = "0.2.0"
