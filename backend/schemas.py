"""Схемы API (pydantic): контракт между Streamlit-клиентом и FastAPI.

Профиль ученика строго по датасету студентов:
  education_tier, education_year, gpa, program_tags.
"""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

TIERS = ("undergraduate", "graduate", "postgraduate")
YEARS = (1, 2, 3, 4)


class StudentProfile(BaseModel):
    """Анкета ученика — поля из students.csv, других в форме нет."""

    education_tier: str = Field(description="undergraduate | graduate | postgraduate")
    education_year: int = Field(ge=1, le=4, description="курс 1–4")
    gpa: float = Field(ge=0.0, le=4.0, description="средний балл 0–4")
    program_tags: List[str] = Field(default_factory=list, description="теги навыков/интересов")

    @field_validator("education_tier")
    @classmethod
    def _tier(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in TIERS:
            raise ValueError(f"education_tier должен быть одним из {TIERS}")
        return v

    @field_validator("program_tags")
    @classmethod
    def _tags(cls, v: List[str]) -> List[str]:
        out: List[str] = []
        for t in v:
            t = t.strip().lower()
            if t and t not in out:
                out.append(t)
        if not out:
            raise ValueError("Нужен хотя бы один тег в профиле (min 1)")
        if len(out) > 34:
            raise ValueError("Максимум 34 тега")
        return out


class MatchRequest(BaseModel):
    """Шаг 1: запрос на подбор программ под анкету ученика."""

    student: StudentProfile
    # uuid реального ученика из students.csv, чей профиль взят за основу:
    # его самого исключаем из соседей, иначе сравнение выродится в тавтологию.
    exclude_uuid: Optional[str] = None


class NeighborStudent(BaseModel):
    """Реальный ученик из students.csv, похожий на запрос."""

    uuid: str
    program_id: str
    education_tier: str
    education_year: int
    gpa: float
    similarity: float
    shared_tags: List[str] = Field(default_factory=list)


class FeatureContribution(BaseModel):
    """Вклад признака в скор (заготовка под SHAP)."""

    feature: str
    value: float
    contribution: float


class ProgramCard(BaseModel):
    """Шаг 12: карточка программы в итоговой выдаче."""

    program_id: str
    program_name: str
    skill_requirements: List[str] = Field(default_factory=list)
    minimum_admission_gpa: float
    match_score: float           # 0..1 — вероятность соответствия
    match_percent: int           # человекочитаемо
    ranker: str
    matched_tags: List[str] = Field(default_factory=list)
    missing_tags: List[str] = Field(default_factory=list)
    extra_tags: List[str] = Field(default_factory=list)
    features: dict = Field(default_factory=dict)
    explanation: List[FeatureContribution] = Field(default_factory=list)
    neighbor_support: int = 0        # сколько из k похожих реальных учеников на этой программе
    neighbor_share: float = 0.0      # их доля, 0..1 — «голос реальных данных»


class MatchMeta(BaseModel):
    """Служебная информация о прогоне."""

    ranker: str
    model_kind: str
    model_trained_on: Optional[str] = None
    students_in_dataset: int = 0
    programs_count: int = 0
    elapsed_ms: float
    neighbor_k: int = 0
    neighbor_blend: float = 0.0
    neighbors: List[NeighborStudent] = Field(default_factory=list)


class MatchResponse(BaseModel):
    """Шаг 13: JSON-ответ браузеру."""

    items: List[ProgramCard] = Field(default_factory=list)
    meta: MatchMeta


class FeedbackRequest(BaseModel):
    """Шаг 15: оценка выдачи пользователем (релевантно / нерелевантно)."""

    program_id: str
    relevant: bool
    student: Optional[StudentProfile] = None
    comment: str = ""


class TrainInfo(BaseModel):
    """Шаг 16: информация о последнем обучении модели."""

    status: str
    model_name: str
    trained_on: str
    metrics: dict
