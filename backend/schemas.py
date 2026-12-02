"""Pydantic-модели: контракт между Streamlit-клиентом и FastAPI (Шаги 3 и 13)."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

# --- Справочники (публикуются клиенту через GET /api/meta) ---
SCIENCE_FIELDS = (
    "Технические науки",
    "Естественные науки",
    "Медицинские науки",
    "Гуманитарные науки",
    "Социальные науки",
)
DEGREES = ("бакалавриат", "магистратура", "аспирантура", "любая")
REGIONS = ("Москва", "Санкт-Петербург", "Новосибирск", "Казань", "любой")
EMPLOYMENTS = ("полная", "частичная", "удаленная", "любая")


class Filters(BaseModel):
    """Жёсткие фильтры выдачи (часть Шага 1)."""

    degree: Optional[str] = None      # степень ученика
    region: Optional[str] = None      # регион
    employment: Optional[str] = None  # занятость

    @field_validator("*", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v


class SearchRequest(BaseModel):
    """Шаг 1: что присылает клиент после валидации формы."""

    query_topic: str = Field(min_length=3, max_length=500, description="Тема/интересы НИР")
    keywords: List[str] = Field(default_factory=list)
    science_field: Optional[str] = None
    skills: Dict[str, int] = Field(default_factory=dict, description="навык → самооценка 0–100")
    filters: Filters = Field(default_factory=Filters)

    @field_validator("query_topic")
    @classmethod
    def _topic(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 3:
            raise ValueError("Тема запроса слишком короткая (минимум 3 символа)")
        return v

    @field_validator("keywords")
    @classmethod
    def _keywords(cls, v: List[str]) -> List[str]:
        out: List[str] = []
        for k in v:
            k = k.strip()
            if k and k not in out:
                out.append(k)
        return out[:30]

    @field_validator("skills")
    @classmethod
    def _skills(cls, v: Dict[str, int]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for name, score in v.items():
            name = str(name).strip()
            if not name:
                continue
            try:
                score = int(round(float(score)))
            except (TypeError, ValueError):
                raise ValueError(f"Оценка навыка «{name}» должна быть числом 0–100")
            if not 0 <= score <= 100:
                raise ValueError(f"Оценка навыка «{name}» должна быть в диапазоне 0–100")
            out[name] = score
        if len(out) > 30:
            raise ValueError("Максимум 30 навыков")
        return out


class ProjectModel(BaseModel):
    """Запись в БД проектов (блок «База данных» диаграммы).

    required_skills: навык → важность 0–100.
    degrees == [] или ["любая"] — проект доступен любой степени.
    """

    id: int
    title: str
    description: str = ""
    science_field: str = ""
    keywords: List[str] = Field(default_factory=list)
    required_skills: Dict[str, int] = Field(default_factory=dict)
    competencies: List[str] = Field(default_factory=list)
    degrees: List[str] = Field(default_factory=list)
    region: str = "любой"
    employment: str = "любая"
    is_open: bool = True


class SkillMatchInfo(BaseModel):
    """Навык из требований проекта глазами ученика."""

    name: str
    student: int = 0   # оценка ученика (0 — навыка нет)
    required: int = 0  # важность навыка в проекте


class FeatureContribution(BaseModel):
    """Вклад признака в итоговый скор (заготовка под SHAP, Фаза 3)."""

    feature: str
    value: float
    contribution: float


class MatchedProject(BaseModel):
    """Шаг 12: карточка проекта в итоговой выдаче."""

    project_id: int
    title: str
    description: str = ""
    science_field: str = ""
    keywords: List[str] = Field(default_factory=list)
    region: str = ""
    employment: str = ""
    degrees: List[str] = Field(default_factory=list)
    is_open: bool = True
    match_score: float          # 0..1 (Шаг 10)
    match_percent: int          # человекочитаемый процент
    text_similarity: float      # косинус TF-IDF (Шаг 7)
    skill_match_score: float    # покрытие навыков (Шаг 9)
    matched_skills: List[SkillMatchInfo] = Field(default_factory=list)
    missing_skills: List[SkillMatchInfo] = Field(default_factory=list)
    explanation: List[FeatureContribution] = Field(default_factory=list)


class SearchMeta(BaseModel):
    """Служебная информация о прогоне конвейера."""

    candidates_found: int                        # Шаг 7/8
    relaxed_filters: List[str] = Field(default_factory=list)
    dropped_closed: int = 0                      # Шаг 11
    ranker: str                                  # имя ранжировщика (Шаг 10)
    elapsed_ms: float


class SearchResponse(BaseModel):
    """Шаг 13: JSON-ответ браузеру."""

    items: List[MatchedProject] = Field(default_factory=list)
    meta: SearchMeta


class FeedbackRequest(BaseModel):
    """Шаг 15: оценка выдачи пользователем (релевантно / нерелевантно)."""

    project_id: int
    relevant: bool
    query_topic: str = ""
    keywords: List[str] = Field(default_factory=list)
    skills: Dict[str, int] = Field(default_factory=dict)
    comment: str = ""
