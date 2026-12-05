"""FRONTEND: Streamlit-интерфейс НИР Matcher.

Здесь только представление и вызовы API. Никакой логики матчинга, никаких
обращений к CSV или к модели — всё это на стороне backend. Если интерфейс надо
поменять, меняется этот файл и только он.

Анкета собрана только из полей, которые заполняет сам абитуриент:
education_tier, education_year, gpa, program_tags. Выбора готового профиля из
students.csv здесь нет — это лицевая панель, и внутренние данные датасета
человеку видеть незачем.

Русские подписи уровней и тегов — только для отображения. В API уходят
канонические значения (undergraduate, data_science, ...), иначе признаки не
совпадут со словарём.

Запуск:
    python app.py ui           # рекомендовано (подставит адрес API)
    python app.py all          # API + интерфейс одной командой
    streamlit run frontend/app.py   # напрямую

Адрес API берётся из NIR_API_BASE, по умолчанию http://localhost:8000.
"""

import os

import requests
import streamlit as st

API_BASE = os.getenv("NIR_API_BASE", "http://localhost:8000")

# Сколько отзывов считаем минимумом, чтобы переобучение что-то изменило.
# Ориентир: в корпусе ~109 тыс. пар, поэтому первые сотни оценок тонут в шуме.
FEEDBACK_TARGET = 500

# --- Русские подписи (в API уходят канонические значения) ---

TIER_RU = {
    "undergraduate": "Бакалавриат",
    "graduate": "Магистратура",
    "postgraduate": "Аспирантура",
}

TAG_RU = {
    "accounting": "бухгалтерский учёт",
    "aerodynamics": "аэродинамика",
    "aerospace": "аэрокосмическая техника",
    "agriculture": "сельское хозяйство",
    "analysis": "анализ",
    "analytics": "аналитика",
    "anatomy": "анатомия",
    "animal_health": "здоровье животных",
    "architecture": "архитектура",
    "archival_research": "архивные исследования",
    "argumentation": "аргументация",
    "artificial_intelligence": "искусственный интеллект",
    "audit": "аудит",
    "automation": "автоматизация",
    "behavior": "поведение",
    "biology": "биология",
    "biomedical": "биомедицина",
    "biotech": "биотехнологии",
    "branding": "брендинг",
    "business": "бизнес",
    "chemical_engineering": "химическая инженерия",
    "chemistry": "химия",
    "civil_engineering": "гражданское строительство",
    "clinical_practice": "клиническая практика",
    "coaching": "коучинг",
    "community": "работа с сообществом",
    "composition": "композиция",
    "computer_science": "информатика",
    "counseling": "консультирование",
    "culinary": "кулинария",
    "cybersecurity": "кибербезопасность",
    "data": "данные",
    "data_science": "наука о данных",
    "deep_learning": "глубокое обучение",
    "design": "дизайн",
    "didactics": "дидактика",
    "digital_marketing": "цифровой маркетинг",
    "diplomacy": "дипломатия",
    "drawing": "черчение",
    "ecology": "экология",
    "economics": "экономика",
    "education": "образование",
    "electrical_engineering": "электротехника",
    "embedded": "встраиваемые системы",
    "environmental_science": "науки об окружающей среде",
    "experiment": "эксперимент",
    "fieldwork": "полевые исследования",
    "film": "кинематограф",
    "finance": "финансы",
    "food_science": "пищевые технологии",
    "geoinformatics": "геоинформатика",
    "geology": "геология",
    "gis": "ГИС",
    "governance": "государственное управление",
    "graphics": "графика",
    "health": "здравоохранение",
    "history": "история",
    "hospitality": "гостиничное дело",
    "hr": "управление персоналом",
    "industrial_engineering": "промышленная инженерия",
    "instrumentation": "приборы и измерения",
    "international_relations": "международные отношения",
    "journalism": "журналистика",
    "kitchen_management": "управление кухней",
    "lab_work": "лабораторная работа",
    "laboratory": "лаборатория",
    "languages": "языки",
    "law": "право",
    "legal_writing": "юридическое письмо",
    "linguistics": "лингвистика",
    "logistics": "логистика",
    "machine_learning": "машинное обучение",
    "management": "менеджмент",
    "mapping": "картография",
    "marketing": "маркетинг",
    "materials_science": "материаловедение",
    "mathematics": "математика",
    "mechanical_engineering": "машиностроение",
    "mechanics": "механика",
    "media": "медиа",
    "medicine": "медицина",
    "music": "музыка",
    "nanotechnology": "нанотехнологии",
    "networks": "сети",
    "nlp": "обработка естественного языка",
    "nursing": "сестринское дело",
    "operations_research": "исследование операций",
    "optimization": "оптимизация",
    "organic_chemistry": "органическая химия",
    "organizational_behavior": "организационное поведение",
    "patient_care": "уход за пациентами",
    "pedagogy": "педагогика",
    "performance": "исполнительское искусство",
    "pharmaceutical_chemistry": "фармацевтическая химия",
    "pharmacology": "фармакология",
    "pharmacy": "фармация",
    "physics": "физика",
    "physiology": "физиология",
    "policy": "политика",
    "policy_analysis": "анализ политики",
    "process_design": "проектирование процессов",
    "procurement": "закупки",
    "product": "продукт",
    "proofs": "доказательства",
    "psychology": "психология",
    "public_administration": "государственное управление",
    "qualitative_methods": "качественные методы",
    "recruiting": "подбор персонала",
    "remote_sensing": "дистанционное зондирование",
    "reporting": "отчётность",
    "research": "исследования",
    "robotics": "робототехника",
    "security": "безопасность",
    "seo": "поисковая оптимизация",
    "service_management": "управление сервисом",
    "signals": "обработка сигналов",
    "simulation": "моделирование",
    "social_research": "социальные исследования",
    "social_work": "социальная работа",
    "sociology": "социология",
    "software": "разработка ПО",
    "soil_science": "почвоведение",
    "sports_science": "спортивная наука",
    "stagecraft": "сценическая техника",
    "statistics": "статистика",
    "storytelling": "сторителлинг",
    "structures": "строительные конструкции",
    "supply_chain": "цепочки поставок",
    "surveying": "геодезия",
    "sustainability": "устойчивое развитие",
    "theatre": "театр",
    "thermodynamics": "термодинамика",
    "tourism": "туризм",
    "translation": "перевод",
    "urban_planning": "градостроительство",
    "ux": "UX-дизайн",
    "veterinary": "ветеринария",
    "video_editing": "видеомонтаж",
    "writing": "письмо",
    # бытовые теги, встречающиеся в анкетах
    "art": "искусство",
    "content_creation": "создание контента",
    "debate": "дебаты",
    "english": "английский язык",
    "entrepreneurship": "предпринимательство",
    "gaming": "игры",
    "hardware": "аппаратное обеспечение",
    "internship": "стажировка",
    "leadership": "лидерство",
    "open_source": "открытый код",
    "philosophy": "философия",
    "sports": "спорт",
    "teaching": "преподавание",
    "volunteering": "волонтёрство",
}

TIER_LABEL_BY_RU = {v: k for k, v in TIER_RU.items()}


def tag_label(tag: str) -> str:
    """Русская подпись тега; неизвестный тег показываем как есть."""
    return TAG_RU.get(tag, tag.replace("_", " "))


def tier_label(tier: str) -> str:
    return TIER_RU.get(tier, tier)


# --- Шкала оценок ---
#
# Модель обучена на четырёхбалльной шкале: GPA в корпусе 2.0-4.0, проходные
# баллы в справочнике 2.5-3.6. Абитуриент же думает в пятибалльной, как в
# зачётке. Поэтому на входе 0-5, а в модель уходит пересчёт.
#
# Коэффициент 0.8 линейный: 5.0 -> 4.0, 4.0 -> 3.2, 3.0 -> 2.4, 2.0 -> 1.6.
# Он согласован с данными: средний балл по корпусу 3.04, типичный проходной
# 2.95; студент с пятёрками попадает в потолок, с тройками — ниже порога.
# Пересчёт нужен обязательно: без него пятибалльная 5.0 даёт gpa_margin,
# обрезанный к 1.0, и вообще любая оценка выше 2.96 выглядит как «сдал с
# запасом».

GPA_SCALE = 4.0 / 5.0


def gpa_to_model(gpa5: float) -> float:
    """Пятибалльный балл -> четырёхбалльный, на котором обучена модель."""
    return round(float(gpa5) * GPA_SCALE, 3)


def gpa_to_display(gpa4: float) -> float:
    """Проходной балл справочника (0-4) -> пятибалльный, для показа человеку."""
    return round(float(gpa4) / GPA_SCALE, 2)


# --- Оформление ---

CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1080px; }
  /* Служебный хром прячем по кнопкам, а не контейнерами. Кнопка разворота
     боковой панели (stExpandSidebarButton) лежит внутри stToolbar, поэтому
     `stToolbar { display: none }` и уж тем более `header { visibility: hidden }`
     убивают единственный способ вернуть свёрнутую панель. */
  #MainMenu, footer { visibility: hidden; }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stDecoration"],
  [data-testid="stStatusWidget"],
  [data-testid="stAppDeployButton"],
  [data-testid="stMainMenu"] { display: none; }
  [data-testid="stExpandSidebarButton"],
  [data-testid="stSidebarCollapseButton"] { display: flex; opacity: .55; }
  [data-testid="stExpandSidebarButton"]:hover,
  [data-testid="stSidebarCollapseButton"]:hover { opacity: 1; }

  .nir-head { border-bottom: 1px solid rgba(128,128,128,.25);
              padding-bottom: 1rem; margin-bottom: 1.6rem; }
  .nir-head h1 { font-size: 1.85rem; font-weight: 650; letter-spacing: -.02em;
                 margin: 0 0 .35rem 0; }
  .nir-head p { opacity: .72; font-size: .94rem; margin: 0; line-height: 1.5; }

  .nir-step { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em;
              opacity: .55; margin-bottom: .2rem; }

  .nir-score { font-size: 1.32rem; font-weight: 650; letter-spacing: -.02em; }
  .nir-score small { font-size: .8rem; font-weight: 400; opacity: .6; }

  .nir-meta { font-size: .82rem; opacity: .62; }

  .nir-req { font-size: .88rem; opacity: .85; margin-top: .35rem; }

  .nir-tag { display: inline-block; padding: .1rem .5rem; margin: .12rem .18rem .12rem 0;
             border-radius: 999px; font-size: .8rem;
             background: rgba(128,128,128,.14); }
  .nir-tag-ok { background: rgba(46,160,67,.18); }
  .nir-tag-miss { background: rgba(191,90,90,.16); }

  .stButton > button[kind="primary"] { border-radius: 8px; font-weight: 600;
                                       padding: .55rem 1rem; }
  .stButton > button { border-radius: 8px; }
  div[data-testid="stMetricValue"] { font-size: 1.4rem; }
</style>
"""


# --- Работа с API ---


@st.cache_data(ttl=300)
def api_get(path: str):
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(
            "Сервис подбора недоступен. Запустите backend: `python app.py api`.\n\n"
            f"Техническая информация: {exc}"
        )
        return None


def api_post(path: str, payload: dict):
    try:
        resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=30)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return None, f"Ошибка {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, f"Сервис недоступен: {exc}"


# --- Анкета ---


def render_form(meta: dict) -> dict | None:
    """Анкета абитуриента. Возвращает payload для /api/match или None."""
    st.markdown('<div class="nir-step">Шаг 1 — анкета</div>', unsafe_allow_html=True)
    st.subheader("Расскажите о себе")

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        tier_ru = st.selectbox(
            "Уровень обучения",
            list(TIER_RU.values()),
            index=0,
            key="tier_ru",
            help="Ступень, на которую вы поступаете или на которой учитесь.",
        )
    with c2:
        year = st.select_slider("Курс", options=[1, 2, 3, 4], value=3, key="year")
    with c3:
        gpa = st.number_input(
            "Средний балл",
            min_value=0.0,
            max_value=5.0,
            value=4.30,
            step=0.05,
            format="%.2f",
            key="gpa",
            help="По пятибалльной шкале, как в зачётке: от 0 до 5. "
            "Для модели значение пересчитывается в четырёхбалльную шкалу.",
        )

    st.markdown("**Навыки и интересы**")
    selected = st.multiselect(
        "Выберите всё, что вам близко",
        options=meta.get("tags", []),
        format_func=tag_label,
        key="tags",
        help="Чем больше подходящих тегов, тем точнее подбор.",
    )

    custom_raw = st.text_input(
        "Свои темы (через запятую)",
        value="",
        placeholder="необязательно",
        key="custom_raw",
        help="Если нужной темы нет в списке — впишите своими словами.",
    )

    submitted = st.button(
        "Подобрать программу", type="primary", use_container_width=True
    )

    if not submitted:
        return None

    custom_tags = [t.strip().lower() for t in custom_raw.split(",") if t.strip()]
    tags = list(dict.fromkeys(list(selected) + custom_tags))
    if not tags:
        st.error("Выберите хотя бы один навык или интерес.")
        return None

    return {
        "student": {
            "education_tier": TIER_LABEL_BY_RU[tier_ru],
            "education_year": int(year),
            "gpa": gpa_to_model(gpa),
            "program_tags": tags,
        },
        "exclude_uuid": None,
    }


# --- Обратная связь ---


def send_feedback(program_id: str, relevant: bool, student: dict) -> None:
    _, err = api_post(
        "/api/feedback",
        {"program_id": program_id, "relevant": relevant, "student": student, "comment": ""},
    )
    if err:
        st.error(f"Не удалось сохранить оценку: {err}")
    else:
        # Сбрасываем кэш GET-запросов, иначе счётчик в панели покажет старое
        # число ещё пять минут — до истечения ttl у api_get.
        api_get.clear()
        st.toast("Спасибо, оценка сохранена.")


# --- Карточки программ ---


def render_card(item: dict, student: dict, rank: int, compact: bool = False) -> None:
    pct = item["match_percent"]

    with st.container(border=True):
        head = st.columns([0.62, 0.38])
        with head[0]:
            st.markdown(f"**{rank}. {item['program_name']}**")
            st.markdown(
                f'<div class="nir-meta">{item["program_id"]} · '
                f'проходной балл {gpa_to_display(item["minimum_admission_gpa"]):.2f} из 5</div>',
                unsafe_allow_html=True,
            )
        with head[1]:
            st.markdown(
                f'<div class="nir-score" style="text-align:right">{pct}%'
                f'<br><small>соответствие</small></div>',
                unsafe_allow_html=True,
            )
        st.progress(min(pct / 100, 1.0))

        if compact:
            return

        if item["matched_tags"]:
            chips = "".join(
                f'<span class="nir-tag nir-tag-ok">{tag_label(t)}</span>'
                for t in item["matched_tags"]
            )
            st.markdown(f"**Подходит:** {chips}", unsafe_allow_html=True)

        if item["missing_tags"]:
            chips = "".join(
                f'<span class="nir-tag nir-tag-miss">{tag_label(t)}</span>'
                for t in item["missing_tags"]
            )
            st.markdown(f"**Стоит подтянуть:** {chips}", unsafe_allow_html=True)

        with st.expander("Все требования программы"):
            chips = "".join(
                f'<span class="nir-tag">{tag_label(t)}</span>'
                for t in item["skill_requirements"]
            )
            st.markdown(chips, unsafe_allow_html=True)

        fb = st.columns([1, 1, 2])
        with fb[0]:
            if st.button("Подходит", key=f"yes_{item['program_id']}"):
                send_feedback(item["program_id"], True, student)
        with fb[1]:
            if st.button("Не подходит", key=f"no_{item['program_id']}"):
                send_feedback(item["program_id"], False, student)


def render_results(resp: dict, student: dict) -> None:
    meta = resp.get("meta", {})
    items = resp.get("items", [])

    st.markdown('<div class="nir-step">Шаг 2 — результат</div>', unsafe_allow_html=True)

    if meta.get("model_kind") != "ml":
        st.warning(
            "Сервис работает на упрощённом правиле, а не на обученной модели. "
            "Результаты могут быть неточными."
        )

    if not items:
        st.info("Подходящих программ не нашлось. Попробуйте добавить теги.")
        return

    st.subheader("Подходящие программы")
    st.caption(
        f"Проверено {meta.get('programs_count', len(items))} программ каталога. "
        "Процент показывает, насколько профиль соответствует программе."
    )

    detailed = min(3, len(items))
    for i, item in enumerate(items[:detailed], start=1):
        render_card(item, student, i)

    rest = items[detailed:]
    if rest:
        with st.expander(f"Ещё {len(rest)} программ с меньшим соответствием"):
            for i, item in enumerate(rest, start=detailed + 1):
                render_card(item, student, i, compact=True)


# --- Точка входа ---


def render_sidebar(health: dict, meta: dict) -> None:
    with st.sidebar:
        st.markdown("### НИР Matcher")
        st.caption("Подбор научно-исследовательских программ")
        st.divider()
        st.markdown(
            f"В каталоге **{health.get('programs', 0)}** программ "
            f"и **{health.get('tags', 0)}** тегов."
        )
        st.caption(
            "Процент соответствия рассчитывает обученная модель по вашему профилю: "
            "уровень обучения, курс, средний балл и интересы."
        )

        # Счётчик оценок держим на виду, а не в «Технических подробностях»:
        # по нему видно, набралось ли уже достаточно отзывов для переобучения.
        stats = api_get("/api/feedback/stats") or {}
        total = int(stats.get("total", 0))
        yes = int(stats.get("relevant", 0))
        no = int(stats.get("irrelevant", 0))

        st.divider()
        st.markdown(f"**Оценок собрано: {total}**")
        if total:
            st.caption(f"Подходит — {yes}, не подходит — {no}.")
        st.progress(
            min(total / FEEDBACK_TARGET, 1.0),
            text=f"{total} из {FEEDBACK_TARGET} до переобучения",
        )

        with st.expander("Технические подробности"):
            st.caption(f"Источник данных: {API_BASE}")
            st.write(f"Ранжировщик: `{health.get('ranker', '—')}`")
            info = api_get("/api/model/info")
            if info and info.get("kind") == "ml":
                m = info.get("metrics", {})
                st.write(f"ROC-AUC: `{m.get('oof_auc', '—')}`")
                st.write(f"F1: `{m.get('oof_f1', '—')}`")
            elif info:
                st.warning("Обученная модель не загружена.")


def main() -> None:
    st.set_page_config(
        page_title="НИР Matcher — подбор научных программ",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="nir-head">'
        "<h1>НИР Matcher</h1>"
        "<p>Подбор научно-исследовательских программ по вашему профилю. "
        "Заполните анкету — сервис покажет, какие направления подходят вам больше всего.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    health = api_get("/api/health")
    if health is None:
        st.stop()

    meta = api_get("/api/meta")
    if meta is None:
        st.stop()

    render_sidebar(health, meta)

    payload = render_form(meta)
    if payload is not None:
        with st.spinner("Подбираем программы…"):
            resp, err = api_post("/api/match", payload)
        if err:
            st.error(err)
        else:
            # Держим результат в состоянии сессии: иначе после клика по кнопке
            # обратной связи страница перерисовывается и выдача исчезает.
            st.session_state["result"] = resp
            st.session_state["result_student"] = payload["student"]

    if st.session_state.get("result"):
        st.divider()
        render_results(st.session_state["result"], st.session_state["result_student"])


if __name__ == "__main__":
    main()
