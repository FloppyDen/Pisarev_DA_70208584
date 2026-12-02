"""НИР Matcher — Streamlit-клиент (Шаги 1–2, 14, 15).

Запуск (из корня проекта, бэкенд должен работать на :8000):
    streamlit run streamlit_app/app.py
"""

import json

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="НИР Matcher", page_icon="🔬", layout="wide")

# --- Работа с API ---


@st.cache_data(ttl=300)
def api_get(path: str):
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Бэкенд недоступен ({exc}). Запустите uvicorn backend.main:app --port 8000")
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
        return None, f"Бэкенд недоступен: {exc}"


# --- Шаг 1: форма ввода ---


def render_search_form(meta: dict):
    """Форма запроса: тема, ключевые слова, область науки, фильтры, навыки."""
    st.subheader("Поиск научно-исследовательских проектов")

    query_topic = st.text_area(
        "Тема / интересы НИР *",
        value="машинное обучение для анализа медицинских данных",
        height=80,
        help="Опишите предметную область и интересы — это главный сигнал поиска",
    )

    keywords_raw = st.text_input(
        "Ключевые слова (через запятую)",
        value="машинное обучение, нейросети, python",
        help="Уточняют поиск: повышают вклад признака keyword_overlap",
    )
    keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]

    left, right = st.columns(2)
    with left:
        science_field = st.selectbox(
            "Область науки",
            [""] + list(meta.get("science_fields", [])),
        )
    with right:
        degree = st.selectbox(
            "Степень ученика",
            ["любая"] + [d for d in meta.get("degrees", []) if d != "любая"],
        )

    left, mid, right = st.columns(3)
    with left:
        region = st.selectbox("Регион", ["любой"] + [r for r in meta.get("regions", []) if r != "любой"])
    with mid:
        employment = st.selectbox(
            "Занятость", ["любая"] + [e for e in meta.get("employments", []) if e != "любая"]
        )
    with right:
        st.caption("Навыки задаёте в блоке ниже")

    st.markdown("**Навыки ученика** (название + самооценка 0–100)")
    skill_name = st.text_input(
        "Название навыка",
        value="Python",
        help="Нажмите «Добавить навык», чтобы внести его в профиль",
    )
    skill_score = st.slider("Самооценка навыка", 0, 100, 70)
    if st.button("➕ Добавить навык"):
        name = skill_name.strip()
        if name and name not in st.session_state.skills:
            st.session_state.skills[name] = skill_score
        elif name:
            st.session_state.skills[name] = skill_score  # обновить оценку
        st.rerun()

    if st.session_state.skills:
        rows = [{"Навык": k, "Оценка": v} for k, v in st.session_state.skills.items()]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        del_name = st.selectbox("Удалить навык", [""] + list(st.session_state.skills))
        if del_name and st.button("🗑 Удалить выбранный"):
            st.session_state.skills.pop(del_name, None)
            st.rerun()

    return query_topic, keywords, science_field or None, degree, region, employment


# --- Шаг 2: клиентская валидация ---


def validate(query_topic: str, skills: dict) -> str | None:
    """Возвращает текст ошибки или None, если форма корректна."""
    if len(query_topic.strip()) < 3:
        return "Тема запроса слишком короткая: минимум 3 символа."
    if len(query_topic) > 500:
        return "Тема запроса слишком длинная (максимум 500 символов)."
    for name, score in skills.items():
        if not name.strip():
            return "Пустое имя навыка в профиле."
        if not isinstance(score, int) or not 0 <= score <= 100:
            return f"Оценка навыка «{name}» должна быть целым числом 0–100."
    return None


# --- Шаг 14: карточки результатов ---


def render_results(resp: dict):
    """Карточки проектов: скор, навыки, вклад признаков, кнопки оценки (Шаг 15)."""
    meta = resp.get("meta", {})
    items = resp.get("items", [])

    cols = st.columns(4)
    cols[0].metric("Найдено кандидатов", meta.get("candidates_found", 0))
    cols[1].metric("В выдаче", len(items))
    if meta.get("relaxed_filters"):
        cols[2].metric("Ослабленные фильтры", len(meta["relaxed_filters"]))
    if meta.get("dropped_closed"):
        cols[3].metric("Скрыто закрытых", meta["dropped_closed"])

    st.caption(
        f"Ранжировщик: `{meta.get('ranker', '—')}` · время конвейера: {meta.get('elapsed_ms', 0)} мс"
    )
    if meta.get("relaxed_filters"):
        with st.expander("Фильтры были ослаблены (Шаг 8)"):
            st.write("\n".join(f"• {r}" for r in meta["relaxed_filters"]))

    if not items:
        st.info("По запросу ничего не найдено. Попробуйте расширить тему или добавить ключевые слова.")
        return

    sort_mode = st.radio(
        "Сортировка",
        ["По релевантности", "По сходству текста", "По покрытию навыков"],
        horizontal=True,
    )
    if sort_mode == "По сходству текста":
        items = sorted(items, key=lambda x: x["text_similarity"], reverse=True)
    elif sort_mode == "По покрытию навыков":
        items = sorted(items, key=lambda x: x["skill_match_score"], reverse=True)

    for item in items:
        pct = item["match_percent"]
        color = "green" if pct >= 70 else ("orange" if pct >= 45 else "gray")
        icon = "🟢" if pct >= 70 else ("🟠" if pct >= 45 else "⚪")

        with st.container(border=True):
            head = st.columns([0.62, 0.13, 0.25])
            with head[0]:
                st.markdown(f"**{icon} {item['title']}**")
                st.caption(
                    f"{item['science_field']} · {item['region']} · {item['employment']} · "
                    f"степень: {', '.join(item['degrees']) or 'любая'}"
                    + ("" if item["is_open"] else " · ⛔ набор закрыт (исключён в Шаге 11)")
                )
            with head[1]:
                st.metric("Подход", f"{pct}%")
            with head[2]:
                st.progress(min(pct / 100, 1.0))

            if item["description"]:
                st.write(item["description"])

            c1, c2 = st.columns(2)
            with c1:
                if item["matched_skills"]:
                    st.markdown("**✅ Совпавшие навыки**")
                    st.write(
                        " · ".join(
                            f"`{m['name']}` ({m['student']}/{m['required']})" for m in item["matched_skills"]
                        )
                    )
                else:
                    st.markdown("**✅ Совпавшие навыки** — нет")
            with c2:
                if item["missing_skills"]:
                    st.markdown("**📌 Что подтянуть**")
                    st.write(
                        " · ".join(
                            f"`{m['name']}` (есть {m['student']}, нужно {m['required']})"
                            for m in item["missing_skills"]
                        )
                    )
                else:
                    st.markdown("**📌 Что подтянуть** — всё уже есть 🎉")

            with st.expander("Почему такой скор? (вклад признаков, Шаг 12)"):
                st.write(
                    " · ".join(
                        f"{e['feature']} = {e['value']} → +{e['contribution']:.3f}"
                        for e in item["explanation"]
                    )
                )

            # Шаг 15: обратная связь
            fb_cols = st.columns([1, 1, 4])
            with fb_cols[0]:
                if st.button("👍 Релевантно", key=f"ok_{item['project_id']}"):
                    send_feedback(item, True)
            with fb_cols[1]:
                if st.button("👎 Не релевантно", key=f"no_{item['project_id']}"):
                    send_feedback(item, False)


def send_feedback(item: dict, relevant: bool):
    """Отправляем оценку на /api/feedback (позже — топливо для Шага 16)."""
    payload = {
        "project_id": item["project_id"],
        "relevant": relevant,
        "query_topic": st.session_state.get("last_query_topic", ""),
        "keywords": st.session_state.get("last_keywords", []),
        "skills": st.session_state.get("last_skills", {}),
        "comment": "",
    }
    _, err = api_post("/api/feedback", payload)
    if err:
        st.error(f"Не удалось отправить оценку: {err}")
    else:
        st.toast("Спасибо! Оценка сохранена — она поможет дообучить модель 📈")


# --- Собираем страницу ---


def main():
    if "skills" not in st.session_state:
        st.session_state.skills = {}
    if "results" not in st.session_state:
        st.session_state.results = None

    st.title("🔬 НИР Matcher")
    st.caption(
        "Подбор научно-исследовательских проектов под профиль ученика: "
        "текстовый поиск, покрытие навыков и ML-ранжирование"
    )

    health = api_get("/api/health")
    if health is None:
        st.stop()
    st.sidebar.success(f"Бэкенд: OK · индекс: {health.get('projects_indexed', 0)} проектов")
    st.sidebar.caption(f"Версия API: {health.get('version', '—')}")

    meta = api_get("/api/meta")
    if meta is None:
        st.stop()

    with st.sidebar:
        st.divider()
        st.markdown("#### Обратная связь (Шаги 15–16)")
        stats = api_get("/api/feedback/stats")
        if stats:
            st.write(
                f"Собрано оценок: **{stats['total']}** "
                f"(релевантных: {stats['relevant']}, нерелевантных: {stats['irrelevant']})"
            )
            st.progress((stats["relevant"] / stats["total"]) if stats["total"] else 0.0)
        st.caption("Оценки копятся в feedback.jsonl — из них соберём датасет дообучения.")

    query_topic, keywords, science_field, degree, region, employment = render_search_form(meta)

    do_search = st.button("🔍 Найти проекты", type="primary", use_container_width=True)
    if do_search:
        error = validate(query_topic, st.session_state.skills)
        if error:
            st.error(error)  # Шаг 2: ошибка -> возврат к форме
        else:
            payload = {
                "query_topic": query_topic,
                "keywords": keywords,
                "science_field": science_field,
                "skills": st.session_state.skills,
                "filters": {"degree": degree, "region": region, "employment": employment},
            }
            st.session_state.last_query_topic = query_topic
            st.session_state.last_keywords = keywords
            st.session_state.last_skills = dict(st.session_state.skills)
            with st.spinner("Ищем подходящие НИР…"):
                resp, err = api_post("/api/search", payload)
            if err:
                st.error(err)
            else:
                st.session_state.results = resp
                st.rerun()

    if st.session_state.results is not None:
        st.divider()
        render_results(st.session_state.results)


if __name__ == "__main__":
    main()
