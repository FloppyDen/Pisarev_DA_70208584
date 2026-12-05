"""FRONTEND: Streamlit-интерфейс НИР Matcher.

Здесь только представление и вызовы API. Никакой логики матчинга, никаких
обращений к CSV или к модели — всё это на стороне backend. Если интерфейс
надо поменять, меняется этот файл и только он.

Анкета собрана только из полей students.csv: education_tier, education_year,
gpa, program_tags. Демо-значений в форме нет: стартовые значения и профиль
для подстановки берутся из реального students.csv через /api/students.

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

st.set_page_config(page_title="НИР Matcher", page_icon="🎓", layout="wide")


# --- Работа с API ---


@st.cache_data(ttl=300)
def api_get(path: str):
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Бэкенд недоступен ({exc}). Запустите: python app.py api")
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


def median(values):
    s = sorted(values)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def student_label(s: dict) -> str:
    return (
        f"{s['uuid'][:8]} · {s['program_id']} ({s['program_name']}) · "
        f"{s['education_tier']}, {s['education_year']} курс · GPA {s['gpa']:.2f}"
    )


# --- Шаг 1: форма опроса (только поля из students.csv) ---


def init_state(students: list, meta: dict) -> None:
    """Стартовые значения — из реального CSV, а не из головы разработчика."""
    if "tiers" in st.session_state:
        return
    first = students[0] if students else None
    st.session_state["tiers"] = meta.get("tiers", ["undergraduate", "graduate", "postgraduate"])
    st.session_state["years"] = meta.get("years", [1, 2, 3, 4])
    st.session_state["tier"] = first["education_tier"] if first else "undergraduate"
    st.session_state["year"] = int(first["education_year"]) if first else 1
    st.session_state["gpa"] = float(first["gpa"]) if first else round(median([s["gpa"] for s in students]), 2)
    st.session_state["tags"] = list(first["program_tags"]) if first else []
    st.session_state["exclude_uuid"] = first["uuid"] if first else None
    st.session_state["source_label"] = student_label(first) if first else ""


def apply_real_student() -> None:
    """Callback: подставить профиль выбранного реального ученика."""
    label = st.session_state.get("source_student")
    picked = st.session_state.get("_by_label", {}).get(label)
    if not picked:
        return
    st.session_state["tier"] = picked["education_tier"]
    st.session_state["year"] = int(picked["education_year"])
    st.session_state["gpa"] = float(picked["gpa"])
    st.session_state["tags"] = list(picked["program_tags"])
    st.session_state["exclude_uuid"] = picked["uuid"]
    st.session_state["source_label"] = student_label(picked)


def render_form(meta: dict, students: list) -> dict | None:
    st.subheader("Анкета ученика")

    labels = [student_label(s) for s in students]
    st.session_state["_by_label"] = {student_label(s): s for s in students}

    st.selectbox(
        f"Профиль из реального датасета (students.csv, {len(students)} записей)",
        options=labels,
        key="source_student",
        on_change=apply_real_student,
        help="Выбранная запись подставляется в анкету как есть. Этот ученик исключается "
             "из списка похожих, иначе он сравнится сам с собой.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Уровень обучения", st.session_state["tiers"], key="tier")
    with c2:
        st.select_slider("Курс", options=st.session_state["years"], key="year")
    with c3:
        st.number_input(
            "GPA", min_value=0.0, max_value=4.0, step=0.01, format="%.2f", key="gpa"
        )

    st.markdown("**Теги навыков и интересов** (`program_tags`)")
    st.multiselect(
        "program_tags",
        options=meta.get("tags", []),
        key="tags",
        help="Словарь тегов собран из programs.csv и students.csv. Основной сигнал отбора.",
    )
    custom_raw = st.text_input(
        "Свой тег (через запятую, опционально)",
        value="",
        help="Теги вне словаря попадут в профиль как есть",
    )
    custom_tags = [t.strip().lower() for t in custom_raw.split(",") if t.strip()]

    st.caption(
        f"Профиль-источник: {st.session_state['source_label'] or '—'} · "
        f"исключается из сравнения: {st.session_state['exclude_uuid'] or 'нет'}"
    )

    st.divider()
    if not st.button("🔍 Подобрать НИР", type="primary", use_container_width=True):
        return None

    tags = list(dict.fromkeys(st.session_state["tags"] + custom_tags))
    if not tags:
        st.error("Выберите хотя бы один тег навыка/интереса.")
        return None

    return {
        "student": {
            "education_tier": st.session_state["tier"],
            "education_year": int(st.session_state["year"]),
            "gpa": float(st.session_state["gpa"]),
            "program_tags": tags,
        },
        "exclude_uuid": st.session_state["exclude_uuid"],
    }


# --- Шаг 15: обратная связь ---


def send_feedback(program_id: str, relevant: bool, student: dict):
    _, err = api_post(
        "/api/feedback",
        {"program_id": program_id, "relevant": relevant, "student": student, "comment": ""},
    )
    if err:
        st.error(f"Не удалось отправить оценку: {err}")
    else:
        st.toast("Спасибо! Оценка сохранена для дообучения модели 📈")


# --- Шаг 14: карточки программ ---


def render_neighbors(meta: dict):
    """Сравнение с реальными учениками — то, ради чего и подключён students.csv."""
    neighbors = meta.get("neighbors", [])
    if not neighbors:
        return
    with st.expander(
        f"👥 Похожие реальные ученики ({len(neighbors)} из {meta.get('students_in_dataset', 0)} в датасете)",
        expanded=True,
    ):
        st.caption(
            f"Вес голоса соседей в итоговом скоре: {meta.get('neighbor_blend', 0):.0%}. "
            "Похожесть: теги (jaccard + cosine), близость GPA, уровень и курс."
        )
        st.dataframe(
            [
                {
                    "uuid": n["uuid"][:8],
                    "программа": n["program_id"],
                    "уровень": n["education_tier"],
                    "курс": n["education_year"],
                    "GPA": round(n["gpa"], 2),
                    "похожесть": round(n["similarity"], 3),
                    "общие теги": ", ".join(n["shared_tags"]),
                }
                for n in neighbors
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_results(resp: dict, student: dict):
    meta = resp.get("meta", {})
    items = resp.get("items", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Программ оценено", meta.get("programs_count", len(items)))
    c2.metric("Ранжировщик", meta.get("ranker", "—"))
    c3.metric("Учеников в сравнении", meta.get("students_in_dataset", 0))
    c4.metric("Время", f"{meta.get('elapsed_ms', 0)} мс")

    if meta.get("model_kind") != "ml":
        st.warning(
            "Активна эвристика, а не обученная модель. Запустите `python -m ml.train` "
            "и `POST /api/model/reload` — иначе «реальные данные» в скоре только соседи."
        )

    render_neighbors(meta)

    if not items:
        st.info("Программ нет — проверьте данные programs.csv")
        return

    for item in items:
        pct = item["match_percent"]
        icon = "🟢" if pct >= 70 else ("🟠" if pct >= 45 else "⚪")

        with st.container(border=True):
            head = st.columns([0.6, 0.15, 0.25])
            with head[0]:
                st.markdown(f"**{icon} {item['program_name']}**")
                st.caption(
                    f"{item['program_id']} · мин. GPA: {item['minimum_admission_gpa']:.2f}"
                )
            with head[1]:
                st.metric("Подход", f"{pct}%")
            with head[2]:
                st.progress(min(pct / 100, 1.0))

            support, share = item.get("neighbor_support", 0), item.get("neighbor_share", 0)
            k = meta.get("neighbor_k", 0)
            if k:
                st.caption(
                    f"👥 {support} из {k} похожих реальных учеников учатся здесь "
                    f"({share:.0%} голоса соседей)"
                )

            req_line = " · ".join(f"`{t}`" for t in item["skill_requirements"])
            st.markdown(f"Требования: {req_line}")

            if item["matched_tags"]:
                st.markdown(
                    "**✅ Совпавшие теги:** " + " · ".join(f"`{t}`" for t in item["matched_tags"])
                )
            if item["missing_tags"]:
                st.markdown(
                    "**📌 Чего не хватает:** " + " · ".join(f"`{t}`" for t in item["missing_tags"])
                )

            with st.expander("Почему такой скор? (вклад признаков)"):
                st.write(
                    " · ".join(
                        f"{e['feature']} = {e['value']} → {e['contribution']:+.3f}"
                        for e in item["explanation"]
                    )
                )
                st.caption(
                    f"скор модели {item['match_score']:.3f} · "
                    f"из них голос реальных соседей {share:.3f}"
                )

            fb = st.columns([1, 1, 4])
            with fb[0]:
                if st.button("👍 Релевантно", key=f"ok_{item['program_id']}"):
                    send_feedback(item["program_id"], True, student)
            with fb[1]:
                if st.button("👎 Не релевантно", key=f"no_{item['program_id']}"):
                    send_feedback(item["program_id"], False, student)


def main():
    st.title("🎓 НИР Matcher")
    st.caption(
        "Подбор НИР-программ по анкете. Анкета — поля students.csv, "
        "сравнение — с реальными учениками из того же файла."
    )

    health = api_get("/api/health")
    if health is None:
        st.stop()

    meta = api_get("/api/meta")
    if meta is None:
        st.stop()

    students_data = api_get("/api/students")
    if students_data is None:
        st.stop()
    students = students_data.get("items", [])

    init_state(students, meta)

    st.sidebar.success(
        f"Бэкенд OK · модель: **{health.get('ranker', '—')}** ({health.get('model_kind', '—')})"
    )
    st.sidebar.caption(
        f"Программ: {health.get('programs', 0)} · тегов: {health.get('tags', 0)} · "
        f"реальных учеников: {students_data.get('count', 0)}"
    )
    st.sidebar.caption(f"Источник данных: {students_data.get('source', '—')}")

    with st.sidebar:
        st.divider()
        st.markdown("#### Модель и качество")
        info = api_get("/api/model/info")
        if info:
            if info.get("kind") == "ml":
                m = info.get("metrics", {})
                st.write(
                    f"OOF ROC-AUC: **{m.get('oof_auc', '—')}** · F1: **{m.get('oof_f1', '—')}**"
                )
                loo = m.get("neighbor_loo", {})
                if loo:
                    st.write(
                        f"Соседи (leave-one-out): Recall@1 **{loo.get('neighbor_recall_at_1', '—')}** "
                        f"· @3 **{loo.get('neighbor_recall_at_3', '—')}** "
                        f"(случайный уровень {loo.get('baseline_random_at_1', '—')})"
                    )
                fi = m.get("feature_importance", {})
                if fi:
                    with st.expander("Важность признаков"):
                        for name, v in sorted(fi.items(), key=lambda kv: -kv[1]):
                            st.progress(min(v, 1.0), text=f"{name}: {v:.2f}")
            else:
                st.warning("Обученной модели нет — работает эвристика.")
                st.code("python -m ml.train", language="bash")

        stats = api_get("/api/feedback/stats")
        if stats:
            st.divider()
            st.markdown("#### Обратная связь (Шаги 15–16)")
            st.write(
                f"Оценок: **{stats['total']}** (👍 {stats['relevant']} / 👎 {stats['irrelevant']})"
            )

    payload = render_form(meta, students)
    if payload is not None:
        with st.spinner("Считаем соответствие…"):
            resp, err = api_post("/api/match", payload)
        if err:
            st.error(err)
        else:
            st.divider()
            render_results(resp, payload["student"])


if __name__ == "__main__":
    main()
