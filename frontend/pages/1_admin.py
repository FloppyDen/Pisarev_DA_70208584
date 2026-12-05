"""Страница управления: данные для обучения, запуск обучения, версии моделей.

Отдельная страница Streamlit (`frontend/pages/`), а не вкладка в лицейском
интерфейсе: абитуриенту незачем видеть кнопки, которые перезаписывают модель.
Streamlit сам добавляет переход в боковую панель, как только рядом появляется
папка `pages/`.

Логики здесь нет — как и в `app.py`. Всё, что связано с файлами и обучением,
делает API: страница только собирает форму, показывает ответ и повторяет запрос
статуса, пока обучение не закончится.
"""

import sys
import time
from pathlib import Path

import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import API_BASE, api_delete, api_get_now, api_post, api_upload  # noqa: E402

st.set_page_config(page_title="Управление — НИР Matcher", page_icon=None, layout="wide")

KIND_RU = {
    "pairs": "пары",
    "students": "анкеты",
    "unknown": "неизвестно",
    "broken": "битый",
}


def mb(value) -> str:
    try:
        return f"{float(value):.2f} МБ"
    except (TypeError, ValueError):
        return "—"


def metric_line(metrics: dict) -> str:
    if not metrics:
        return "—"
    auc = metrics.get("oof_auc")
    f1 = metrics.get("oof_f1")
    parts = []
    if auc is not None:
        parts.append(f"AUC {float(auc):.3f}")
    if f1 is not None:
        parts.append(f"F1 {float(f1):.3f}")
    return " · ".join(parts) or "—"


# ------------------------------------------------------------------ шапка

st.title("Управление данными и моделями")
st.caption(
    "Служебная страница: загрузка датасетов, обучение, переключение версий модели. "
    "Всё, что здесь происходит, доступно и из терминала теми же командами."
)

overview = api_get_now("/api/admin/overview")
if overview is None:
    st.stop()

active = overview.get("active", {})
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ранжировщик", overview.get("ranker", "—"), help="Модель, которой сейчас отвечает API")
c2.metric("Размер модели", mb(active.get("size_mb")))
c3.metric("Версий сохранено", overview.get("versions", 0))
c4.metric("Файлов данных", overview.get("datasets", 0))

if not active.get("exists"):
    st.warning(
        "Файла активной модели нет — работает эвристика. Обучите модель на вкладке "
        "«Обучение» или загрузите готовый файл на вкладке «Модели»."
    )
else:
    st.caption(
        f"Активная модель: `{active.get('path')}` · изменена {active.get('modified')} · "
        f"sha256 {active.get('sha')}"
    )

tab_data, tab_train, tab_models, tab_scrape = st.tabs(
    ["Данные", "Обучение", "Модели", "GradCafe"]
)


# ------------------------------------------------------------------ данные

with tab_data:
    st.subheader("Файлы для обучения")
    st.caption(
        "Список собран с диска: `ml/incoming`, `ml/datasets`, `backend/data` и всё, "
        "что вы загружали ранее."
    )

    datasets_payload = api_get_now("/api/admin/datasets") or {}
    items = datasets_payload.get("items", [])
    files = [i for i in items if i.get("kind") != "broken"]

    if not files:
        st.info("Файлов не нашлось — загрузите первый через форму ниже.")
        chosen = None
    else:
        labels = [
            f"{KIND_RU.get(i['kind'], i['kind'])} · {mb(i['size_mb'])} · {i['path']}"
            for i in files
        ]
        picked = st.selectbox("Файл", labels, index=0)
        chosen = files[labels.index(picked)]["path"]

    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Проверить", key="adm_inspect_btn", disabled=chosen is None):
        with st.spinner("Читаю файл…"):
            resp, err = api_post("/api/admin/datasets/inspect", {"path": chosen})
        st.session_state["adm_inspect"] = resp if not err else {"error": err}

    with b2.popover("Сохранить копию", disabled=chosen is None):
        st.caption("Пригодится, если файл лежит в `uploads/` и его может перетереть следующий импорт.")
        new_name = st.text_input("Имя в ml/incoming/", value="pairs_working.csv")
        if st.button("Сохранить", key="adm_copy_btn"):
            resp, err = api_post("/api/admin/datasets/save", {"path": chosen, "name": new_name})
            if err:
                st.error(err)
            else:
                st.success(f"Сохранено: {resp['path']}")
                st.rerun()

    result = st.session_state.get("adm_inspect")
    if result:
        if result.get("error"):
            st.error(result["error"])
        else:
            st.markdown(f"**{result['name']}** · {mb(result.get('size_mb'))}")
            stats = result.get("stats", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Строк", stats.get("rows", "—"))
            k2.metric("Учеников", stats.get("students") or "—")
            k3.metric("Программ", stats.get("programs") or "—")
            rate = stats.get("positive_rate")
            k4.metric("Доля позитивов", f"{rate:.1%}" if isinstance(rate, float) else "—")

            for problem in result.get("problems", []):
                st.error(problem)
            for warning in result.get("warnings", []):
                st.warning(warning)
            if result.get("ok"):
                st.success(
                    "Файл годится для обучения: обязательные колонки на месте. "
                    "Запустить можно на вкладке «Обучение»."
                )
            if result.get("preview"):
                with st.expander("Первые строки"):
                    st.dataframe(result["preview"], use_container_width=True)

    st.divider()
    st.subheader("Загрузить с диска")
    uploaded = st.file_uploader(
        "CSV или JSONL с парами «ученик × программа»",
        type=["csv", "jsonl", "json"],
        key="adm_uploader",
    )
    if uploaded is not None and st.button("Загрузить файл", key="adm_upload_btn"):
        resp, err = api_upload(
            "/api/admin/datasets/upload", uploaded.name, uploaded.getvalue()
        )
        if err:
            st.error(err)
        else:
            st.success(f"Сохранено: {resp['path']} ({mb(resp['size_mb'])})")
            st.session_state["adm_inspect"] = resp.get("inspect")
            st.rerun()

    st.divider()
    st.subheader("Загрузить из интернета")
    st.caption(
        "Прямая ссылка подходит для Kaggle, HuggingFace, GitHub и presigned-ссылок "
        "облачных хранилищ — для всех это обычный GET."
    )

    kaggle = datasets_payload.get("kaggle", {})
    source = st.radio(
        "Источник", ["Прямая ссылка", "Kaggle"], horizontal=True, key="adm_source"
    )

    if source == "Прямая ссылка":
        url = st.text_input(
            "URL",
            placeholder="https://.../pairs.csv",
            key="adm_url",
        )
        if st.button("Скачать", key="adm_fetch_btn", disabled=not url.strip()):
            with st.spinner("Качаю…"):
                resp, err = api_post("/api/admin/datasets/fetch", {"url": url.strip()})
            if err:
                st.error(err)
            else:
                st.success(f"Скачано: {resp['path']} ({mb(resp['size_mb'])})")
                st.session_state["adm_inspect"] = resp.get("inspect")
                st.rerun()
    else:
        if not kaggle.get("ready"):
            st.warning(f"Kaggle не настроен. {kaggle.get('hint') or ''}")
        slug = st.text_input("Датасет", placeholder="owner/name", key="adm_kaggle")
        kfile = st.text_input("Файл внутри датасета (необязательно)", key="adm_kaggle_file")
        if st.button(
            "Скачать с Kaggle", key="adm_kaggle_btn", disabled=not kaggle.get("ready") or not slug.strip()
        ):
            with st.spinner("Качаю с Kaggle…"):
                resp, err = api_post(
                    "/api/admin/datasets/fetch",
                    {"kaggle": slug.strip(), "filename": kfile.strip() or None},
                )
            if err:
                st.error(err)
            else:
                st.success(f"Скачано: {resp['path']} ({mb(resp['size_mb'])})")
                st.session_state["adm_inspect"] = resp.get("inspect")
                st.rerun()


# ------------------------------------------------------------------ обучение

with tab_train:
    st.subheader("Обучение модели")
    st.caption(
        "Запускается `python -m ml.train` отдельным процессом. API продолжает "
        "отвечать на запросы подбора, пока идёт обучение."
    )

    pairs_files = [i for i in items if i.get("kind") == "pairs"]
    if not pairs_files:
        st.warning("Нет ни одного файла с парами — сначала загрузите данные на вкладке «Данные».")
        pairs_path = None
    else:
        options = ["canonical — метки из students.csv"] + [i["path"] for i in pairs_files]
        chosen_pair = st.selectbox("Источник пар", options, index=1 if len(options) > 1 else 0)
        pairs_path = "canonical" if chosen_pair.startswith("canonical") else chosen_pair

    t1, t2, t3 = st.columns([1, 1, 2])
    folds = t1.slider("Фолдов кросс-валидации", 2, 10, 5)
    with_loo = t2.checkbox("Считать leave-one-out", value=True)
    label = t3.text_input("Метка версии", placeholder="например, отзывы_500", key="adm_label")
    activate_after = st.checkbox(
        "Сделать модель активной сразу после обучения", value=True
    )

    started = st.button("Обучить", type="primary", key="adm_train_btn", disabled=pairs_path is None)

    if started and pairs_path:
        st.session_state.pop("adm_job", None)
        resp, err = api_post(
            "/api/admin/train",
            {
                "pairs": pairs_path,
                "folds": folds,
                "with_loo": with_loo,
                "label": label.strip() or None,
                "activate_after": activate_after,
            },
        )
        if err:
            st.error(err)
        else:
            st.session_state["adm_job"] = resp["id"]
            st.rerun()

    job_id = st.session_state.get("adm_job")
    if job_id:
        job = api_get_now(f"/api/admin/train/{job_id}")
        if job:
            status = job.get("status")
            if status == "running":
                st.info(f"Обучение идёт… команда: `{job.get('command')}`")
                with st.expander("Лог", expanded=True):
                    st.code("\n".join(job.get("log", [])[-40:]) or "…", language="text")
                time.sleep(1.5)
                st.rerun()
            elif status == "done":
                st.success(f"Готово за {job.get('started_at')} → {job.get('finished_at')}")
                metrics = job.get("metrics") or {}
                m1, m2, m3 = st.columns(3)
                m1.metric("ROC-AUC", f"{metrics.get('oof_auc', 0):.3f}" if metrics.get("oof_auc") else "—")
                m2.metric("AP", f"{metrics.get('oof_ap', 0):.3f}" if metrics.get("oof_ap") else "—")
                m3.metric("F1", f"{metrics.get('oof_f1', 0):.3f}" if metrics.get("oof_f1") else "—")
                if job.get("version"):
                    st.write(f"Снимок модели: `{job['version']}`")
                if job.get("activated"):
                    st.write(f"Активный ранжировщик: `{job['activated']}`")
                if job.get("post_error"):
                    st.warning(job["post_error"])
                with st.expander("Лог обучения", expanded=False):
                    st.code("\n".join(job.get("log", [])), language="text")
                if st.button("Сбросить статус", key="adm_job_reset"):
                    st.session_state.pop("adm_job", None)
                    st.rerun()
            else:
                st.error(f"Обучение упало, код {job.get('returncode')}.")
                st.code("\n".join(job.get("log", [])[-40:]), language="text")
                if st.button("Сбросить статус", key="adm_job_reset_fail"):
                    st.session_state.pop("adm_job", None)
                    st.rerun()

    history = api_get_now("/api/admin/train") or {}
    if history.get("items"):
        with st.expander("История запусков в этой сессии", expanded=False):
            st.dataframe(history["items"], use_container_width=True)


# ------------------------------------------------------------------ модели

with tab_models:
    st.subheader("Версии модели")
    st.caption(
        "Версия — копия `ranker.joblib` в `ml/model/versions/` вместе с метриками "
        "на момент снимка. Активация возвращает её на место активной модели."
    )

    payload = api_get_now("/api/admin/models") or {}
    versions = payload.get("items", [])

    if versions:
        rows = [
            {
                "": "активна" if v["active"] else "",
                "Файл": v["name"],
                "Метка": v.get("label"),
                "Метрики": metric_line(v.get("metrics", {})),
                "Размер": mb(v["size_mb"]),
                "Создана": v.get("created_at"),
            }
            for v in versions
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("Сохранённых версий пока нет — активная модель существует в единственном экземпляре.")

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Сохранить текущую как версию**")
        snap_label = st.text_input("Метка", placeholder="например, до_фидбэка", key="adm_snap_label")
        if st.button("Сохранить версию", key="adm_snap_btn"):
            resp, err = api_post("/api/admin/models/save", {"label": snap_label.strip() or None})
            if err:
                st.error(err)
            else:
                st.success(f"Создана версия `{resp['name']}`")
                st.rerun()

    with c2:
        st.markdown("**Загрузить модель из файла**")
        model_file = st.file_uploader(
            ".joblib, полученный из ml/train.py", type=["joblib", "pkl"], key="adm_model_file"
        )
        activate_now = st.checkbox("Активировать сразу", value=False, key="adm_model_activate")
        if model_file is not None and st.button("Загрузить модель", key="adm_model_upload_btn"):
            resp, err = api_upload(
                "/api/admin/models/upload",
                model_file.name,
                model_file.getvalue(),
                params={"activate": str(activate_now).lower()},
            )
            if err:
                st.error(err)
            else:
                st.success(f"Загружено: `{resp['name']}`, признаков {resp['model']['features']}")
                st.rerun()

    st.divider()
    st.markdown("**Переключение**")
    if versions:
        names = [v["name"] for v in versions]
        target = st.selectbox("Версия для активации", names, key="adm_activate_select")
        a1, a2, _ = st.columns([1, 1, 2])
        if a1.button("Активировать", type="primary", key="adm_activate_btn"):
            resp, err = api_post("/api/admin/models/activate", {"name": target})
            if err:
                st.error(err)
            else:
                st.success(f"Активна версия `{resp['version']}`, ранжировщик `{resp['ranker']}`")
                st.rerun()
        if a2.button("Удалить", key="adm_delete_btn"):
            resp, err = api_delete(f"/api/admin/models/{target}")
            if err:
                st.error(err)
            else:
                st.success(f"Удалено: {resp['deleted']}")
                st.rerun()

    st.caption(
        "Кнопка ниже нужна, когда модель переобучили в терминале: файл на диске уже "
        "новый, а сервис держит старый в памяти."
    )
    if st.button("Перечитать модель с диска", key="adm_reload_btn"):
        resp, err = api_post("/api/admin/models/reload", {})
        if err:
            st.error(err)
        else:
            st.success(f"Подхвачено: `{resp['ranker']}`")


# ------------------------------------------------------------------ GradCafe

with tab_scrape:
    st.subheader("Сбор данных с The GradCafe")
    st.caption(
        "Витрина результатов зарубежных программ: направление, уровень, решение, GPA. "
        "Нужна как внешний ориентир по GPA, а не как обучающие пары — тегов и наших "
        "`program_id` там нет."
    )

    seasons = ["Fall 2026", "Spring 2027", "Spring 2026", "Fall 2025", ""]
    c1, c2, c3 = st.columns(3)
    season = c1.selectbox(
        "Сезон", seasons, index=0, key="gc_season",
        format_func=lambda s: s or "любой",
    )
    degree = c2.selectbox("Уровень", ["", "PhD", "Masters", "MFA"], key="gc_degree",
                          format_func=lambda s: s or "любой")
    decision = c3.selectbox("Решение", ["", "Accepted", "Rejected"], key="gc_decision",
                            format_func=lambda s: s or "любое")

    c4, c5, c6 = st.columns(3)
    target = c4.slider("Сколько записей", 20, 2000, 400, step=20, key="gc_target")
    delay = c5.slider("Пауза между запросами, с", 1.0, 5.0, 1.5, step=0.5, key="gc_delay")
    c6.metric("Страниц будет", target // 20 + 1)

    st.caption(
        f"Сайт содержит около 950 тысяч записей; берётся последний срез, поэтому "
        f"выборка смещена по свежести. {target} записей — примерно "
        f"{int(target // 20 * delay)} секунд запросов."
    )

    if st.button("Собрать", type="primary", key="gc_start"):
        st.session_state.pop("gc_job", None)
        resp, err = api_post(
            "/api/admin/scrape",
            {
                "target": target,
                "season": season or None,
                "degree": degree or None,
                "decision": decision or None,
                "delay": delay,
            },
        )
        if err:
            st.error(err)
        else:
            st.session_state["gc_job"] = resp["id"]
            st.rerun()

    job_id = st.session_state.get("gc_job")
    if job_id:
        job = api_get_now(f"/api/admin/scrape/{job_id}")
        if job:
            meta = job.get("meta") or {}
            if job.get("status") == "running":
                collected = meta.get("collected") or 0
                st.info(f"Собираю: {collected} из {target} записей")
                st.progress(min(collected / max(target, 1), 1.0))
                with st.expander("Журнал", expanded=True):
                    st.code("\n".join((job.get("log") or [])[-15:]) or "…", language="text")
                time.sleep(1.5)
                st.rerun()
            elif job.get("status") == "done":
                res = job.get("result") or {}
                st.success(f"Собрано {res.get('records')} записей из {res.get('total')} в срезе")
                with st.expander("Журнал", expanded=False):
                    st.code("\n".join(job.get("log") or []), language="text")
                st.session_state["gc_file"] = res.get("path")
            else:
                st.error("Сбор не удался — смотрите журнал")
                st.code("\n".join((job.get("log") or [])[-20:]), language="text")

    # --- разбор: и загруженный, и просто выбранный файл
    grad_files = [
        i for i in items
        if i["path"].startswith("ml/incoming/uploads/gradcafe_") and i["path"].endswith(".csv")
    ]
    if grad_files:
        st.divider()
        st.markdown("**Сводка по выгрузке**")
        labels = [f"{mb(f['size_mb'])} · {f['path']}" for f in grad_files]
        default = st.session_state.get("gc_file")
        idx = next((i for i, f in enumerate(grad_files) if f["path"] == default), 0)
        picked = st.selectbox("Выгрузка", labels, index=idx, key="gc_pick")
        path = grad_files[labels.index(picked)]["path"]

        b1, b2 = st.columns([1, 1])
        if b1.button("Пересчитать сводку", key="gc_agg"):
            with st.spinner("Считаю…"):
                st.session_state["gc_stats"] = api_post("/api/admin/scrape/aggregate", {"path": path})[0]
        if b2.button("Предложить пороги GPA", key="gc_propose"):
            resp, err = api_post("/api/admin/scrape/propose", {"path": path})
            if err:
                st.error(err)
            else:
                st.success(
                    f"Готово: изменено {resp['changed']} из {resp['total']} программ. "
                    f"Файл: {resp['path']}"
                )
                st.caption(resp["note"])
                if resp.get("changes"):
                    st.dataframe(resp["changes"], use_container_width=True, hide_index=True)

        stats = st.session_state.get("gc_stats")
        if stats:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Записей", stats.get("records"))
            k2.metric("С GPA", stats.get("with_gpa"))
            k3.metric("Направлений", len(stats.get("programs", [])))
            cov = (stats.get("comparison") or {}).get("coverage")
            k4.metric("Стыковка с нашими", f"{cov:.0%}" if isinstance(cov, float) else "—")

            rows = [
                {
                    "Направление": p["program"],
                    "Записей": p["records"],
                    "С GPA": p["with_gpa"],
                    "Медиана GPA": p["gpa_median"],
                    "Медиана поступивших": p["accepted_median"],
                    "Медиана отказов": p["rejected_median"],
                    "Доля поступивших": p["accept_rate"],
                }
                for p in stats.get("programs", [])[:30]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

            comp = stats.get("comparison") or {}
            if comp.get("rows"):
                st.markdown("**Сверка с `programs.csv`**")
                st.caption(comp.get("note", ""))
                st.dataframe(
                    [
                        {
                            "Направление GradCafe": r["gradcafe_program"],
                            "Наши теги": ", ".join(r["our_tags"]),
                            "Поступивших, медиана": r["accepted_median"],
                            "Наш порог": r["our_min_gpa_median"],
                            "Разница": r["delta"],
                            "Предложение": r["suggested_min_gpa"],
                            "Оценка": r["flag"],
                        }
                        for r in comp["rows"][:25]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                if comp.get("unmatched"):
                    st.caption(
                        "Не сопоставились (нет близкого тега): "
                        + ", ".join(comp["unmatched"][:12])
                    )

        # Файл тянется один раз на путь, а не на каждую перерисовку: страница
        # перезапускается после любого клика, и без кэша каждый клик означал бы
        # лишний запрос за теми же байтами.
        cache_key = f"gc_bytes::{path}"
        if cache_key not in st.session_state:
            try:
                resp = requests.get(
                    f"{API_BASE}/api/admin/datasets/download", params={"path": path}, timeout=30
                )
                st.session_state[cache_key] = resp.content if resp.status_code == 200 else b""
            except requests.RequestException:
                st.session_state[cache_key] = b""
        st.download_button(
            "Скачать CSV",
            data=st.session_state[cache_key],
            file_name=path.split("/")[-1],
            mime="text/csv",
            key="gc_download",
        )
