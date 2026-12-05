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

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import api_delete, api_get_now, api_post, api_upload  # noqa: E402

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

tab_data, tab_train, tab_models = st.tabs(["Данные", "Обучение", "Модели"])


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
