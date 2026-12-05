"""Общие помощники интерфейса: HTTP-клиент к API и кэш.

Раньше `api_get` и `api_post` жили внутри `frontend/app.py`. С появлением второй
страницы их пришлось вынести: две копии HTTP-обёрток — это две разные обработки
ошибок через месяц, и потом непонятно, почему на одной странице таймаут 10 секунд,
а на другой 30.

Кэш оставлен только у `api_get`: справочники (программы, теги) меняются раз в
никогда, а админские списки — после каждого действия, поэтому для них есть
`api_get_now` без кэша.
"""

import os

import requests
import streamlit as st

API_BASE = os.getenv("NIR_API_BASE", "http://localhost:8000")


def _error_text(exc: Exception) -> str:
    return (
        "Сервис подбора недоступен. Запустите backend: `python app.py api`.\n\n"
        f"Техническая информация: {exc}"
    )


@st.cache_data(ttl=300)
def api_get(path: str, timeout: int = 10):
    """GET с кэшем на 5 минут — для справочников."""
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(_error_text(exc))
        return None


def api_get_now(path: str, timeout: int = 30):
    """GET без кэша — для админских списков, которые меняются после каждого клика."""
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=timeout)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"Ошибка {resp.status_code}: {detail}")
            return None
        return resp.json()
    except requests.RequestException as exc:
        st.error(_error_text(exc))
        return None


def api_post(path: str, payload: dict, timeout: int = 60):
    """POST с JSON. Возвращает (data, error) — как в app.py."""
    try:
        resp = requests.post(f"{API_BASE}{path}", json=payload, timeout=timeout)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return None, f"Ошибка {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, f"Сервис недоступен: {exc}"


def api_upload(path: str, filename: str, data: bytes, params: dict | None = None):
    """Загрузка файла через multipart."""
    try:
        resp = requests.post(
            f"{API_BASE}{path}",
            files={"file": (filename, data)},
            params=params or {},
            timeout=300,
        )
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return None, f"Ошибка {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, f"Сервис недоступен: {exc}"


def api_delete(path: str):
    try:
        resp = requests.delete(f"{API_BASE}{path}", timeout=30)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return None, f"Ошибка {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, f"Сервис недоступен: {exc}"
