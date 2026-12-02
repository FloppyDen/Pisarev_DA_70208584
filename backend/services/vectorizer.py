"""Шаги 5–6: TF-IDF-векторизация и «векторный индекс» по корпусу проектов.

Реализация индекса — честный перебор матрицы TF-IDF (numpy), интерфейс
идентичен FAISS/pgvector: build_index() / get_similarities().
Фаза 2: векторизация запроса заменяется эмбеддингами RuBERT, индекс — FAISS.
"""

import threading
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import text as text_service

_vectorizer: TfidfVectorizer | None = None
_matrix: np.ndarray | None = None          # нормированные строки корпуса
_ids: List[int] = []                        # project_id по строкам матрицы
_id2row: Dict[int, int] = {}
_lock = threading.Lock()


def _project_document(project: dict) -> str:
    """Профиль проекта -> один документ: название + описание + ключевые слова."""
    parts = [
        project.get("title", ""),
        project.get("description", ""),
        " ".join(project.get("keywords", [])),
    ]
    return text_service.lemmatize(" ".join(parts))


def build_index(projects: List[dict]) -> None:
    """Шаг 6: обучить TF-IDF на корпусе проектов и закэшировать матрицу."""
    global _vectorizer, _matrix, _ids, _id2row

    docs = [_project_document(p) for p in projects]
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),            # униграммы + биграммы
        max_features=50_000,
        sublinear_tf=True,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(docs).astype(np.float32).toarray()
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms             # косинус = скалярное произведение

    with _lock:
        _vectorizer = vectorizer
        _matrix = matrix
        _ids = [p["id"] for p in projects]
        _id2row = {pid: i for i, pid in enumerate(_ids)}


def query_text(query_topic: str, keywords: List[str]) -> str:
    """Шаги 4–5: текст запроса -> лемматизированная строка."""
    return text_service.normalize_query(query_topic, keywords)


def get_similarities(query_document: str) -> Dict[int, float]:
    """Косинусное сходство запроса со всеми проектами: {project_id: sim}."""
    if _vectorizer is None or _matrix is None:
        raise RuntimeError("Индекс не построен: сначала вызовите build_index()")
    vec = _vectorizer.transform([query_document]).astype(np.float32).toarray()[0]
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    sims = _matrix @ vec
    return {pid: float(sims[i]) for i, pid in enumerate(_ids)}


def index_size() -> int:
    """Размер индекса (для /api/health)."""
    return 0 if _matrix is None else _matrix.shape[0]
