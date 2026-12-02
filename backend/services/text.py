"""Шаг 4: предобработка русского текста — токенизация, лемматизация, стоп-слова, n-граммы.

Лемматизация через pymorphy3 (быстрый чистый Python, ставится без системных зависимостей).
Если библиотека недоступна — мягкая деградация до нормализации без словаря,
чтобы прототип не падал из-за окружения.
"""

import re
from functools import lru_cache

try:
    import pymorphy3

    _MORPH = pymorphy3.MorphAnalyzer()
    _LEMMA_ENABLED = True
except Exception:  # pragma: no cover
    _MORPH = None
    _LEMMA_ENABLED = False

# Русские и английские стоп-слова (набор под задачу, не весь nltk).
_STOPWORDS = frozenset(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
    только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если
    уже или ни быть был него до вас нибудь опять уж вам сказал ведь там потом себя
    ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
    будто человек чего раз тоже себе под жизнь будет ж скажет этот этого совсем
    числа проект работа исследование исследования научный научные
    the a an of and or in on for to with by is are be this that it as at from
    """.split()
)

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")

_WORD_RE = re.compile(r"[а-яёa-z0-9\-]+")


@lru_cache(maxsize=100_000)
def _parse(token: str) -> str:
    """Лемма одного слова (кэшируется, pymorphy потокобезопасен на чтение)."""
    if _MORPH is None:
        return token
    return _MORPH.parse(token)[0].normal_form


def tokenize(text: str) -> list[str]:
    """Токенизация + нижний регистр, без стоп-слов и однобуквенных токенов."""
    return [
        t
        for t in _TOKEN_RE.findall(text.lower())
        if t not in _STOPWORDS and len(t) > 1
    ]


def lemmatize(text: str) -> str:
    """Токены текста -> строка лемм (вход для TF-IDF)."""
    return " ".join(_parse(t) for t in tokenize(text))


def bigrams(tokens: list[str]) -> list[str]:
    """Биграммы соседних лемм: 'машинный обучение' -> 'машинный_обучение'."""
    return [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def normalize_query(text: str, keywords: list[str]) -> str:
    """Лемматизированный текст запроса + теги ключевых слов (Шаги 4–5)."""
    parts: list[str] = [lemmatize(text)]
    for kw in keywords:
        kw = kw.strip().lower()
        if kw:
            parts.append(lemmatize(kw))
    return " ".join(p for p in parts if p)


def words(text: str) -> list[str]:
    """Слова как есть (нижний регистр) — для пересечения по множествам."""
    return _WORD_RE.findall(text.lower())
