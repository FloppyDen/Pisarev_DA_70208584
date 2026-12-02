"""Шаги 11–12: пост-фильтры, бизнес-правила и сборка итогового топ-N."""

from typing import List


def apply_business_rules(scored: List[dict]) -> tuple[List[dict], int]:
    """Шаг 11: убираем закрытые проекты; считаем, сколько сняли."""
    kept = [s for s in scored if s["project"].get("is_open", True)]
    dropped = len(scored) - len(kept)
    return kept, dropped


def build_top_n(scored: List[dict], top_n: int) -> List[dict]:
    """Шаг 12: сортировка по score (score -> similarity) и срез топ-N."""
    ordered = sorted(
        scored,
        key=lambda s: (s["score"], s.get("sim", 0.0)),
        reverse=True,
    )
    return ordered[:top_n]
