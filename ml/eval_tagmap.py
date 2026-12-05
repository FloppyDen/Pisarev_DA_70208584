"""Оценка семантического маппинга тегов: что он реально даёт.

Три вопроса, на которые отвечает скрипт:

  1. Влияет ли карта на качество? Сравниваются два варианта покрытия на одном
     и том же корпусе анкет (ранжирование по ОДНОМУ признаку, без обучения,
     чтобы измерялся эффект карты, а не модели):
       exact -> req_coverage   (пересечение множеств тегов)
       soft  -> soft_coverage  (tagmap.coverage через карту синонимов)
     Плюс baseline «случайное ранжирование» — средний ранг (N+1)/2 = 5.5.
     Без него цифры R@1 не с чем сравнить: на 10 программах R@1 у монетки = 0.10.

  2. Есть ли у доменных тегов связь с программой? Для каждого тега, которого нет
     в требованиях, считается chi-square по таблице «тег есть/нет» x «программа».
     Если связи нет, любой маппинг такого тега — это добавление шума, а не сигнала.

  3. Не сломали ли полные профили? Контрольный прогон на анкетах как есть.

Два сценария корпуса:
  full — профиль как есть. Задача уже решена точными тегами (R@1 ~ 0.97).
  cold — из профиля удалены все канонические теги; остаются только доменные
         (hardware, gaming, leadership, ...). Это профиль нового студента, который
         описал интересы бытовыми словами, не зная словаря программ.

Внимание: soft_coverage НЕ входит в признаки модели. В backend/services/features.py
карта работает только как fallback (semantic_fallback при нулевом точном покрытии) —
обоснование в ml/ablation.py. Здесь покрытие считается напрямую через tagmap,
чтобы измерить величину эффекта карты в отрыве от ранжировщика.

Запуск: python -m ml.eval_tagmap
"""

import json
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency

from backend.services import tagmap
from backend.services.features import pair_features
from ml.dataset import load_programs, load_students

MODEL_DIR = Path(__file__).resolve().parent / "model"
ALPHA = 0.05
MIN_TAG_SUPPORT = 15   # теги реже — на 10 программах chi-square неинформативен
MIN_MISMATCH = 0.03    # расхождение распределения с базовым, чтобы считать тег «осмысленным»


def _rank(rows: list, key: str) -> tuple:
    """Место родной программы по убыванию признака key; ничьи -> порядок программ."""
    ranked = sorted(rows, key=lambda r: (-r[key], r["program_id"]))
    for pos, r in enumerate(ranked, start=1):
        if r["label"]:
            return pos, r[key]
    return 99, 0.0


def _rows(tags, s, programs) -> list:
    """Пары (анкета, все программы) с двумя вариантами покрытия тегов."""
    rows = []
    for p in programs.itertuples():
        f = pair_features(
            tags, s.education_tier, int(s.education_year), float(s.gpa),
            p.requirements, float(p.minimum_admission_gpa),
        )
        rows.append({
            "program_id": p.program_id,
            "label": p.program_id == s.program_id,
            "soft_coverage": tagmap.coverage(tags, p.requirements),
            **f,
        })
    return rows


def _tag_signal(students: pd.DataFrame, active: set, canonical: set) -> dict:
    """Проверка, различают ли доменные теги программы (chi-square + расхождение долей).

    Тег без связи с программой не может «указать» на программу ни при каком маппинге:
    его вес одинаково ложится на все программы. Такие теги попадают в
    uninformative — это обоснование, почему их не надо тащить в признаки.
    """
    base = students.program_id.value_counts(normalize=True)
    rows, uninformative, informative = [], [], []
    for tag in sorted(active - canonical):
        has = students.tags.apply(lambda xs: tag in [x.strip().lower() for x in xs])
        support = int(has.sum())
        if support < MIN_TAG_SUPPORT or has.all():
            continue
        p_value = float(chi2_contingency(pd.crosstab(has, students.program_id))[1])
        if support:
            dist = students[has].program_id.value_counts(normalize=True)
            mismatch = float((dist.reindex(base.index, fill_value=0.0) - base).abs().max())
        else:
            mismatch = 0.0
        entry = {
            "tag": tag,
            "support": support,
            "chi2_p": round(p_value, 3),
            "max_share_shift": round(mismatch, 3),
            "concepts": tagmap.aliases().get(tag, {}),
        }
        rows.append(entry)
        significant = p_value < ALPHA and mismatch >= MIN_MISMATCH
        (informative if significant else uninformative).append(tag)
    return {
        "test": f"chi-square по таблице тег x программа, alpha={ALPHA}, "
                f"min_support={MIN_TAG_SUPPORT}, min_share_shift={MIN_MISMATCH}",
        "tags": rows,
        "informative": informative,
        "uninformative": uninformative,
    }


def main() -> None:
    students = load_students()
    programs = load_programs()
    canonical = {t for p in programs.requirements for t in p}
    active = set(tagmap.aliases())
    n_programs = len(programs)

    full_cold = {"exact": [], "soft": []}
    full_all = {"exact": [], "soft": []}
    tied_exact = 0
    profiles = 0

    for _, s in students.iterrows():
        tags = [t.strip().lower() for t in s.tags]
        rows = _rows(tags, s, programs)

        for variant, key in (("exact", "req_coverage"), ("soft", "soft_coverage")):
            full_all[variant].append(_rank(rows, key)[0])

        cold_tags = [t for t in tags if t in active and t not in canonical]
        if not cold_tags:
            continue
        profiles += 1
        cold_rows = _rows(cold_tags, s, programs)
        pe, ce = _rank(cold_rows, "req_coverage")
        ps, _ = _rank(cold_rows, "soft_coverage")
        full_cold["exact"].append(pe)
        full_cold["soft"].append(ps)
        if ce == 0.0:
            tied_exact += 1

    def summarize(ranks: list) -> dict:
        n = len(ranks) or 1
        return {
            "profiles": len(ranks),
            "recall_at_1": round(sum(r == 1 for r in ranks) / n, 4),
            "recall_at_3": round(sum(r <= 3 for r in ranks) / n, 4),
            "mrr": round(sum(1.0 / r for r in ranks) / n, 4),
            "mean_rank": round(sum(ranks) / n, 3),
        }

    random_baseline = {
        "expected_mean_rank": round((n_programs + 1) / 2, 3),
        "expected_recall_at_1": round(1 / n_programs, 4),
    }
    signal = _tag_signal(students, active, canonical)

    cold_exact = summarize(full_cold["exact"])
    cold_soft = summarize(full_cold["soft"])
    report = {
        "tag_map": {"active_tags": len(active), "excluded_tags": len(tagmap.excluded())},
        "random_baseline": random_baseline,
        "tag_signal": signal,
        "cold_start": {
            "profiles_with_domain_tags": profiles,
            "exact_all_programs_zero_coverage": tied_exact,
            "exact": cold_exact,
            "soft": cold_soft,
            "delta_soft_minus_exact": {
                k: round(cold_soft[k] - cold_exact[k], 4)
                for k in ("recall_at_1", "recall_at_3", "mrr", "mean_rank")
            },
        },
        "full_profiles": {
            "exact": summarize(full_all["exact"]),
            "soft": summarize(full_all["soft"]),
        },
        "verdict": _verdict(cold_exact, cold_soft, signal, random_baseline),
    }

    _print(report, programs)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / "tagmap_eval.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nсохранено: {out}")


def _verdict(cold_exact: dict, cold_soft: dict, signal: dict, baseline: dict) -> str:
    """Однозначный вывод: нужна ли карта в ранжировании на этих данных."""
    if not signal["informative"]:
        return (
            "Маппинг не переносит сигнал: ни один доменный тег не различает программы "
            f"(p >= {ALPHA} по всем {len(signal['tags'])} тегам). Карта остаётся как "
            "справочник для объяснений, но в признаки ранжировщика её вес не идёт."
        )
    if cold_soft["mean_rank"] >= cold_exact["mean_rank"]:
        return (
            "Маппинг включён, но по среднему рангу не выигрывает у точного покрытия: "
            "смысл есть только как объяснение в карточке, не как фактор ранжирования."
        )
    return (
        "Маппинг переносит сигнал: средний ранг ниже точного покрытия на "
        f"{round(cold_exact['mean_rank'] - cold_soft['mean_rank'], 3)} — "
        "его можно включать в признаки."
    )


def _print(report: dict, programs: pd.DataFrame) -> None:
    base = report["random_baseline"]
    print(f"активных тегов в карте: {report['tag_map']['active_tags']} | "
          f"исключённых: {report['tag_map']['excluded_tags']}\n")

    print("СИГНАЛ ДОМЕННЫХ ТЕГОВ (различают ли они программу):")
    print(f"  {report['tag_signal']['test']}")
    for row in sorted(report["tag_signal"]["tags"], key=lambda r: r["chi2_p"]):
        mark = "+" if row["tag"] in report["tag_signal"]["informative"] else "-"
        print(f"  {mark} {row['tag']:18s} n={row['support']:3d} p={row['chi2_p']:.3f} "
              f"сдвиг={row['max_share_shift']:.2f}")
    inf = report["tag_signal"]["informative"]
    print(f"  => информативных: {len(inf)} из {len(report['tag_signal']['tags'])}\n")

    cold = report["cold_start"]
    print(f"ХОЛОДНЫЙ СТАРТ — анкет с доменными тегами: {cold['profiles_with_domain_tags']}")
    print(f"  из них с нулевым точным покрытием по всем программам: "
          f"{cold['exact_all_programs_zero_coverage']} "
          f"({cold['exact_all_programs_zero_coverage'] / max(cold['profiles_with_domain_tags'], 1):.0%})")
    print(f"  случайное ранжирование: средний ранг={base['expected_mean_rank']} "
          f"R@1={base['expected_recall_at_1']}")
    for k in ("exact", "soft"):
        m = cold[k]
        print(f"  {k:5s}: R@1={m['recall_at_1']:.4f} R@3={m['recall_at_3']:.4f} "
              f"MRR={m['mrr']:.4f} средний ранг={m['mean_rank']}")
    d = cold["delta_soft_minus_exact"]
    print(f"  эффект карты: R@1 {d['recall_at_1']:+.4f}  MRR {d['mrr']:+.4f}  "
          f"средний ранг {d['mean_rank']:+.3f}")

    print("\nПОЛНЫЕ ПРОФИЛИ (контроль, что не сломали):")
    for k in ("exact", "soft"):
        m = report["full_profiles"][k]
        print(f"  {k:5s}: R@1={m['recall_at_1']:.4f} MRR={m['mrr']:.4f} "
              f"средний ранг={m['mean_rank']}")

    print(f"\nВЫВОД: {report['verdict']}")


if __name__ == "__main__":
    main()
