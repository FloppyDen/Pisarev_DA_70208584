"""Сбор данных из витрины результатов The GradCafe (survey).

Зачем. В проекте метки пар синтетические: положительная пара — совпадение
`program_id` ученика с программой. Внешние данные нужны не чтобы добавить
признаки, а чтобы получить второй, независимый взгляд на распределение GPA
поступивших по направлениям.

Что реально можно взять. На странице `/survey` каждая запись — это школьный
(graduate school) результат: `school`, `program` (направление), `level` (PhD /
Masters / MFA), `decision` (Accepted / Rejected / Wait listed / Interview),
`season`, `ugpa`. Ни тегов, ни наших `program_id`, ни учебного плана там нет.
Отсюда и граница: собранное годится как ориентир по GPA, но не превращается в
обучающие пары. Дописать теги "по смыслу" означало бы повторить ту самую утечку
метки, из-за которой `tags_precision` весит 0.987, — модель выучила бы словарь
вместо задачи.

Как устроен сайт. Laravel + Inertia: данные приходят не отдельным JSON-API, а
внутри HTML в атрибуте `data-page`, а пагинация курсорная (`meta.next_cursor`).
Запрос с `Accept: application/json` уходит в Cloudflare-challenge, поэтому
запрашивается обычный HTML, и разбирается тот же `data-page`, который видит
браузер. Ничего не обходится: это документ, отданный по GET.

Правила, которые модуль соблюдает сам, а не по просьбе:
- `robots.txt` разрешает `/survey` (закрыты только вход, регистрация, профиль) —
  ходим исключительно по `/survey`;
- пауза между запросами (`DELAY`), потолок записей (`MAX_TARGET`) и потолок
  страниц (`MAX_PAGES`);
- честный `User-Agent` с названием проекта, а не подделка под браузер.

946 тысяч записей целиком не собираются. Берётся срез «последние N», и это
источник смещения: сортировка по свежести, а не случайная выборка. В отчёте
поэтому показывается и сезон, и доля записей с GPA, чтобы было видно, что за
чем стоит.
"""

from __future__ import annotations

import html as html_lib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT, PROGRAMS_CSV
from . import jobs

BASE_URL = "https://www.thegradcafe.com/survey"
# Только ASCII: HTTP-заголовки кодируются в latin-1, и кириллица в строке
# агента роняет запрос ещё до отправки.
USER_AGENT = (
    "NIR-Matcher/1.0 (student research project; matching applicants to research "
    "programs; +https://github.com/FloppyDen/Pisarev_DA_70208584)"
)

OUTPUT_DIR = PROJECT_ROOT / "ml" / "incoming" / "uploads"

PER_PAGE = 20
DELAY = 1.5                  # секунды между запросами
TIMEOUT = 30
RETRIES = 3
MAX_PAGES = 100              # потолок: 2000 записей
MIN_TARGET = 20
MAX_TARGET = 2000

STORE = jobs.JobStore()


class ScrapeError(RuntimeError):
    """Сайт ответил не тем, чем ожидалось: challenge, смена разметки, обрыв."""


# ------------------------------------------------------------------ загрузка


def fetch_page(url: str) -> str:
    """GET страницы survey. Ретраи только на сетевые сбои, не на 404."""
    last: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                raise ScrapeError(f"Страница не найдена: {url}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        if attempt < RETRIES:
            time.sleep(2 ** attempt)            # 2, 4 секунды
    raise ScrapeError(f"Не удалось получить {url}: {last}")


def parse_page(html: str) -> dict:
    """Достать `props.results` из Inertia-payload внутри HTML."""
    m = re.search(r'data-page="(.*?)"\s*>', html, re.S)
    if not m:
        if "Just a moment" in html or "cf-challenge" in html:
            raise ScrapeError(
                "Cloudflare показал проверку браузера вместо страницы. "
                "Подождите пару минут и уменьшите частоту запросов."
            )
        raise ScrapeError("В ответе нет data-page — у сайта изменилась разметка")
    try:
        payload = json.loads(html_lib.unescape(m.group(1)))
    except json.JSONDecodeError as exc:
        raise ScrapeError(f"data-page не разбирается как JSON: {exc}") from exc

    if payload.get("component") != "Survey":
        raise ScrapeError(f"Открылся другой компонент: {payload.get('component')}")
    results = payload.get("props", {}).get("results")
    if not isinstance(results, dict):
        raise ScrapeError("В payload нет блока results")
    return results


def build_url(season: str | None, degree: str | None, decision: str | None) -> str:
    params = {}
    if season:
        params["season"] = season
    if degree:
        params["degree"] = degree
    if decision:
        params["decision"] = decision
    return BASE_URL + ("?" + urllib.parse.urlencode(params) if params else "")


# ------------------------------------------------------------------ разбор строк


def _gpa(value) -> float | None:
    """GPA из записи. Пусто и мусор — None, а не ноль: ноль исказил бы медиану."""
    if value in (None, ""):
        return None
    try:
        v = float(str(value).replace(",", ".").strip())
    except ValueError:
        return None
    return v if 0.0 <= v <= 5.0 else None


def _text(value) -> str | None:
    if value in (None, ""):
        return None
    return re.sub(r"\s+", " ", str(value)).strip() or None


def clean_record(raw: dict) -> dict:
    """Оставить только то, что нужно, и привести типы.

    Исходная запись содержит notes, gre-баллы, служебные id и флаги — 26 полей,
    из которых для задачи полезны семь. Хранить всё «на всякий случай» значит
    тащить в CSV чужие заметки и полторы сотни неиспользуемых колонок.
    """
    return {
        "id": raw.get("id"),
        "school": _text(raw.get("school")),
        "program": _text(raw.get("program")),
        "level": _text(raw.get("level")),
        "decision": _text(raw.get("decision")),
        "season": _text(raw.get("season")),
        "ugpa": _gpa(raw.get("ugpa")),
        "status": _text(raw.get("status")),
        "created_at": (raw.get("created_at") or "")[:10] or None,
    }


# ------------------------------------------------------------------ сбор


def _run_scrape(job_id: str, target: int, season: str | None, degree: str | None,
                decision: str | None, delay: float) -> None:
    """Тело фоновой задачи. Все ошибки уходят в журнал, а не в никуда."""
    STORE.append(job_id, f"старт: цель {target} записей, пауза {delay} c")
    STORE.append(job_id, f"фильтры: сезон={season or 'любой'} уровень={degree or 'любой'} "
                         f"решение={decision or 'любое'}")

    url = build_url(season, degree, decision)
    seen: set = set()
    rows: list[dict] = []
    total = None
    pages = 0

    try:
        while len(rows) < target and pages < MAX_PAGES:
            results = parse_page(fetch_page(url))
            pages += 1

            if total is None:
                total = int(results.get("meta", {}).get("total") or 0)
                STORE.append(job_id, f"записей на сайте по этому срезу: {total}")
                if total == 0:
                    STORE.append(job_id, "по таким фильтрам ничего нет — меняю условия")
                    break

            added = 0
            for raw in results.get("data", []):
                rec = clean_record(raw)
                if rec["id"] in seen:
                    continue
                seen.add(rec["id"])
                rows.append(rec)
                added += 1

            with_gpa = sum(1 for r in rows if r["ugpa"] is not None)
            STORE.append(
                job_id,
                f"стр {pages}: +{added} записей, всего {len(rows)} "
                f"(с GPA {with_gpa}, {with_gpa / len(rows):.0%})",
            )
            STORE.set_meta(job_id, collected=len(rows), page=pages, total=total)

            next_url = (results.get("links") or {}).get("next")
            if not next_url:
                STORE.append(job_id, "сайт отдал последнюю страницу — останавливаюсь")
                break
            url = next_url
            if len(rows) < target:
                time.sleep(delay)

    except ScrapeError as exc:
        STORE.append(job_id, f"ОШИБКА: {exc}")
        if not rows:
            STORE.finish(job_id, "failed", returncode=1)
            return
        STORE.append(job_id, f"продолжаю с тем, что успел собрать: {len(rows)} записей")
    except Exception as exc:                      # непредвиденное — тоже в журнал
        STORE.append(job_id, f"НЕОЖИДАННАЯ ОШИБКА: {type(exc).__name__}: {exc}")
        STORE.finish(job_id, "failed", returncode=1)
        return

    if not rows:
        STORE.append(job_id, "ничего не собрано")
        STORE.finish(job_id, "failed", returncode=1)
        return

    saved = save_rows(rows, season)
    STORE.append(job_id, f"файл: {saved['path']} ({saved['size_kb']} КБ, {len(rows)} строк)")

    stats = aggregate(rows)
    saved_stats = save_stats(stats, saved["path"])
    STORE.append(job_id, f"сводка: {saved_stats['path']} — направлений {len(stats['programs'])}")

    STORE.set_result(
        job_id,
        records=len(rows),
        path=saved["path"],
        stats_path=saved_stats["path"],
        total=total,
    )
    STORE.finish(job_id, "done", returncode=0)


def start(target: int = 400, season: str | None = None, degree: str | None = None,
          decision: str | None = None, delay: float = DELAY) -> dict:
    """Поставить сбор в фон и вернуть задачу."""
    import threading

    target = int(target)
    if not MIN_TARGET <= target <= MAX_TARGET:
        raise ValueError(f"Записей должно быть от {MIN_TARGET} до {MAX_TARGET}")
    if delay < 1.0:
        raise ValueError("Пауза меньше секунды: так сайт начнёт отдавать challenge")

    job = STORE.create(
        "scrape",
        {
            "target": target,
            "season": season,
            "degree": degree,
            "decision": decision,
            "delay": delay,
            "collected": 0,
            "page": 0,
            "total": None,
        },
    )
    threading.Thread(
        target=_run_scrape,
        args=(job["id"], target, season, degree, decision, float(delay)),
        daemon=True,
    ).start()
    return job


def status(job_id: str) -> dict:
    return STORE.get(job_id)


def history(limit: int = 10) -> list[dict]:
    return STORE.history(limit)


def running() -> bool:
    return STORE.running("scrape")


# ------------------------------------------------------------------ сохранение

COLUMNS = ["id", "school", "program", "level", "decision", "season", "ugpa", "status", "created_at"]


def save_rows(rows: list[dict], season: str | None = None) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w]+", "_", season) if season else "all"
    name = f"gradcafe_{slug}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path = OUTPUT_DIR / name
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False, encoding="utf-8")
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "name": name,
        "size_kb": round(path.stat().st_size / 1024, 1),
    }


def _clean(value):
    """Привести значение из CSV к обычному Python: пустое и NaN — это None.

    `pd.isna` здесь не подходит для списков и строк без риска, а `float("nan")`
    коварен тем, что `nan is not None` — истина. Именно на этом счётчик «с GPA»
    показывал все строки вместо строк с баллом.
    """
    if value is None:
        return None
    if isinstance(value, float) and value != value:          # NaN
        return None
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def load_rows(path: str) -> list[dict]:
    """Прочитать ранее собранный CSV — чтобы пересобрать сводку без повторного сбора."""
    from .datasets import resolve_path

    p = resolve_path(path)
    df = pd.read_csv(p)
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


# ------------------------------------------------------------------ сводка


def aggregate(rows: list[dict]) -> dict:
    """Сводка по направлениям: сколько записей, медиана GPA поступивших и отказников.

    Медиана, а не среднее: GPA упирается в 4.0 сверху, и несколько значений
    2.2 тянут среднее вниз сильнее, чем реально бывает.
    """
    by_program: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        program = _clean(r.get("program"))
        if isinstance(program, str):
            by_program[program].append(r)

    out = []
    for program, recs in by_program.items():
        gpas = [v for v in (_clean(r.get("ugpa")) for r in recs) if v is not None]
        acc = [
            v for v in (_clean(r.get("ugpa")) for r in recs if r.get("decision") == "Accepted")
            if v is not None
        ]
        rej = [
            v for v in (_clean(r.get("ugpa")) for r in recs if r.get("decision") == "Rejected")
            if v is not None
        ]
        accepted_n = sum(1 for r in recs if r.get("decision") == "Accepted")
        out.append(
            {
                "program": program,
                "records": len(recs),
                "with_gpa": len(gpas),
                "gpa_median": round(float(pd.Series(gpas).median()), 3) if gpas else None,
                "accepted_n": accepted_n,
                "accepted_median": round(float(pd.Series(acc).median()), 3) if acc else None,
                "rejected_n": sum(1 for r in recs if r.get("decision") == "Rejected"),
                "rejected_median": round(float(pd.Series(rej).median()), 3) if rej else None,
                "accept_rate": round(accepted_n / len(recs), 3) if recs else None,
                "levels": dict(Counter(r.get("level") for r in recs if r.get("level"))),
            }
        )

    # В топе — направления, где есть по чему считать: иначе одинокая запись
    # с GPA 4.0 окажется «самым строгим направлением».
    out.sort(key=lambda r: (r["with_gpa"] < 3, -r["records"]))

    all_gpa = [v for v in (_clean(r.get("ugpa")) for r in rows) if v is not None]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": len(rows),
        "with_gpa": len(all_gpa),
        "gpa_median": round(float(pd.Series(all_gpa).median()), 3) if all_gpa else None,
        "seasons": dict(Counter(r.get("season") for r in rows if r.get("season"))),
        "degrees": dict(Counter(r.get("level") for r in rows if r.get("level"))),
        "decisions": dict(Counter(r.get("decision") for r in rows if r.get("decision"))),
        "programs": out,
        "comparison": compare_with_programs(out),
    }


def save_stats(stats: dict, source_path: str) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(source_path).stem
    path = OUTPUT_DIR / f"{stem}_stats.json"
    path.write_text(
        json.dumps({**stats, "source": source_path}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"path": str(path.relative_to(PROJECT_ROOT)), "name": path.name}


# ------------------------------------------------------------------ стыковка с нашими программами

# GradCafe пишет направления по-американски: «Computer Science», «Creative
# Writing Fiction». Наши теги — канонические ключи из programs.csv. Точного
# совпадения мало: «Civil Engineering» и «civil_engineering» — одно и то же, но
# строки разные. Поэтому словарь написан руками.
#
# Автоматическое совпадение по подстроке здесь не годится: тег `art` совпал бы с
# «Earth Science», `research` — с «Biomedical Research». Таблица из тридцати
# строк надёжнее эвристики, которая ошибается молча.
ALIASES: dict[str, list[str]] = {
    "computer_science": ["computer_science", "software"],
    "data_science": ["data_science", "data", "analytics"],
    "statistics": ["statistics"],
    "applied_mathematics": ["mathematics"],
    "mathematics": ["mathematics"],
    "physics": ["physics"],
    "chemistry": ["chemistry"],
    "organic_chemistry": ["organic_chemistry"],
    "chemical_engineering": ["chemical_engineering", "process_design"],
    "mechanical_engineering": ["mechanical_engineering", "mechanics"],
    "civil_engineering": ["civil_engineering", "structures"],
    "electrical_and_computer_engineering": ["electrical_engineering", "embedded"],
    "electrical_engineering": ["electrical_engineering"],
    "aerospace_engineering": ["aerospace"],
    "aeronautics_and_astronautics": ["aerospace", "aerodynamics"],
    "biomedical_engineering": ["biomedical"],
    "materials_science": ["materials_science"],
    "industrial_engineering": ["industrial_engineering", "operations_research"],
    "economics": ["economics"],
    "business": ["business", "management"],
    "finance": ["finance"],
    "accounting": ["accounting", "audit"],
    "marketing": ["marketing", "digital_marketing"],
    "psychology": ["psychology"],
    "school_psychology": ["psychology", "counseling"],
    "clinical_psychology": ["psychology", "clinical_practice"],
    "counseling": ["counseling", "coaching"],
    "social_work": ["social_work", "community"],
    "sociology": ["sociology", "social_research"],
    "political_science": ["policy", "policy_analysis"],
    "public_policy": ["policy", "public_administration"],
    "public_administration": ["public_administration", "governance"],
    "international_relations": ["international_relations", "diplomacy"],
    "history": ["history", "archival_research"],
    "english": ["writing", "languages"],
    "english_literature": ["writing", "languages"],
    "creative_writing": ["writing", "storytelling", "composition"],
    "comparative_literature": ["languages", "linguistics"],
    "linguistics": ["linguistics", "languages"],
    "journalism": ["journalism", "reporting"],
    "communication": ["media", "journalism"],
    "communications": ["media"],
    "nursing": ["nursing", "patient_care"],
    "public_health": ["health"],
    "medicine": ["medicine", "clinical_practice"],
    "pharmacy": ["pharmacy", "pharmacology"],
    "biology": ["biology"],
    "ecology": ["ecology", "environmental_science"],
    "environmental_science": ["environmental_science", "sustainability"],
    "geology": ["geology"],
    "geography": ["gis", "geoinformatics", "mapping"],
    "architecture": ["architecture", "design"],
    "urban_planning": ["urban_planning", "architecture"],
    "design": ["design", "ux"],
    "music": ["music", "performance"],
    "theatre": ["theatre", "stagecraft"],
    "film": ["film", "video_editing"],
    "education": ["education", "pedagogy", "didactics"],
    "agriculture": ["agriculture"],
    "food_science": ["food_science"],
    "veterinary_medicine": ["veterinary"],
    "kinesiology": ["sports_science"],
    "public_relations": ["branding", "media"],
    "human_resources": ["hr", "recruiting"],
    "supply_chain_management": ["supply_chain", "logistics"],
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def match_tags(program: str) -> list[str]:
    """Название направления GradCafe → наши теги. Пустой список, если не знаем."""
    key = _norm(program)
    if key in ALIASES:
        return ALIASES[key]
    # Мягкий вариант: «Civil Engineering» с лишним словом вроде «and Environmental»
    # всё ещё должно находиться — проверяем, входит ли известный ключ в название.
    for alias_key, tags in ALIASES.items():
        if alias_key in key.split("_") or key.startswith(alias_key + "_"):
            return tags
    return []


def compare_with_programs(program_stats: list[dict]) -> dict:
    """Свести собранные GPA с порогами из programs.csv.

    Сравниваются разные величины, и это надо произносить вслух:
    `minimum_admission_gpa` — порог, ниже которого не берут, а `accepted_median` —
    медиана уже поступивших. Нормальная картина: медиана выше порога. Если она
    ниже, наш порог строже, чем реальность вокруг этого направления, и его стоит
    пересмотреть.

    Совпадение по тегам не доказывает, что речь об одном и том же: у нас
    программы российского вуза, там — американская аспирантура. Это ориентир для
    проверки порядка величин, а не источник истины.
    """
    if not PROGRAMS_CSV.exists():
        return {"rows": [], "warning": "programs.csv не найден"}

    programs = pd.read_csv(PROGRAMS_CSV)
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for row in programs.itertuples():
        tags = [t.strip() for t in str(getattr(row, "skill_requirements", "") or "").split("|") if t.strip()]
        info = {
            "program_id": row.program_id,
            "program_name": row.program_name,
            "min_gpa": float(row.minimum_admission_gpa)
            if pd.notna(getattr(row, "minimum_admission_gpa", None))
            else None,
        }
        for tag in tags:
            by_tag[tag].append(info)

    rows = []
    matched_records = 0
    for stat in program_stats:
        tags = match_tags(stat["program"])
        if not tags:
            continue
        mine: dict[str, dict] = {}
        for tag in tags:
            for p in by_tag.get(tag, []):
                mine[p["program_id"]] = p
        if not mine:
            continue
        matched_records += stat["records"]
        thresholds = [p["min_gpa"] for p in mine.values() if p["min_gpa"] is not None]
        rows.append(
            {
                "gradcafe_program": stat["program"],
                "our_tags": tags,
                "records": stat["records"],
                "with_gpa": stat["with_gpa"],
                "accepted_median": stat["accepted_median"],
                "rejected_median": stat["rejected_median"],
                "our_programs": [
                    {"id": p["program_id"], "name": p["program_name"], "min_gpa": p["min_gpa"]}
                    for p in sorted(mine.values(), key=lambda x: x["program_id"])
                ],
                "our_min_gpa_median": round(float(pd.Series(thresholds).median()), 2) if thresholds else None,
                "delta": round(stat["accepted_median"] - float(pd.Series(thresholds).median()), 2)
                if stat["accepted_median"] is not None and thresholds
                else None,
                # Заготовка, а не рекомендация: медиана поступивших минус 0.3 — это
                # «порог, при котором половина поступивших была бы ниже него».
                # Откуда именно 0.3 — ниоткуда, договорённость. Число нужно, чтобы
                # было что править руками, а не чтобы его принимали на веру.
                "suggested_min_gpa": round(stat["accepted_median"] - 0.3, 2)
                if stat["accepted_median"] is not None
                else None,
                "flag": "порог мягче внешней картины" if (stat["accepted_median"] is not None
                                                         and thresholds
                                                         and stat["accepted_median"] - float(pd.Series(thresholds).median()) > 0.5)
                else ("порог строже внешней картины" if (stat["accepted_median"] is not None
                                                         and thresholds
                                                         and stat["accepted_median"] < float(pd.Series(thresholds).median()))
                      else "в пределах разумного"),
            }
        )

    rows.sort(key=lambda r: -r["records"])
    total = sum(s["records"] for s in program_stats) or 1
    return {
        "rows": rows,
        "matched_records": matched_records,
        "coverage": round(matched_records / total, 3),
        "unmatched": sorted({s["program"] for s in program_stats if not match_tags(s["program"])})[:20],
        "note": (
            "Сравниваются порог приёма (наш) и медиана GPA поступивших (GradCafe). "
            "Медиана ниже порога означает, что наш порог строже внешней картины."
        ),
    }


def propose_thresholds(stats: dict) -> dict:
    """Собрать копию programs.csv с порогами, пересчитанными по собранным данным.

    Оригинал не трогается: файл-предложение кладётся рядом и правится руками.
    Автоматическая запись в `programs.csv` была бы худшим из возможных решений —
    она меняет то, на чём обучена модель, без следа в истории и без возможности
    сравнить «до» и «после».
    """
    comparison = stats.get("comparison") or {}
    rows = comparison.get("rows") or []
    if not rows:
        raise ValueError("Нечего предлагать: ни одно направление не сопоставилось с нашими программами")

    suggestions: dict[str, float] = {}
    for row in rows:
        if row.get("suggested_min_gpa") is None:
            continue
        for prog in row["our_programs"]:
            # Если программа задета несколькими направлениями, берём медиану
            # предложений, а не первое попавшееся.
            suggestions.setdefault(prog["id"], []).append(row["suggested_min_gpa"])

    programs = pd.read_csv(PROGRAMS_CSV)
    before = programs["minimum_admission_gpa"].copy()
    touched = 0
    for pid, values in suggestions.items():
        mask = programs["program_id"] == pid
        if mask.any():
            programs.loc[mask, "minimum_admission_gpa"] = round(float(pd.Series(values).median()), 2)
            touched += int(mask.sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"programs_suggested_{datetime.now():%Y%m%d_%H%M%S}.csv"
    programs.to_csv(path, index=False, encoding="utf-8")

    diff = [
        {
            "program_id": pid,
            "было": float(before[i]),
            "стало": float(programs.loc[i, "minimum_admission_gpa"]),
        }
        for i, pid in enumerate(programs["program_id"])
        if touched and abs(float(before[i]) - float(programs.loc[i, "minimum_admission_gpa"])) > 1e-9
    ]
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "changed": len(diff),
        "total": len(programs),
        "changes": diff[:40],
        "note": (
            "Оригинал programs.csv не изменён. Файл — предложение: посмотрите diff "
            "и перенесите вручную те строки, с которыми согласны."
        ),
    }
