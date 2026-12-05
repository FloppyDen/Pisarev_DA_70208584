"""Смоук-тест: данные берутся из CSV, сравнение идёт с реальными учениками.

Запуск (из корня проекта):
    python -m tests.smoke_test
"""

import csv
import sys
import threading
import time
from pathlib import Path

import requests
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import STUDENTS_CSV  # noqa: E402
from backend.main import app as fastapi_app  # noqa: E402

PORT = 8098
BASE = f"http://127.0.0.1:{PORT}"


def post(path: str, payload: dict):
    return requests.post(f"{BASE}{path}", json=payload, timeout=30)


def match(student: dict, exclude_uuid: str | None = None):
    payload = {"student": student}
    if exclude_uuid:
        payload["exclude_uuid"] = exclude_uuid
    resp = post("/api/match", payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def csv_students() -> list:
    with STUDENTS_CSV.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(80):
        try:
            if requests.get(f"{BASE}/api/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(0.2)

    ok = True

    def check(label: str, condition: bool, detail: str = ""):
        nonlocal ok
        ok &= bool(condition)
        print(f"   {'OK ' if condition else 'FAIL'} {label}" + (f" — {detail}" if detail else ""))

    rows = csv_students()

    print("1. health")
    h = requests.get(f"{BASE}/api/health").json()
    print("  ", h)
    check("модель обучена, а не эвристика", h["model_kind"] == "ml", h["ranker"])
    check("справочник программ загружен", h["programs"] >= 10, f'{h["programs"]} программ')
    check("программ столько же, сколько в programs.csv",
          h["programs"] == len(open("backend/data/programs.csv", encoding="utf-8").read().strip().splitlines()) - 1)

    print("\n2. /api/students — реальные строки из CSV")
    data = requests.get(f"{BASE}/api/students").json()
    print(f"   путь: {data['source']} · записей: {data['count']}")
    check("количество совпадает с CSV", data["count"] == len(rows), f"{data['count']} vs {len(rows)}")
    by_uuid = {s["uuid"]: s for s in data["items"]}
    sample = rows[0]
    api_sample = by_uuid.get(sample["uuid"])
    check("uuid из CSV есть в API", api_sample is not None)
    check(
        "поля совпадают с CSV",
        api_sample is not None
        and api_sample["program_id"] == sample["program_id"]
        and abs(api_sample["gpa"] - float(sample["gpa"])) < 1e-9
        and int(api_sample["education_year"]) == int(sample["education_year"]),
        f"{api_sample and api_sample['program_id']}",
    )

    print("\n3. Запрос профилем реального ученика (+ exclude_uuid)")
    target = rows[7]
    profile = {
        "education_tier": target["education_tier"],
        "education_year": int(target["education_year"]),
        "gpa": float(target["gpa"]),
        "program_tags": target["program_tags"].split("|"),
    }
    r = match(profile, exclude_uuid=target["uuid"])
    top = r["items"][0]
    print(f"   ученик {target['uuid'][:8]} ({target['program_id']}) → топ-1: {top['program_id']} {top['match_percent']}%")
    check("топ-1 совпал с реальной программой", top["program_id"] == target["program_id"])
    check("сам ученик исключён из соседей", all(n["uuid"] != target["uuid"] for n in r["meta"]["neighbors"]))
    check("k соседей", len(r["meta"]["neighbors"]) == r["meta"]["neighbor_k"] == 10)
    check("студентов в датасете = строк в CSV", r["meta"]["students_in_dataset"] == len(rows))

    print("\n4. Голоса реальных соседей ")
    support_sum = sum(i["neighbor_support"] for i in r["items"])
    print("   поддержка по программам:", {i["program_id"]: i["neighbor_support"] for i in r["items"] if i["neighbor_support"]})
    check("сумма поддержки = k", support_sum == r["meta"]["neighbor_k"], f"{support_sum}")
    check("топ-1 получил большинство соседей", top["neighbor_support"] >= 5, f"{top['neighbor_support']}/10")
    check("доля соседей в скоре учтена", 0 < r["meta"]["neighbor_blend"] < 1, str(r["meta"]["neighbor_blend"]))

    print("\n5. Свой профиль (без exclude_uuid)")
    custom = {
        "education_tier": "undergraduate",
        "education_year": 2,
        "gpa": 3.0,
        "program_tags": ["data", "research", "python"],
    }
    r2 = match(custom)
    print("   топ-3:", [(i["program_id"], i["match_percent"]) for i in r2["items"][:3]])
    check("ответ 200 и есть карточки", len(r2["items"]) == 10)
    check("соседи найдены", len(r2["meta"]["neighbors"]) == 10)
    check("шкала не схлопнулась в 0/100", len({i["match_percent"] for i in r2["items"]}) > 2,
          str(sorted({i["match_percent"] for i in r2["items"]}, reverse=True)[:5]))

    print("\n6. Валидация")
    check("пустые теги → 422", post("/api/match", {"student": {**custom, "program_tags": []}}).status_code == 422)
    check("GPA > 4 → 422", post("/api/match", {"student": {**custom, "gpa": 4.5}}).status_code == 422)

    print("\n7. Обратная связь")
    before = requests.get(f"{BASE}/api/feedback/stats").json()["total"]
    fb = post("/api/feedback", {"program_id": top["program_id"], "relevant": True, "student": profile, "comment": "smoke"})
    check("оценка записана", fb.status_code == 200 and fb.json()["stats"]["total"] == before + 1)

    print("\n8. Управление данными и моделями (/api/admin)")
    ov = requests.get(f"{BASE}/api/admin/overview", timeout=15).json()
    check("overview отвечает", "active" in ov and "ranker" in ov, f"версий: {ov.get('versions')}")
    ds = requests.get(f"{BASE}/api/admin/datasets", timeout=30).json()
    pairs_files = [i for i in ds["items"] if i["kind"] == "pairs"]
    check("датасеты найдены", len(ds["items"]) > 0, f"{len(ds['items'])} файлов")
    check("есть хотя бы один файл с парами", len(pairs_files) > 0)

    if pairs_files:
        insp = post("/api/admin/datasets/inspect", {"path": pairs_files[0]["path"]}).json()
        check("инспекция пар проходит", insp["ok"] is True, pairs_files[0]["path"])
        check("позитивы посчитаны", insp["stats"].get("positives", 0) > 0, str(insp["stats"].get("positives")))

    st_ = post("/api/admin/datasets/inspect", {"path": "ml/datasets/students.csv"}).json()
    check("анкеты без label отбиваются", st_["ok"] is False and st_["kind"] == "students")

    escape = post("/api/admin/datasets/inspect", {"path": "../../etc/passwd"})
    check("путь вне проекта отбивается", escape.status_code == 400, str(escape.status_code))

    mv = requests.get(f"{BASE}/api/admin/models", timeout=15).json()
    check("список версий отвечает", "items" in mv and "active" in mv, f"версий: {len(mv['items'])}")

    print("\n9. Скрапер GradCafe (офлайн, без обращения к сайту)")
    # Проверяется разбор и сводка, а не сеть: тест не должен падать, когда у
    # сайта Cloudflare или у машины нет интернета.
    fixture = Path("ml/incoming/uploads/_smoke_gradcafe.csv")
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(
        "id,school,program,level,decision,season,ugpa,status,created_at\n"
        "1,Uni A,Computer Science,PhD,Accepted,Fall 2026,3.9,American,2026-11-01\n"
        "2,Uni B,Computer Science,PhD,Rejected,Fall 2026,3.1,American,2026-11-02\n"
        "3,Uni C,Computer Science,Masters,Accepted,Fall 2026,,International,2026-11-03\n"
        "4,Uni D,Physics,PhD,Accepted,Fall 2026,3.8,American,2026-11-04\n",
        encoding="utf-8",
    )
    try:
        agg = post("/api/admin/scrape/aggregate", {"path": str(fixture)}).json()
        check("сводка посчитана", agg["records"] == 4, str(agg.get("records")))
        check("пустой GPA не считается баллом", agg["with_gpa"] == 3, str(agg.get("with_gpa")))
        cs = next(p for p in agg["programs"] if p["program"] == "Computer Science")
        check("медиана по направлению", cs["gpa_median"] == 3.5, str(cs["gpa_median"]))
        check("медиана поступивших", cs["accepted_median"] == 3.9, str(cs["accepted_median"]))
        check("отказы отдельно", cs["rejected_median"] == 3.1, str(cs["rejected_median"]))
        check("стыковка с нашими тегами", len(agg["comparison"]["rows"]) >= 1,
              f"покрытие {agg['comparison']['coverage']}")

        prop = post("/api/admin/scrape/propose", {"path": str(fixture)}).json()
        check("предложение порогов создано", prop["changed"] >= 1, f"{prop['changed']} программ")
        check("оригинал programs.csv не изменён", "programs_suggested_" in prop["path"])

        dl = requests.get(f"{BASE}/api/admin/datasets/download", params={"path": str(fixture)}, timeout=10)
        check("скачивание файла работает", dl.status_code == 200 and dl.text.startswith("id,"))
        bad = requests.get(f"{BASE}/api/admin/datasets/download", params={"path": "../../etc/passwd"}, timeout=10)
        check("скачивание вне проекта отбивается", bad.status_code == 400, str(bad.status_code))
    finally:
        fixture.unlink(missing_ok=True)

    print("\n10. Перезагрузка модели")
    rl = post("/api/model/reload", {})
    check("reload → обученная модель", rl.status_code == 200 and rl.json()["ranker"] == "gradient-boosting-v1",
          str(rl.status_code))

    server.should_exit = True
    thread.join(timeout=5)
    print("\n" + ("ВСЁ ОК ✅" if ok else "ЕСТЬ ПАДЕНИЯ ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
