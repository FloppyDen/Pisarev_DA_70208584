"""Запуск обучения из интерфейса: очередь задач и чтение журнала.

Обучение идёт **отдельным процессом** (`python -m ml.train ...`), а не в потоке
API. Причин две:

1. Обучение на 108 960 парах занимает около минуты. В потоке оно не блокирует
   event loop целиком (sklearn отпускает GIL), но пиковое потребление памяти
   делит с сервисом, который в это время продолжает отвечать на `/api/match`.
2. Падение обучения (нехватка памяти, битый CSV, KeyboardInterrupt) не должно
   уносить с собой API. В отдельном процессе это просто ненулевой код возврата.

Журнал читается построчно из объединённого stdout+stderr и складывается в общий
реестр задач (`services/jobs.py`) — интерфейс показывает хвост, а не ждёт
завершения молча. Ровно те же команды работают в терминале: веб-кнопка не
создаёт отдельного способа обучения, и это принципиально. Если бы здесь был свой
путь, метрики из интерфейса и из консоли однажды разошлись бы.
"""

from __future__ import annotations

import subprocess
import sys
import threading

from ..config import PROJECT_ROOT
from . import jobs, models

STORE = jobs.JobStore()


def _run(job_id: str, cmd: list[str], pairs: str, activate_after: bool, label: str | None) -> None:
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except Exception as exc:                      # сюда попадаем, если python не найден
        STORE.append(job_id, f"не удалось запустить процесс: {exc}")
        STORE.finish(job_id, "failed", returncode=1)
        return

    STORE.set_meta(job_id, pid=proc.pid)
    assert proc.stdout is not None
    for line in proc.stdout:
        STORE.append(job_id, line)

    code = proc.wait()
    if code != 0:
        STORE.finish(job_id, "failed", returncode=code)
        return

    # Обучение прошло — сохраняем снимок версии и, если просили, активируем.
    # Ошибка здесь не отменяет факт обучения, поэтому статус «done», а причина
    # видна в result["post_error"], а не в молчаливом «всё хорошо».
    try:
        snap = models.snapshot(label=label or "из интерфейса", trained_on=pairs)
        STORE.set_result(job_id, version=snap["name"], metrics=snap["metrics"])
        if activate_after:
            per = models.activate(snap["name"])
            STORE.set_result(job_id, activated=per["ranker"])
    except Exception as exc:
        STORE.set_result(job_id, post_error=f"Обучение прошло, но снимок версии не сохранился: {exc}")
    STORE.finish(job_id, "done", returncode=0)


def start(
    pairs: str,
    *,
    folds: int = 5,
    with_loo: bool = True,
    label: str | None = None,
    activate_after: bool = True,
) -> dict:
    """Поставить обучение в очередь и вернуть задачу."""
    if not 2 <= int(folds) <= 10:
        raise ValueError("Число фолдов от 2 до 10")
    if pairs != "canonical" and not (PROJECT_ROOT / pairs).exists():
        raise ValueError(f"Файл пар не найден: {pairs}")

    cmd = [sys.executable, "-m", "ml.train", "--pairs", pairs, "--folds", str(int(folds))]
    if not with_loo:
        cmd.append("--no-loo")

    job = STORE.create(
        "train",
        {
            "pairs": pairs,
            "folds": int(folds),
            "with_loo": bool(with_loo),
            "label": label,
            "activate_after": bool(activate_after),
            "command": " ".join(cmd[1:]),
        },
    )
    threading.Thread(
        target=_run, args=(job["id"], cmd, pairs, bool(activate_after), label), daemon=True
    ).start()
    return status(job["id"])


def _flatten(job: dict) -> dict:
    """Склеить meta и result в плоский ответ.

    Интерфейс и `/api/admin/train/{id}` исторически читают плоские поля
    (`pairs`, `metrics`, `version`). Внутри реестра они разложены по meta/result,
    и разбирать эту структуру в двух местах — лишний повод их рассинхронизировать.
    """
    out = {**job["meta"], **job["result"]}
    out.update(
        {
            k: job[k]
            for k in ("id", "kind", "status", "started_at", "finished_at", "returncode",
                      "log", "log_truncated")
        }
    )
    return out


def status(job_id: str) -> dict:
    return _flatten(STORE.get(job_id))


def history() -> list[dict]:
    return STORE.history()


def running() -> bool:
    return STORE.running("train")
