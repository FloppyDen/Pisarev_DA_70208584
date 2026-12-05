"""Запуск обучения из интерфейса: очередь задач и чтение лога.

Обучение идёт **отдельным процессом** (`python -m ml.train ...`), а не в потоке
API. Причин две:

1. Обучение на 108 960 парах занимает около минуты. В потоке оно не блокирует
   event loop целиком (sklearn отпускает GIL), но пиковое потребление памяти
   делит с сервисом, который в это время продолжает отвечать на `/api/match`.
2. Падение обучения (нехватка памяти, битый CSV, KeyboardInterrupt) не должно
   уносить с собой API. В отдельном процессе это просто ненулевой код возврата.

Лог читается построчно из объединённого stdout+stderr и складывается в список —
интерфейс показывает хвост, а не ждёт завершения молча. Ровно те же команды
работают в терминале: веб-кнопка не создаёт отдельного способа обучения, и это
принципиально. Если бы здесь был свой путь, метрики из интерфейса и из консоли
однажды разошлись бы.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from ..config import PROJECT_ROOT
from . import models

MAX_LOG_LINES = 500
_JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()
MAX_JOBS_KEPT = 20


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _trim_log(job: dict) -> None:
    if len(job["log"]) > MAX_LOG_LINES:
        job["log"] = job["log"][-MAX_LOG_LINES:]
        job["log_truncated"] = True


def _run(job_id: str, cmd: list[str]) -> None:
    job = _JOBS[job_id]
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
        job.update(status="failed", finished_at=_now(), error=str(exc))
        return

    with _LOCK:
        job["pid"] = proc.pid

    assert proc.stdout is not None
    for line in proc.stdout:
        with _LOCK:
            job["log"].append(line.rstrip("\n"))
            _trim_log(job)

    code = proc.wait()
    with _LOCK:
        job["returncode"] = code
        job["finished_at"] = _now()
        job["status"] = "done" if code == 0 else "failed"

    if code == 0:
        try:
            snap = models.snapshot(label=job.get("label") or "из интерфейса", trained_on=job["pairs"])
            with _LOCK:
                job["version"] = snap["name"]
                job["metrics"] = snap["metrics"]
            if job.get("activate_after"):
                res = models.activate(snap["name"])
                with _LOCK:
                    job["activated"] = res["ranker"]
        except Exception as exc:
            with _LOCK:
                job["post_error"] = f"Обучение прошло, но снимок версии не сохранился: {exc}"


def start(
    pairs: str,
    *,
    folds: int = 5,
    with_loo: bool = True,
    label: str | None = None,
    activate_after: bool = True,
) -> dict:
    """Поставить обучение в очередь и вернуть идентификатор задачи."""
    if not 2 <= int(folds) <= 10:
        raise ValueError("Число фолдов от 2 до 10")
    if not (PROJECT_ROOT / pairs).exists():
        raise ValueError(f"Файл пар не найден: {pairs}")

    cmd = [sys.executable, "-m", "ml.train", "--pairs", pairs, "--folds", str(int(folds))]
    if not with_loo:
        cmd.append("--no-loo")

    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        # держим не больше MAX_JOBS_KEPT задач, чтобы словарь не рос бесконечно
        if len(_JOBS) >= MAX_JOBS_KEPT:
            oldest = min(_JOBS.values(), key=lambda j: j["started_at"])
            _JOBS.pop(oldest["id"], None)
        _JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "pairs": pairs,
            "folds": int(folds),
            "with_loo": bool(with_loo),
            "label": label,
            "activate_after": bool(activate_after),
            "command": " ".join(cmd[1:]),
            "started_at": _now(),
            "finished_at": None,
            "returncode": None,
            "log": [],
            "log_truncated": False,
            "pid": None,
        }

    threading.Thread(target=_run, args=(job_id, cmd), daemon=True).start()
    return status(job_id)


def status(job_id: str) -> dict:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise ValueError(f"Задача не найдена: {job_id}")
        return dict(job)


def history() -> list[dict]:
    with _LOCK:
        jobs = sorted(_JOBS.values(), key=lambda j: j["started_at"], reverse=True)
        return [
            {
                "id": j["id"],
                "status": j["status"],
                "pairs": j["pairs"],
                "started_at": j["started_at"],
                "finished_at": j["finished_at"],
                "returncode": j["returncode"],
                "version": j.get("version"),
            }
            for j in jobs
        ]


def running() -> bool:
    with _LOCK:
        return any(j["status"] == "running" for j in _JOBS.values())
