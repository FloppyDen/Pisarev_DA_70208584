"""Общий реестр фоновых задач: обучение модели и сбор данных.

Обе задачи устроены одинаково: запустились в фоне, пишут журнал построчно,
интерфейс опрашивает статус раз в секунду и показывает хвост. Пока задача была
одна, реестр жил внутри `training.py`. Вторая задача означала бы вторую копию
блокировок, обрезки журнала и вытеснения старых записей — и через месяц они
разошлись бы в мелочах вроде «сколько задач храним».

Задача — обычный словарь, а не класс: он уезжает в JSON как есть, и превращать
его в модель пришлось бы ради того, чтобы тут же разобрать обратно.

Разделение `meta` и `result` не косметическое. `meta` известна в момент запуска
(что и на чём обучаем, какой срез собираем) и не меняется. `result` появляется
только после успеха (путь к файлу, метрики, имя версии). Смешав их, интерфейс
не смог бы отличить «ещё не посчитано» от «посчитано и пусто».
"""

from __future__ import annotations

import threading
import uuid
from datetime import datetime

MAX_LOG_LINES = 500          # хвост журнала, который реально кто-то читает
MAX_JOBS_KEPT = 20           # дольше живут только в файлах на диске


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class JobStore:
    """Потокобезопасный словарь задач. Один экземпляр на вид задачи."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- создание

    def create(self, kind: str, meta: dict | None = None) -> dict:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "kind": kind,
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "returncode": None,
            "log": [],
            "log_truncated": False,
            "meta": dict(meta or {}),
            "result": {},
        }
        with self._lock:
            if len(self._jobs) >= MAX_JOBS_KEPT:
                oldest = min(self._jobs.values(), key=lambda j: j["started_at"])
                self._jobs.pop(oldest["id"], None)
            self._jobs[job_id] = job
        return self.get(job_id)

    # ---------------------------------------------------------------- запись

    def append(self, job_id: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["log"].append(str(line).rstrip("\n"))
            if len(job["log"]) > MAX_LOG_LINES:
                job["log"] = job["log"][-MAX_LOG_LINES:]
                job["log_truncated"] = True

    def set_meta(self, job_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["meta"].update(fields)

    def set_result(self, job_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["result"].update(fields)

    def finish(self, job_id: str, status: str = "done", returncode: int | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = status
            job["returncode"] = returncode
            job["finished_at"] = _now()

    # ---------------------------------------------------------------- чтение

    def get(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f"Задача не найдена: {job_id}")
            out = dict(job)
            out["log"] = list(job["log"])
            out["meta"] = dict(job["meta"])
            out["result"] = dict(job["result"])
            return out

    def exists(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._jobs

    def history(self, limit: int | None = None) -> list[dict]:
        """Краткая сводка без журнала: журнал бывает в сотни строк."""
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)
            if limit:
                jobs = jobs[:limit]
            return [
                {
                    "id": j["id"],
                    "kind": j["kind"],
                    "status": j["status"],
                    "started_at": j["started_at"],
                    "finished_at": j["finished_at"],
                    "returncode": j["returncode"],
                    **{k: v for k, v in j["meta"].items() if k in ("pairs", "season", "target")},
                    **{k: v for k, v in j["result"].items() if k in ("version", "records", "path")},
                }
                for j in jobs
            ]

    def running(self, kind: str | None = None) -> bool:
        with self._lock:
            return any(
                j["status"] == "running" and (kind is None or j["kind"] == kind)
                for j in self._jobs.values()
            )
