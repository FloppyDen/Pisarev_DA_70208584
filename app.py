"""ЕДИНАЯ ТОЧКА ВХОДА проекта «НИР Matcher».

Здесь нет бизнес-логики — только выбор, что запустить. Сами части живут рядом
и каждая отвечает за своё:

    app.py            ← вы здесь: диспетчер запуска (api / ui / all / train / check)
    backend/main.py   ← backend: HTTP-API, только маршруты и валидация входа
    frontend/app.py   ← frontend: Streamlit-интерфейс, только HTTP-запросы к API
    ml/train.py       ← обучение модели: читает датасет, пишет ranker.joblib

Примеры:

    python app.py api         # API на :8000 (Swagger: /docs)
    python app.py ui          # интерфейс на :8501 (API должен быть запущен)
    python app.py all         # и то, и другое одной командой
    python app.py train       # переобучить модель на текущем датасете
    python app.py check       # проверить, что API отвечает

Подробности по каждому файлу — в STRUCTURE.md.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

API_HOST = os.getenv("NIR_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("NIR_API_PORT", "8000"))
UI_PORT = int(os.getenv("NIR_UI_PORT", "8501"))


# ------------------------------------------------------------------ утилиты


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def _wait_for_port(host: str, port: int, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(host, port):
            return True
        time.sleep(0.2)
    return False


# ------------------------------------------------------------------ команды


def run_api() -> None:
    """Запустить только backend (FastAPI)."""
    import uvicorn

    print(f"▶ API:     http://{API_HOST}:{API_PORT}   (Swagger: /docs)")
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT, reload=False)


def run_ui() -> None:
    """Запустить только frontend (Streamlit)."""
    if not _port_open(API_HOST, API_PORT):
        print(
            f"⚠️  API на {API_HOST}:{API_PORT} не отвечает — интерфейс покажет ошибку.\n"
            f"   Запустите в другом терминале: python app.py api"
        )
    env = {**os.environ, "NIR_API_BASE": os.getenv("NIR_API_BASE", f"http://{API_HOST}:{API_PORT}")}
    print(f"▶ UI:      http://localhost:{UI_PORT}")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
            "--server.port", str(UI_PORT),
            "--server.headless", "true",
        ],
        cwd=ROOT,
        env=env,
        check=False,
    )


def run_all() -> None:
    """Поднять API в фоне и открыть интерфейс. Ctrl+C гасит оба."""
    import threading

    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config("backend.main:app", host=API_HOST, port=API_PORT, log_level="info")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if not _wait_for_port(API_HOST, API_PORT, timeout=30):
        print("❌ API не поднялся за 30 с")
        raise SystemExit(1)

    print(f"▶ API:     http://{API_HOST}:{API_PORT}")
    print(f"▶ UI:      http://localhost:{UI_PORT}")
    try:
        run_ui()
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def run_train(extra: list[str]) -> None:
    """Передать управление ml/train.py, не теряя аргументы."""
    from ml.train import main as train_main

    sys.argv = ["ml.train", *extra]
    train_main()


def run_check() -> None:
    """Проверить, что API жив и какая модель активна."""
    import json
    import urllib.request

    url = f"http://{API_HOST}:{API_PORT}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            print(json.dumps(json.load(resp), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"❌ API недоступен ({exc}).\n   Запустите: python app.py api")
        raise SystemExit(1)


# ------------------------------------------------------------------ CLI

COMMANDS = {
    "api": "только backend (FastAPI) на :8000",
    "ui": "только frontend (Streamlit) на :8501",
    "all": "backend + frontend одной командой",
    "train": "переобучение модели (аргументы передаются в ml/train.py)",
    "check": "проверка здоровья API",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="НИР Matcher — диспетчер запуска",
        epilog="\n".join(f"  {k:8} {v}" for k, v in COMMANDS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", default="help", choices=[*COMMANDS, "help"])
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="аргументы для подкоманды")
    args = parser.parse_args()

    if args.command == "api":
        run_api()
    elif args.command == "ui":
        run_ui()
    elif args.command == "all":
        run_all()
    elif args.command == "train":
        run_train([a for a in args.extra if a != "--"])
    elif args.command == "check":
        run_check()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
