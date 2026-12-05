# Структура проекта: что за что отвечает

Проект разделён на четыре файла, у каждого ровно одна обязанность. Всё
остальное — вспомогательные модули, которые эти четыре используют.

```
nir-matcher/
├── app.py              ← 1. точка входа: диспетчер запуска
├── backend/main.py     ← 2. backend: HTTP-API
├── frontend/app.py     ← 3. frontend: интерфейс
└── ml/train.py         ← 4. обучение модели
```

---

## 1. `app.py` — основной файл

Запускает нужную часть проекта. Бизнес-логики не содержит.

```bash
python app.py api      # только API на :8000
python app.py ui       # только интерфейс на :8501
python app.py all      # оба сразу
python app.py train    # переобучить модель
python app.py check    # жив ли API
```

Нужен, чтобы не помнить флаги uvicorn и streamlit и чтобы команды запуска
были одинаковыми в README, в Docker и на защите.

---

## 2. `backend/main.py` — backend

FastAPI-приложение: только маршруты (`/api/match`, `/api/feedback`,
`/api/model/info`, …) и валидация входа через Pydantic-схемы. Логики
матчинга здесь нет — маршрут вызывает `pipeline.run_match()` и возвращает
результат.

Что за файлом:

| Модуль | Роль |
|---|---|
| `backend/pipeline.py` | оркестратор: скоринг всех программ + слияние с голосом соседей |
| `backend/services/features.py` | **признаки пары** — общие для обучения и рантайма |
| `backend/services/ranking.py` | загрузка модели с диска, эвристический фолбэк, hot-reload |
| `backend/services/neighbors.py` | поиск похожих реальных учеников в students.csv |
| `backend/services/tagmap.py` | семантический маппинг тегов (только fallback) |
| `backend/db.py` | чтение CSV + запись `feedback.jsonl` |
| `backend/schemas.py` | Pydantic-модели запроса и ответа |
| `backend/config.py` | все пути и числовые параметры |

Граница: backend **читает** `ml/model/ranker.joblib`, но никогда его не пишет.
Обучение — снаружи.

---

## 3. `frontend/app.py` — frontend

Streamlit-интерфейс: анкета, карточки результатов, кнопки 👍/👎.
Общается с backend только по HTTP (`requests` к `NIR_API_BASE`). Ни CSV,
ни модель не трогает — поэтому интерфейс можно заменить (React, мобильное
приложение) без единой правки в backend.

Если интерфейс показывает ошибку — почти всегда backend не запущен:
`python app.py api`.

---

## 4. `ml/train.py` — обучение модели

Читает датасет, считает признаки, обучает `GradientBoostingClassifier`,
пишет `ml/model/ranker.joblib` и `ml/model/metrics.json`.

```bash
python -m ml.train                          # метки из students.csv
python -m ml.train --pairs data/labeled.csv # внешний размеченный датасет
```

Ключевое: этот файл **не решает**, откуда берутся метки. Это решает
`ml/dataset.py`, а формат датасета описан в `ml/DATASET.md`. Поэтому работа
над качеством модели не трогает код обучения — она идёт в датасете.

Что за файлом:

| Модуль | Роль |
|---|---|
| `ml/dataset.py` | сборка пар: канонические метки или внешний файл |
| `ml/DATASET.md` | **рабочий документ по датасету** — сюда смотреть первым |
| `ml/evaluate.py` | сквозная оценка на реальных анкетах |
| `ml/ablation.py` | вклад отдельных компонентов |
| `ml/eval_tagmap.py` | проверка семантического маппинга |
| `ml/import_students.py` | замена students.csv с валидацией |

---

## Поток данных

```
students.csv ─┐
programs.csv ─┴→ ml/dataset.py → ml/train.py → ranker.joblib
                                                      ↓
анкета → frontend → backend/main.py → pipeline.py ────┘
                                            ↓
                                    карточки программ
                                            ↓
                                       👎/👍 → feedback.jsonl
```

Важно: `students.csv` используется и для обучения, и как корпус соседей в
рантайме. Это ловушка при оценке — подробно в `ml/DATASET.md`, раздел
«Известные утечки».
