# НормаКөмек

Минимальный прототип веб-чата: ИИ-ассистент по строительным нормам РК.

## Структура

- `docs/` — PDF нормативных документов
- `ingest.py` — нарезка PDF и запись в Chroma
- `app.py` — FastAPI: страница чата и `/ask`
- `rag.py` — доступ к векторной базе
- `static/index.html` — простой чат
- `chroma_db/` — локальное хранилище Chroma (создаётся при ingest)

## Запуск

```powershell
cd C:\Users\bekar\norma-komek
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# впишите OPENAI_API_KEY в .env
```

1. Положите PDF в `docs/`
2. `python ingest.py`
3. `uvicorn app:app --reload`
4. Откройте http://127.0.0.1:8000
