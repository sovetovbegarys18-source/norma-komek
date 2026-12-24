# НормаКөмек

Минимальный прототип веб-чата: ИИ-ассистент по строительным нормам РК.

## Структура

- `docs/` — PDF нормативных документов
- `search.py` — умный поиск: пункты норм, опечатки, неполные слова
- `kazakh.py` — словарь казахских строительных терминов для поиска
- `questions.json`, `titles.json` — варианты вопросов и названия документов
- `ingest.py` — проверка PDF и кэш индекса
- `app.py` — FastAPI: страница чата и `/ask`

- `static/index.html` — простой чат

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
