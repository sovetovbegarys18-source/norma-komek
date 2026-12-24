import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
INDEX_CACHE = ROOT / "index_cache.json.gz"  # необязательный кэш, ускоряет запуск
TOP_K = 5

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "Отвечай только по предоставленным фрагментам. "
    "Укажи название документа и пункт или страницу. "
    "Если ответа во фрагментах нет, ответь: Базе по этому вопросу данных не найдено. "
    "Ничего не выдумывай"
)
