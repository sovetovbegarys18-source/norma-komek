import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
CHROMA_DIR = str(ROOT / "chroma_db")
COLLECTION_NAME = "normakomek"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 4

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "Отвечай только по предоставленным фрагментам. "
    "Укажи название документа и пункт или страницу. "
    "Если ответа во фрагментах нет, ответь: Базе по этому вопросу данных не найдено. "
    "Ничего не выдумывай"
)
