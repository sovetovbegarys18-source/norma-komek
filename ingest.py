"""Проверяет PDF из docs/ и сохраняет кэш индекса (ускоряет запуск сайта).

Запуск необязателен: если кэш устарел, сайт сам прочитает PDF при старте.
"""
import gzip
import json

from config import INDEX_CACHE
from search import extract_documents


def ingest() -> None:
    data = extract_documents()
    if not data["documents"]:
        print("В папке docs/ нет читаемых PDF.")
        return
    for doc in data["documents"]:
        note = "" if doc["passages"] else "  <-- НЕТ ТЕКСТА (скан?), в поиск не попадёт"
        print(f"{doc['name']}: {doc['pages']} стр., {doc['passages']} пунктов{note}")
    with gzip.open(INDEX_CACHE, "wt", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    print(f"Готово. Кэш: {INDEX_CACHE.name} ({INDEX_CACHE.stat().st_size // 1024} КБ)")


if __name__ == "__main__":
    ingest()
