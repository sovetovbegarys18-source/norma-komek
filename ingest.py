from pathlib import Path

from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR
from rag import get_collection


def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def load_pdf_chunks(pdf_path: Path) -> tuple[list[str], list[dict], list[str]]:
    reader = PdfReader(str(pdf_path))
    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []
    source = pdf_path.name

    for page_index, page in enumerate(reader.pages):
        page_no = page_index + 1
        raw = page.extract_text() or ""
        for i, chunk in enumerate(chunk_text(raw)):
            chunk_id = f"{source}::p{page_no}::{i}"
            documents.append(chunk)
            metadatas.append({"source": source, "page": page_no})
            ids.append(chunk_id)
    return documents, metadatas, ids


def ingest() -> None:
    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"В папке {DOCS_DIR} нет PDF. Положите нормативные документы и запустите снова.")
        return

    collection = get_collection()
    total = 0
    for pdf_path in pdfs:
        documents, metadatas, ids = load_pdf_chunks(pdf_path)
        if not documents:
            print(f"Пропуск (нет текста): {pdf_path.name}")
            continue
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        total += len(documents)
        print(f"{pdf_path.name}: {len(documents)} фрагментов")

    print(f"Готово. Всего фрагментов в коллекции: {collection.count()} (добавлено/обновлено {total}).")


if __name__ == "__main__":
    ingest()
