from collections import Counter
import os
import re
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel
from pypdf import PdfReader

from config import DOCS_DIR, OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, ROOT, SYSTEM_PROMPT, TOP_K
from rag import get_collection, retrieve

app = FastAPI(title="НормаКөмек")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
app.mount("/files", StaticFiles(directory=str(DOCS_DIR)), name="files")

NO_DATA_PHRASE = "базе по этому вопросу данных не найдено"
WORD_RE = re.compile(
    r"[А-Яа-яЁёҚқӨөҮүҰұҒғҢңҺһІіA-Za-z]{2,}(?:-[А-Яа-яЁёҚқӨөҮүҰұҒғҢңҺһІіA-Za-z]{2,})*"
)
SECTION_RE = re.compile(
    r"^\s*(\d+(?:\.\d+){0,3}\.?\s+[А-ЯЁҚӨҮҰҒҢҺІA-Z][^\n]{2,100})\s*$"
)
STOP_WORDS = {
    "или", "для", "при", "под", "над", "без", "про", "что", "как", "так",
    "его", "она", "они", "все", "всё", "это", "эти", "этих", "быть", "того",
    "также", "если", "либо", "между", "через", "после", "перед", "около",
}

_pdf_cache_lock = Lock()
_pdf_cache: dict = {
    "signature": None,
    "documents": [],
    "sections": [],
    "terms": [],
}


class AskRequest(BaseModel):
    question: str


def _docs_signature() -> tuple:
    if not DOCS_DIR.exists():
        return ()
    entries = []
    for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
        try:
            stat = pdf_path.stat()
            entries.append((pdf_path.name, stat.st_mtime_ns, stat.st_size))
        except OSError:
            continue
    return tuple(entries)


def _extract_pdf_index() -> dict:
    """Build cached metadata, section titles, and term counts from PDFs in docs/."""
    signature = _docs_signature()
    with _pdf_cache_lock:
        if _pdf_cache["signature"] == signature:
            return _pdf_cache

        documents: list[dict] = []
        seen_sections: set[str] = set()
        sections: list[str] = []
        word_counts: Counter[str] = Counter()
        bigram_counts: Counter[str] = Counter()

        if DOCS_DIR.exists():
            for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
                try:
                    reader = PdfReader(str(pdf_path))
                    page_count = len(reader.pages)
                except Exception:
                    continue

                documents.append({"name": pdf_path.name, "pages": page_count})

                for page in reader.pages:
                    raw = page.extract_text() or ""
                    for line in raw.splitlines():
                        clean_line = " ".join(line.split())
                        if not clean_line:
                            continue

                        sec_match = SECTION_RE.match(clean_line)
                        if sec_match:
                            title = sec_match.group(1).strip(" .;-:")
                            if 5 <= len(title) <= 95:
                                key = title.lower()
                                if key not in seen_sections:
                                    seen_sections.add(key)
                                    sections.append(title)

                        tokens = [t.lower() for t in WORD_RE.findall(clean_line)]
                        valid_tokens = [t for t in tokens if len(t) >= 3]
                        for tok in valid_tokens:
                            if tok not in STOP_WORDS:
                                word_counts[tok] += 1

                        for a, b in zip(valid_tokens, valid_tokens[1:]):
                            if a not in STOP_WORDS and b not in STOP_WORDS:
                                bigram_counts[f"{a} {b}"] += 1

        terms: list[tuple[str, int]] = []
        for word, cnt in word_counts.items():
            terms.append((word, cnt))
        for phrase, cnt in bigram_counts.items():
            if cnt >= 2 or len(phrase) >= 10:
                terms.append((phrase, cnt))

        _pdf_cache["signature"] = signature
        _pdf_cache["documents"] = documents
        _pdf_cache["sections"] = sections
        _pdf_cache["terms"] = terms
        return _pdf_cache


def is_no_data_answer(answer: str) -> bool:
    normalized = " ".join((answer or "").lower().split()).strip(" .!?:;")
    return NO_DATA_PHRASE in normalized


def format_context(hits: list[dict]) -> str:
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(
            f"[{i}] Документ: {hit['source']}, страница: {hit['page']}\n{hit['text']}"
        )
    return "\n\n".join(parts)


def get_llm_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Не задан OPENAI_API_KEY. Скопируйте .env.example в .env и укажите ключ.",
        )
    kwargs = {"api_key": OPENAI_API_KEY}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/documents")
def list_documents():
    data = _extract_pdf_index()
    return {"documents": data["documents"]}


@app.get("/stats")
def stats():
    """Return real document, page, and vector chunk counts from docs/ and Chroma."""
    data = _extract_pdf_index()
    documents = data["documents"]
    try:
        chunks_count = get_collection().count()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Не удалось прочитать статистику базы фрагментов.",
        ) from exc
    return {
        "documents_count": len(documents),
        "chunks_count": chunks_count,
        "pages_count": sum(doc.get("pages", 0) for doc in documents),
    }


@app.get("/suggest")
def suggest(
    q: str = Query("", description="Строка поиска для подсказок"),
    limit: int = Query(8, ge=1, le=20),
):
    query = " ".join((q or "").strip().lower().split())
    if len(query) < 3:
        return {"suggestions": []}

    data = _extract_pdf_index()
    candidates: list[tuple[int, int, int, str, str]] = []
    seen: set[str] = set()

    for title in data["sections"]:
        low = title.lower()
        if query not in low:
            continue
        if low.startswith(query):
            tier = 0
        elif any(w.startswith(query) for w in WORD_RE.findall(low)):
            tier = 1
        else:
            tier = 2
        if low not in seen:
            seen.add(low)
            candidates.append((tier, 0, -len(title), title, "section"))

    for term, freq in data["terms"]:
        if query not in term:
            continue
        if term.startswith(query):
            tier = 0
        elif any(w.startswith(query) for w in term.split()):
            tier = 1
        else:
            tier = 2
        if term not in seen:
            seen.add(term)
            is_phrase = 1 if " " in term else 0
            candidates.append((tier, is_phrase, freq, term, "term"))

    candidates.sort(key=lambda item: (item[0], item[1], -item[2], len(item[3]), item[3]))
    suggestions = [
        {"text": item[3], "kind": item[4]}
        for item in candidates[:limit]
    ]
    return {"suggestions": suggestions}


@app.post("/ask")
def ask(body: AskRequest):
    question = (body.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Пустой вопрос")

    hits = retrieve(question, n_results=TOP_K)
    if not hits:
        return {
            "answer": "Базе по этому вопросу данных не найдено.",
            "sources": [],
        }

    context = format_context(hits)
    user_message = (
        f"Вопрос пользователя:\n{question}\n\n"
        f"Фрагменты из базы:\n{context}"
    )

    client = get_llm_client()
    completion = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
    )
    answer = (completion.choices[0].message.content or "").strip()

    if is_no_data_answer(answer):
        return {"answer": answer, "sources": []}

    sources = []
    seen = set()
    for hit in hits:
        key = (hit["source"], hit["page"])
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": hit["source"], "page": hit["page"]})
    sources = sources[:3]  # показываем только самые релевантные источники

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
