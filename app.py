import logging
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import DOCS_DIR, OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, ROOT, SYSTEM_PROMPT, TOP_K
from search import get_index

app = FastAPI(title="НормаКөмек")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
app.mount("/files", StaticFiles(directory=str(DOCS_DIR)), name="files")

NO_DATA = "Базе по этому вопросу данных не найдено."


class AskRequest(BaseModel):
    question: str


@app.on_event("startup")
def warm_up():
    get_index()  # строим индекс заранее, чтобы первый запрос не ждал


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/search")
def search(q: str = Query("", max_length=300)):
    return get_index().search(q.strip())


@app.get("/suggest")
def suggest(q: str = Query("", max_length=300), limit: int = Query(8, ge=1, le=20)):
    return {"suggestions": get_index().suggest(q, limit)}


@app.get("/documents")
def list_documents():
    idx = get_index()
    return {"documents": [{**d, "title": idx.title(d["name"])} for d in idx.documents]}


@app.get("/stats")
def stats():
    idx = get_index()
    return {
        "documents_count": len(idx.documents),
        "chunks_count": len(idx.passages),
        "pages_count": sum(d["pages"] for d in idx.documents),
    }


def _sources(hits: list[dict]) -> list[dict]:
    out, seen = [], set()
    for hit in hits:
        key = (hit["source"], hit["page"])
        if key not in seen:
            seen.add(key)
            out.append({"source": hit["source"], "page": hit["page"]})
    return out[:3]


def _llm_answer(question: str, hits: list[dict]) -> str:
    from openai import OpenAI

    context = "\n\n".join(
        f"[{i}] Документ: {h['title']}, страница: {h['page']}\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    kwargs = {"api_key": OPENAI_API_KEY, "timeout": 30.0, "max_retries": 0}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    completion = OpenAI(**kwargs).chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Вопрос пользователя:\n{question}\n\nФрагменты из базы:\n{context}"},
        ],
        temperature=0,
    )
    return (completion.choices[0].message.content or "").strip()


@app.post("/ask")
def ask(body: AskRequest):
    """Используется ИИ-ассистентом. Если модель недоступна, отдаём цитату из нормы, а не ошибку 500."""
    question = (body.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Пустой вопрос")

    result = get_index().search(question, limit=TOP_K)
    hits = result["results"]
    if not hits:
        return {"answer": NO_DATA, "sources": []}

    answer = ""
    if OPENAI_API_KEY:
        try:
            answer = _llm_answer(question if result["kazakh"] else result["corrected"] or question, hits)
        except Exception:
            logging.exception("Модель не ответила")
    if not answer:
        top = hits[0]
        answer = f"Дословно из нормы ({top['title']}, стр. {top['page']}):\n{top['snippet']}"
    if "базе по этому вопросу данных не найдено" in answer.lower():
        return {"answer": answer, "sources": []}
    return {"answer": answer, "sources": _sources(hits)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
