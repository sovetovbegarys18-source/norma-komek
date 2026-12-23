import math
import re
from collections import Counter
from threading import Lock

from chromadb import PersistentClient

from config import CHROMA_DIR, COLLECTION_NAME

WORD_RE = re.compile(r"[А-Яа-яЁёҚқӨөҮүҰұҒғҢңҺһІіA-Za-z0-9]{3,}")
STOP = {
    "что", "как", "для", "при", "или", "его", "она", "они", "все", "это", "эти",
    "так", "быть", "если", "нужно", "какие", "какой", "какая", "каких", "чем",
    "где", "когда", "кто", "про", "под", "над", "без", "между", "через", "после",
    "перед", "также", "может", "можно", "должен", "должна", "должны", "есть",
    "қандай", "үшін", "және", "болып", "немесе",
}
DEF_Q = re.compile(r"^\s*(что\s+такое|что\s+значит|что\s+означает|определение|понятие)\s+", re.I)
DEF_BOOST = 6.0  # бонус фрагментам, где термин из вопроса «что такое X» определяется: «X: ...» или «X – ...»
STEM_LEN = 5  # грубый "стемминг": первые 5 букв слова (подходит для русского и казахского)

_lock = Lock()
_index = {"count": -1, "docs": [], "metas": [], "tf": [], "df": Counter(), "avg_len": 1.0}


def get_collection():
    client = PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _stems(text: str) -> list[str]:
    return [w.lower()[:STEM_LEN] for w in WORD_RE.findall(text) if w.lower() not in STOP]


def _load_index(collection):
    """Кэш для ключевого поиска: все фрагменты из Chroma, считаются один раз."""
    count = collection.count()
    with _lock:
        if _index["count"] == count:
            return _index
        data = collection.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        tfs, df, total = [], Counter(), 0
        for text in docs:
            tf = Counter(_stems(text or ""))
            tfs.append(tf)
            total += sum(tf.values())
            for s in tf:
                df[s] += 1
        _index.update(
            count=count, docs=docs, metas=metas, tf=tfs, df=df,
            avg_len=(total / len(docs)) if docs else 1.0,
        )
        return _index


def keyword_search(collection, question: str, n_results: int = 4) -> list[dict]:
    """BM25 по основам слов: находит фрагменты, где встречаются слова вопроса."""
    idx = _load_index(collection)
    q = list(dict.fromkeys(_stems(question)))
    if not q or not idx["docs"]:
        return []
    n_docs = len(idx["docs"])
    k1, b = 1.5, 0.75
    def_pattern = None
    m = DEF_Q.match(question)
    if m:
        term = [w.lower() for w in WORD_RE.findall(question[m.end():])]
        if term:
            def_pattern = re.compile(
                r"\b" + r"\W+".join(re.escape(w[: max(4, len(w) - 2)]) + r"\w*" for w in term)
                + r"(?::|\s[–—-]\s)"
            )
    scored = []
    for i, tf in enumerate(idx["tf"]):
        length = sum(tf.values()) or 1
        score = 0.0
        for s in q:
            f = tf.get(s, 0)
            if not f:
                continue
            idf = math.log(1 + (n_docs - idx["df"][s] + 0.5) / (idx["df"][s] + 0.5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / idx["avg_len"]))
        if score > 0:
            if def_pattern and def_pattern.search((idx["docs"][i] or "").lower()):
                score += DEF_BOOST
            scored.append((score, i))
    scored.sort(reverse=True)
    hits = []
    for score, i in scored[:n_results]:
        meta = idx["metas"][i] or {}
        hits.append({
            "text": idx["docs"][i] or "",
            "source": meta.get("source", "неизвестный документ"),
            "page": meta.get("page", "?"),
            "distance": None,
        })
    return hits


def retrieve(question: str, n_results: int = 4) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    # 1) ключевой поиск (надёжен на русском и казахском)
    hits = keyword_search(collection, question, n_results=n_results)

    # 2) векторный поиск (по смыслу), дополняет ключевой
    result = collection.query(
        query_texts=[question],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    seen = {(h["source"], h["page"], h["text"][:80]) for h in hits}
    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        item = {
            "text": text or "",
            "source": meta.get("source", "неизвестный документ"),
            "page": meta.get("page", "?"),
            "distance": distance,
        }
        key = (item["source"], item["page"], item["text"][:80])
        if key not in seen:
            seen.add(key)
            hits.append(item)

    return hits[: n_results + 2]
