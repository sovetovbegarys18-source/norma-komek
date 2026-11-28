from chromadb import PersistentClient

from config import CHROMA_DIR, COLLECTION_NAME


def get_collection():
    client = PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(question: str, n_results: int = 4) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []

    result = collection.query(
        query_texts=[question],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    for text, meta, distance in zip(documents, metadatas, distances):
        meta = meta or {}
        hits.append(
            {
                "text": text or "",
                "source": meta.get("source", "неизвестный документ"),
                "page": meta.get("page", "?"),
                "distance": distance,
            }
        )
    return hits
