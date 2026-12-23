import hashlib
import chromadb
from sentence_transformers import SentenceTransformer
from core.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

_EMBEDDER: SentenceTransformer | None = None
_CHROMA_CLIENT = None


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL)
    return _EMBEDDER


def get_collection():
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        _CHROMA_CLIENT = chromadb.PersistentClient(path=CHROMA_DIR)
    return _CHROMA_CLIENT.get_or_create_collection(name=COLLECTION_NAME)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(cleaned), step):
        part = cleaned[start : start + size].strip()
        if part:
            chunks.append(part)
        if start + size >= len(cleaned):
            break
    return chunks


def upsert_document(filename: str, raw_bytes: bytes, text: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0

    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": filename, "chunk_id": i, "file_hash": file_hash} for i in range(len(chunks))]
    embeddings = get_embedder().encode(chunks, normalize_embeddings=True).tolist()

    col = get_collection()
    col.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def query_chunks(question: str, top_k: int = 5) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []

    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=min(top_k, col.count()))

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    return [
        {
            "source": (meta or {}).get("source", "unknown"),
            "chunk_id": (meta or {}).get("chunk_id", -1),
            "text": doc,
        }
        for doc, meta in zip(docs, metas)
    ]


def list_indexed_sources() -> dict[str, int]:
    col = get_collection()
    if col.count() == 0:
        return {}
    data = col.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas", []):
        src = (meta or {}).get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return dict(sorted(counts.items()))


def clear_collection() -> None:
    global _CHROMA_CLIENT
    client = _CHROMA_CLIENT or chromadb.PersistentClient(path=CHROMA_DIR)
    _CHROMA_CLIENT = client
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(name=COLLECTION_NAME)