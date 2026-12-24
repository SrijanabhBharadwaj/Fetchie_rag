import hashlib
import re
import chromadb
from rank_bm25 import BM25Okapi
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


def upsert_chunks(filename: str, text: str, doc_type: str = "general") -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0

    file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "source": filename,
            "chunk_id": i,
            "file_hash": file_hash,
            "doc_type": doc_type,
        }
        for i in range(len(chunks))
    ]
    embeddings = get_embedder().encode(chunks, normalize_embeddings=True).tolist()

    col = get_collection()
    col.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def list_sources(col=None) -> list[str]:
    col = col or get_collection()
    if col.count() == 0:
        return []
    data = col.get(include=["metadatas"])
    sources = {
        (meta or {}).get("source", "unknown")
        for meta in data.get("metadatas", [])
    }
    sources.discard("unknown")
    return sorted(sources)


def query_chunks(
    question: str,
    top_k: int = 5,
    vector_weight: float = 0.65,
    filters: dict | None = None,
) -> list[dict]:
    col = get_collection()
    count = col.count()
    if count == 0:
        return []

    filters = filters or {}
    vector_weight = min(1.0, max(0.0, vector_weight))
    bm25_weight = 1.0 - vector_weight
    candidate_count = min(count, max(top_k * 3, top_k))

    q_emb = get_embedder().encode([question], normalize_embeddings=True).tolist()
    query_args = {
        "query_embeddings": q_emb,
        "n_results": candidate_count,
    }
    if filters:
        query_args["where"] = filters
    vector_result = col.query(**query_args)

    vector_docs = vector_result.get("documents", [[]])[0]
    vector_metas = vector_result.get("metadatas", [[]])[0]
    candidates: dict[tuple[str, int, str], dict] = {}
    vector_ranking: list[tuple[str, int, str]] = []

    for doc, meta in zip(vector_docs, vector_metas):
        metadata = meta or {}
        source = metadata.get("source", "unknown")
        chunk_id = metadata.get("chunk_id", -1)
        key = (str(source), int(chunk_id), doc)
        vector_ranking.append(key)
        candidates[key] = {
            "source": source,
            "chunk_id": chunk_id,
            "text": doc,
            "locator": f"chunk {chunk_id}",
            "snippet": doc[:240],
        }

    all_data = col.get(include=["documents", "metadatas"])
    all_docs = all_data.get("documents", [])
    all_metas = all_data.get("metadatas", [])
    bm25_ranking: list[tuple[str, int, str]] = []

    if all_docs:
        tokenized_corpus = [_bm25_tokens(doc) for doc in all_docs]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(_bm25_tokens(question))
        bm25_order = sorted(
            range(len(all_docs)),
            key=lambda index: (-float(bm25_scores[index]), index),
        )

        for index in bm25_order:
            doc = all_docs[index]
            metadata = all_metas[index] if index < len(all_metas) else {}
            metadata = metadata or {}
            if any(metadata.get(key) != value for key, value in filters.items()):
                continue
            source = metadata.get("source", "unknown")
            chunk_id = metadata.get("chunk_id", -1)
            key = (str(source), int(chunk_id), doc)
            bm25_ranking.append(key)
            candidates.setdefault(key, {
                "source": source,
                "chunk_id": chunk_id,
                "text": doc,
                "locator": f"chunk {chunk_id}",
                "snippet": doc[:240],
            })

    fused_scores: dict[tuple[str, int, str], float] = {}
    rank_constant = 60

    for rank, key in enumerate(vector_ranking, start=1):
        fused_scores[key] = fused_scores.get(key, 0.0) + (
            vector_weight / (rank_constant + rank)
        )

    for rank, key in enumerate(bm25_ranking, start=1):
        fused_scores[key] = fused_scores.get(key, 0.0) + (
            bm25_weight / (rank_constant + rank)
        )

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: (-fused_scores[key], key),
    )
    return [candidates[key] for key in ranked_keys[:top_k]]


def _bm25_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text.lower())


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