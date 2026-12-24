from google import genai
from core.config import GEMINI_MODEL, get_api_key


def generate_grounded_answer(question: str, chunks: list[dict]) -> str:
    api_key = get_api_key()
    if not api_key:
        return (
            "Gemini is not configured yet. Add `GEMINI_API_KEY=your_key_here` "
            "to `rag_app/.env`, then restart the app."
        )

    if not chunks:
        return "I don't see any indexed documents yet. Upload files in the sidebar first."

    context_blocks = "\n\n".join(
        f"[{c['source']} | chunk {c['chunk_id']}]\n{c['text']}" for c in chunks
    )

    prompt = (
        "You are a helpful, clear assistant answering questions strictly from the provided documents.\n"
        "If the answer is not in the context, say you don't have enough information in the uploaded files.\n"
        "Mention source filenames naturally when referencing facts.\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"Question: {question}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return (response.text or "Gemini returned no usable answer text.").strip()
    except Exception as exc:
        return f"Gemini API error: {exc}"


def generate_answer(
    question: str,
    top_k: int = 6,
    vector_weight: float = 0.5,
    filters: dict | None = None,
    history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    from core.vectorstore import query_chunks

    chunks = query_chunks(
        question,
        top_k=top_k,
        vector_weight=vector_weight,
        filters=filters,
    )
    answer = generate_grounded_answer(question, chunks)
    return answer, chunks