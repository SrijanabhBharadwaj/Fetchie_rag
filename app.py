import streamlit as st
from core.config import DEFAULT_TOP_K, DEFAULT_VECTOR_WEIGHT, SUPPORTED_EXTENSIONS
from core.loaders import load_uploaded_file
from core.vectorstore import (
    upsert_document,
    query_chunks,
    list_indexed_sources,
    clear_collection,
)
from core.generator import generate_grounded_answer

st.set_page_config(page_title="FetChie", page_icon="💬", layout="centered")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("Knowledge Base")
    if st.button("New Chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )

    if st.button("Add to Knowledge Base", type="primary", width="stretch"):
        if not uploaded_files:
            st.warning("Select at least one file first.")
        else:
            for uf in uploaded_files:
                text, err = load_uploaded_file(uf)
                if err:
                    st.warning(f"{uf.name}: {err}")
                    continue
                count = upsert_document(uf.name, uf.getvalue(), text)
                st.success(f"{uf.name}: {count} chunks indexed")

    st.divider()
    top_k = st.slider("Chunks per answer (top_k)", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    vector_weight = st.slider(
        "Vector search weight",
        min_value=0.0,
        max_value=1.0,
        value=DEFAULT_VECTOR_WEIGHT,
        step=0.05,
        help="Higher values favor semantic/vector search. Lower values favor exact keyword/BM25 search.",
    )

    sources = list_indexed_sources()
    st.caption(f"Indexed files: {len(sources)} | Total chunks: {sum(sources.values())}")
    for name, count in sources.items():
        st.text(f"• {name} ({count})")

    if sources and st.button("Clear All Data", width="stretch"):
        clear_collection()
        st.session_state.messages = []
        st.rerun()

st.title("Fetchie🐾")
st.caption("Ask grounded questions across your uploaded PDFs, docs, notes, and spreadsheets.")

if not st.session_state.messages:
    starters = [
        "Summarize the uploaded documents",
        "List key dates, policies, or numbers",
        "Compare details across the files",
    ]
    cols = st.columns(3)
    for col, prompt_text in zip(cols, starters):
        if col.button(prompt_text, width="stretch"):
            st.session_state.messages.append({"role": "user", "content": prompt_text})
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** (chunk {s['chunk_id']}): {s['text'][:240]}...")

if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    last_q = st.session_state.messages[-1]["content"]
    with st.chat_message("assistant"):
        with st.status("Searching documents & drafting answer...", expanded=False):
            chunks = query_chunks(
                last_q,
                top_k=top_k,
                vector_weight=vector_weight,
            )
            answer = generate_grounded_answer(last_q, chunks)
        st.markdown(answer)
        if chunks:
            with st.expander("Sources used"):
                for c in chunks:
                    st.markdown(f"**{c['source']}** (chunk {c['chunk_id']}): {c['text'][:240]}...")
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": chunks})

user_input = st.chat_input("Ask something about your uploaded files...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.rerun()
