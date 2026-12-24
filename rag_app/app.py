import streamlit as st
from core.config import SUPPORTED_EXTENSIONS
from core.loaders import classify_doc_type, load_uploaded_file
from core.vectorstore import (
    clear_collection,
    get_collection,
    list_sources,
    upsert_chunks,
)
from core.generator import generate_answer

st.set_page_config(page_title="Fetchie", layout="wide")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("confirm_reset", False)

collection = get_collection()
sources = list_sources(collection)

header, actions = st.columns([6, 1])
header.title("Fetchie")
header.caption(
    f"{len(sources)} files · {collection.count()} chunks · Hybrid RRF"
)
if actions.button("New Chat", width="stretch"):
    st.session_state.messages = []
    st.rerun()

with st.sidebar:
    st.subheader("Upload")
    files = st.file_uploader(
        "Documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if st.button(
        "Add to Knowledge Base",
        type="primary",
        width="stretch",
        disabled=not files,
    ):
        for uploaded_file in files:
            text, err = load_uploaded_file(uploaded_file)
            if err:
                st.warning(f"{uploaded_file.name}: {err}")
                continue
            doc_type = classify_doc_type(uploaded_file.name)
            added = upsert_chunks(uploaded_file.name, text, doc_type)
            st.success(f"{uploaded_file.name} ({added} chunks)")
        st.rerun()

    st.divider()
    st.subheader("Filters & Search")
    selected_file = st.selectbox("File", ["All"] + sources)
    selected_type = st.selectbox(
        "Type",
        ["all", "catalog", "returns_sop", "size_guide", "general"],
    )
    top_k = st.slider("Chunks per answer", 2, 20, 6)
    vector_weight = st.slider("Vector weight", 0.0, 1.0, 0.5, 0.05)

    st.divider()
    if not st.session_state.confirm_reset:
        if st.button("Clear All Data", width="stretch"):
            st.session_state.confirm_reset = True
            st.rerun()
    elif st.button("Confirm Wipe", type="primary", width="stretch"):
        clear_collection()
        st.session_state.messages = []
        st.session_state.confirm_reset = False
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"Sources ({len(message['sources'])})"):
                for source in message["sources"]:
                    locator = (
                        source.get("locator")
                        or source.get("sheet")
                        or source.get("page")
                        or f"chunk {source.get('chunk_id', '?')}"
                    )
                    st.write(f"**{source.get('source', 'Unknown')}** · {locator}")
                    snippet = source.get("snippet") or source.get("text", "")
                    if snippet:
                        st.caption(snippet[:240])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    filters = {}
    if selected_file != "All":
        filters["source"] = selected_file
    if selected_type != "all":
        filters["doc_type"] = selected_type

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            answer, sources_used = generate_answer(
                question=prompt,
                top_k=top_k,
                vector_weight=vector_weight,
                filters=filters or None,
                history=st.session_state.messages[-7:-1],
            )
        st.markdown(answer)
        if sources_used:
            with st.expander(f"Sources ({len(sources_used)})"):
                for source in sources_used:
                    locator = (
                        source.get("locator")
                        or source.get("sheet")
                        or source.get("page")
                        or f"chunk {source.get('chunk_id', '?')}"
                    )
                    st.write(f"**{source.get('source', 'Unknown')}** · {locator}")
                    snippet = source.get("snippet") or source.get("text", "")
                    if snippet:
                        st.caption(snippet[:240])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources_used}
    )
