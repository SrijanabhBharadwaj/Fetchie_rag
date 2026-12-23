import streamlit as st
from core.config import DEFAULT_TOP_K, SUPPORTED_EXTENSIONS
from core.loaders import load_uploaded_file
from core.vectorstore import (
    upsert_document,
    query_chunks,
    list_indexed_sources,
    clear_collection,
)
from core.generator import generate_grounded_answer

st.set_page_config(page_title="FetChie", page_icon="💬", layout="centered")

st.markdown(
    """
    <style>
    .linkedin-footer {
        position: fixed;
        right: 20px;
        bottom: 20px;
        z-index: 9999;
    }
    .linkedin-footer a {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border: 1px solid rgba(255, 255, 255, 0.42);
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.14);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        text-decoration: none;
        transition: background 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
    }
    .linkedin-footer a:hover {
        background: rgba(255, 255, 255, 0.22);
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
        transform: translateY(-2px);
    }
    .linkedin-footer a:focus-visible {
        outline: 3px solid #4da3ff;
        outline-offset: 3px;
    }
    .linkedin-footer svg {
        display: block;
        filter: drop-shadow(0 2px 4px rgba(15, 23, 42, 0.14));
    }
    @media (max-width: 640px) {
        .linkedin-footer {
            right: 14px;
            bottom: 14px;
        }
        .linkedin-footer a {
            width: 40px;
            height: 40px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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
            chunks = query_chunks(last_q, top_k=top_k)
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

st.markdown(
    """
    <div class="linkedin-footer" aria-label="LinkedIn profile">
      <a href="https://www.linkedin.com/in/srijanabh-bharadwaj"
         target="_blank"
         rel="noopener noreferrer"
         title="LinkedIn: Srijanabh Bharadwaj"
         aria-label="Open Srijanabh Bharadwaj on LinkedIn">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none"
             xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <rect width="24" height="24" rx="4" fill="#0A66C2"/>
          <path d="M7.2 9.1H4.9V18H7.2V9.1ZM6.05 7.98C6.81 7.98 7.43 7.35 7.43 6.58C7.43 5.81 6.81 5.18 6.05 5.18C5.29 5.18 4.67 5.81 4.67 6.58C4.67 7.35 5.29 7.98 6.05 7.98ZM19.33 13.14C19.33 10.42 17.93 9.08 15.92 9.08C14.62 9.08 13.78 9.78 13.42 10.27V9.1H11.17V18H13.42V13.57C13.42 12.48 13.8 11.43 15.12 11.43C16.42 11.43 16.47 12.67 16.47 13.67V18H18.72V13.14H19.33Z" fill="white"/>
        </svg>
      </a>
    </div>
    """,
    unsafe_allow_html=True,
)