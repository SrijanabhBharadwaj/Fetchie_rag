
# Fetchie — RAG Document Chat

A local Retrieval-Augmented Generation (RAG) chat application for asking grounded, cited questions across PDFs, Word documents, text/Markdown files, and spreadsheets.

**Live Demo:**  [https://app-ea405e9b726bad58.up.railway.app/](https://app-ea405e9b726bad58.up.railway.app/)



## Tech Stack

- **Interface:** Streamlit

- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)

- **Vector Store:** ChromaDB (persistent local storage)

- **Hybrid Retrieval:** Dense vector search + BM25 (`rank-bm25`), combined with Reciprocal Rank Fusion (RRF)

- **LLM:** Google Gemini via the `google-genai` SDK

- **Document Parsing:** Modular Python loaders

## Features

- **Multi-format ingestion:** 
Supports (including sheet and column metadata for spreadsheets)

                     [`.pdf`
                      `.docx`
                      `.txt`
                      `.md`
                      `.csv`
                      `.xlsx`
                      `.xls` ]

- **Hybrid search & tuning:** Balances semantic similarity and exact keyword/ID matching with an adjustable **Vector search weight** slider.

- **Configurable retrieval depth:** Adjust **Chunks per answer** (`top_k`) to fit narrow factual lookups or broad summaries.

- **Grounded citations:** Displays filenames and chunk details under **Sources used** for each response and avoids unsupported facts.

- **Safe indexing:** Persistent local storage in `chroma_db/`, deterministic chunk IDs, and duplicate-safe upserts.

- **Validation & controls:** Warnings for encrypted, corrupted, unsupported, or empty files, plus **New Chat** and **Clear All Data** controls.

## Project Structure

```text
rag_app/
├── app.py
├── README.md
├── requirements.txt
├── .env
├── .env.example
├── chroma_db/
└── core/
    ├── __init__.py
    ├── config.py
    ├── loaders.py
    ├── vectorstore.py
    └── generator.py