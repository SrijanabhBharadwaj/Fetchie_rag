# RAG Document Chat

# Fetchie — RAG Document Chat

**Live Demo:** [https://app-ea405e9b726bad58.up.railway.app/](https://app-ea405e9b726bad58.up.railway.app/)

A Retrieval-Augmented Generation (RAG) chat app for asking grounded questions about PDFs, Word documents, text files, Markdown files, and spreadsheets.

A local Retrieval-Augmented Generation (RAG) chat app for asking grounded questions about PDFs, Word documents, text files, Markdown files, and spreadsheets.

The app uses:

- Streamlit for the chat interface
- `sentence-transformers` with `all-MiniLM-L6-v2` for embeddings
- ChromaDB for persistent local vector storage
- Google Gemini through the `google-genai` SDK
- Plain Python modules for file parsing and retrieval

## Project structure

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
```

## Requirements

- Windows
- Python 3.13
- A Google Gemini API key

## Installation

Open Windows PowerShell and run:

```powershell
Set-Location "C:\Users\USER\Desktop\RAG\rag_app"
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configure Gemini

Create or update the local environment file:

```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
notepad .env
```

Set your key in `.env`:

```dotenv
GEMINI_API_KEY=your_key_here
```

Do not commit `.env` or share your API key.

## Run the app

From the project directory:

```powershell
Set-Location "C:\Users\USER\Desktop\RAG\rag_app"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```


Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if Streamlit does not open it automatically.



## Using the app

1. Use the sidebar uploader to select one or more documents.
2. Choose **Add to Knowledge Base**.
3. Review indexed files and chunk counts in the sidebar.
4. Adjust **Chunks per answer** to control retrieval depth.
5. Adjust **Vector search weight** to balance semantic vector search and exact BM25 keyword search.
6. Ask a question in the chat.

Supported file types:

- PDF: `.pdf`
- Word: `.docx`
- Text: `.txt`, `.md`
- CSV: `.csv`
- Excel: `.xlsx`, `.xls`

The app includes filename and chunk details under **Sources used** for each answer.

## Features

- Persistent local ChromaDB storage in `chroma_db/`
- Deterministic document chunk IDs
- Duplicate-safe upserts
- Encrypted, corrupted, unsupported, and empty file warnings
- CSV, XLSX, and XLS sheet and column information
- Grounded Gemini answers that avoid unsupported facts
- Hybrid retrieval using vector similarity and BM25 keyword search
- Adjustable vector/BM25 search balance
- New-chat and clear-knowledge-base controls

## Troubleshooting

### Missing API key

Confirm that `.env` contains:

```dotenv
GEMINI_API_KEY=your_actual_key
```

Then stop and restart Streamlit.

### Port 8501 is unavailable

Start Streamlit on another port:

```powershell
python -m streamlit run app.py --server.port=8502
```

Then open [http://127.0.0.1:8502](http://127.0.0.1:8502).

### ChromaDB initialization error

Stop the running Streamlit process, restart it, and confirm the app uses the project virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check
python -m streamlit run app.py
```

The knowledge base is stored locally. Restarting the app does not delete indexed documents unless **Clear All Data** is used.


# Fetchie — RAG Document Chat

**Live Demo:** [https://app-ea405e9b726bad58.up.railway.app/](https://app-ea405e9b726bad58.up.railway.app/)

A local Retrieval-Augmented Generation (RAG) chat application for asking grounded, cited questions across PDFs, Word documents, text/Markdown files, and spreadsheets.

## Tech Stack

- **Interface:** Streamlit
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Store:** ChromaDB (persistent local storage)
- **Hybrid Retrieval:** Dense vector search + BM25 (`rank-bm25`), combined with Reciprocal Rank Fusion (RRF)
- **LLM:** Google Gemini via the `google-genai` SDK
- **Document Parsing:** Modular Python loaders

## Features

- **Multi-format ingestion:** Supports `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.xlsx`, and `.xls` (including sheet and column metadata for spreadsheets).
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