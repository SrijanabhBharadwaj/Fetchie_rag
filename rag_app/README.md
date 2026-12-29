# Fetchie — RAG Document Chat

Fetchie is a local-first document Q&A application. Streamlit handles the UI, ChromaDB persists embeddings on disk, `sentence-transformers` creates local embeddings, BM25 finds lexical matches, and Gemini drafts a grounded answer from retrieved chunks.

## Which app to run

The repository has two separate Python application copies:

```text
RAG/
├── app.py, core/                 # older root-level copy; separate database/config
├── README.md                     # repository landing page
└── rag_app/                      # active, documented application
    ├── app.py
    ├── core/
    ├── eval/
    ├── requirements.txt
    └── chroma_db/                # local, ignored Chroma persistence
```

Use `rag_app/` for the walkthrough below. Do not start the root `app.py` when you intend to use the active app's database. The root copy is retained and has not been merged with or removed in this guide.

## Requirements and first setup

- Windows PowerShell
- Python 3.13 (the dependency pins in `requirements.txt` are the project environment)
- A Gemini API key for answer generation and full evaluation; retrieval-only evaluation does not need it

From a fresh checkout:

```powershell
Set-Location "C:\Users\USER\Desktop\RAG\rag_app"
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
notepad .env
```

Set `GEMINI_API_KEY=your_key_here` in `.env`. Keep the real key local; `.env` is ignored by Git. Do not paste the key into source, documentation, screenshots, or benchmark data.

Start the app:

```powershell
Set-Location "C:\Users\USER\Desktop\RAG\rag_app"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open <http://127.0.0.1:8501>. The first embedding-model use may download model artifacts. Document parsing, embedding, ChromaDB storage, and retrieval run locally.

## Architecture and end-to-end flow

1. **Upload and parse.** `rag_app/app.py` offers PDF, DOCX, TXT, Markdown, CSV, XLSX, and XLS uploads. `core/loaders.py` extracts PDF text (not OCR), Word paragraphs/tables, plain text, or spreadsheet cells. Empty, unsupported, encrypted, and failed-to-parse uploads produce a user-visible warning.
2. **Spreadsheet preparation.** CSV and Excel sheets are converted to a rollup containing row/column and numeric summaries, plus row-oriented text for exact values such as SKUs and stock. The loader joins this prepared text before indexing. The persisted metadata is `source`, `chunk_id`, `file_hash`, and `doc_type`; sheet/row details from intermediate preparation are not persisted as separate metadata fields.
3. **Chunk and embed locally.** `core/vectorstore.py` normalizes whitespace and splits text into 800-character chunks with 150 characters of overlap. `all-MiniLM-L6-v2` embeds each chunk locally. Chunk IDs are deterministic from the parsed document text, and ChromaDB receives the chunk text, embedding, and metadata.
4. **Persist.** ChromaDB's `PersistentClient` stores the active collection `internship_docs` in `rag_app/chroma_db/`. This path is independent of the root app's database. The client uses Chroma's default tenant/database and `get_or_create_collection`; the app supplies embeddings explicitly.
5. **Retrieve.** For a question, Fetchie computes a local query embedding, requests vector candidates, and scores the indexed text with BM25. Reciprocal Rank Fusion combines the two ranked lists:

   `vector_weight / (60 + vector_rank) + (1 - vector_weight) / (60 + BM25_rank)`

   The sidebar's **Vector weight** sets `vector_weight`; the remainder goes to BM25. `top_k` controls how many final chunks are sent forward. A larger value can improve coverage but gives generation more context. The app defaults to `top_k=6` and vector weight `0.5`; the evaluation compares `top_k=5` and `3`. Weight `0` or `1` zeroes one side's RRF contribution, but the current implementation still computes both candidate rankings.
6. **Filter and answer.** The **File** filter applies a source-name filter. The **Type** filter applies a filename-derived `doc_type` (`catalog`, `returns_sop`, `size_guide`, or `general`). Retrieved text is passed to Gemini with instructions to answer from the supplied context and identify sources. The UI displays the answer and source snippets. Earlier messages remain visible in Streamlit, but the current generator call receives the current question and retrieved chunks, not conversation history.

`query_chunks()` reads the full document set for BM25 on each request; this simple implementation is appropriate for a small local collection, not a claim of large-corpus throughput. PDFs with scanned pages need OCR before upload; OCR is not included.

## Privacy, secrets, and Gemini quota

- Raw uploaded files, parsed text, embeddings, and retrieval are local to the machine and the active `rag_app/chroma_db/`.
- In normal chat and the **full evaluation**, retrieved chunk text is sent to Gemini. The full evaluator also sends each query, reference answer, generated answer, and evidence to Gemini for judging. Do not use those paths with private documents unless that external processing is approved.
- `eval/run_eval.py --retrieval-only` performs local Chroma retrieval and computes `Hit@k`/MRR. It does not read the API key, create a Gemini client, generate an answer, judge an answer, or sleep between rows. It still writes/replaces `eval/results.csv`.
- The benchmark fixtures `eval/sample_docs/dummy_catalog.csv` and `eval/sample_docs/dummy_policy.md` are synthetic. Verify that only these source names are indexed before running the full Gemini evaluation.
- Full evaluation makes generation and judging calls and sleeps 9 seconds after each query/config row to reduce free-tier rate-limit pressure. Rate limits or other API errors are recorded per row; pacing cannot guarantee zero errors. The full run replaces `eval/results.csv`.
- Local `.env`, `.venv`, bytecode caches, Chroma stores, and Chroma backup directories are ignored. Keep backups private too.

## Reproducible synthetic benchmark

Run these commands from PowerShell. **Back up the active database before replacing its collection.** The indexing block below reads only the two synthetic files, clears the active collection, and indexes only those files. It does not read files elsewhere in the repository.

### 1. Back up the current Chroma store

```powershell
Set-Location "C:\Users\USER\Desktop\RAG\rag_app"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backupPath = ".\chroma_db_backup_$stamp"
Copy-Item -LiteralPath .\chroma_db -Destination $backupPath -Recurse
Write-Output "Backup created at $backupPath"
```

### 2. Replace the active collection with the synthetic fixtures

Run only after checking that the backup command succeeded:

```powershell
@'
from pathlib import Path

import pandas as pd

from core.loaders import build_sheet_chunks, classify_doc_type
from core.vectorstore import clear_collection, get_collection, list_sources, upsert_chunks

sample_dir = Path("eval/sample_docs")
catalog_path = sample_dir / "dummy_catalog.csv"
policy_path = sample_dir / "dummy_policy.md"

catalog_df = pd.read_csv(catalog_path)
catalog_text = "\n\n".join(
    text for text, _metadata in build_sheet_chunks(catalog_df, catalog_path.name, "CSV")
)
policy_text = policy_path.read_text(encoding="utf-8").strip()
if not catalog_text or not policy_text:
    raise ValueError("Both synthetic sample documents must contain readable text.")

get_collection()
clear_collection()
for filename, text in (
    (catalog_path.name, catalog_text),
    (policy_path.name, policy_text),
):
    count = upsert_chunks(filename, text, classify_doc_type(filename))
    print(f"{filename}: indexed {count} chunks")

print("Indexed sources:", list_sources())
'@ | .\.venv\Scripts\python.exe -B -
```

This is intentionally destructive to the active collection, which is why the backup comes first. The backup directory is not used as the active Chroma path.

Verify source names before any Gemini request:

```powershell
@'
from core.vectorstore import get_collection, list_sources

expected = {"dummy_catalog.csv", "dummy_policy.md"}
actual = set(list_sources(get_collection()))
print("Sources:", sorted(actual))
if actual != expected:
    raise SystemExit("Refusing to proceed: active collection is not synthetic-only.")
'@ | .\.venv\Scripts\python.exe -B -
```

### 3. Run retrieval-only locally

```powershell
.\.venv\Scripts\python.exe eval\run_eval.py --retrieval-only
```

This compares vector-only, BM25-only, Hybrid RRF at `top_k=5`, and Hybrid RRF at `top_k=3`. It writes 24 rows for the six cases and four configs. Faithfulness and correctness are blank/`n/a` in this mode.

### 4. Run full Gemini judging (optional)

Only after verifying the indexed source list above and confirming that Gemini processing is acceptable and quota is available:

```powershell
.\.venv\Scripts\python.exe eval\run_eval.py
```

This uses the local `.env` API key, generates an answer and requests a JSON judge score for each row, and replaces `eval/results.csv`. The six-case suite has two answerable exact matches, two answerable conceptual questions, and two out-of-scope questions. Since the latter have an empty `expected_source` and keyword list, the current retrieval metric intentionally counts them as misses; interpret `Hit@k` over all six cases and separately note answerable-query behavior.

## Current PPO benchmark

The following is aggregated from the current `eval/results.csv` (24 judged rows, not retrieval-only rows). Latency is recorded for retrieval plus answer generation and is captured before the separate judge request; it excludes the 9-second pacing sleep.

| Config | N | Errors | Latency (s) | Hit@k | MRR | Faithfulness | Answer correctness |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector only (`top_k=5`) | 6 | 0 | 3.13 | 0.67 | 0.67 | 5.00 | 5.00 |
| BM25 only (`top_k=5`) | 6 | 0 | 3.74 | 0.67 | 0.58 | 5.00 | 5.00 |
| Hybrid RRF (`top_k=5`) | 6 | 0 | 2.65 | 0.67 | 0.58 | 5.00 | 5.00 |
| Hybrid RRF (`top_k=3`) | 6 | 0 | 3.32 | 0.67 | 0.58 | 5.00 | 5.00 |

`Hit@k=0.67` is four hits out of six because both unanswerable cases have no expected source or keywords and are scored as misses. All four answerable cases had a retrieval hit for each config. MRR includes those two zero-score unanswerable cases: vector-only put all four answerable matches at rank 1; the other configs had lower answerable-query reciprocal-rank averages. These are results from a small synthetic six-query fixture, not a general quality or performance guarantee. Run the benchmark again after changing the corpus, test set, model, or code.

### PPO interview talking points

- “I built a local-first RAG pipeline: files are parsed and embedded locally, then stored persistently in ChromaDB.”
- “I combine semantic vector retrieval with BM25 lexical retrieval using weighted Reciprocal Rank Fusion, and expose retrieval depth and vector weight in the UI.”
- “I attach source and document-type metadata, filter retrieval by file/type, and show retrieved snippets beside the grounded Gemini answer.”
- “I compare four retrieval settings with a small synthetic dataset using Hit@k and MRR, then separately use Gemini to score faithfulness and answer correctness. I call out that six queries are a smoke benchmark, not statistical proof.”
- “I keep a local-only retrieval evaluation path so ranking experiments do not send document chunks to Gemini.”

## Code and configuration hygiene notes

- `core/config.py` resolves `.env` and `chroma_db/` relative to the active `rag_app/` folder. `get_collection()` uses a persistent Chroma client and creates the named collection if absent; embeddings are supplied explicitly. No explicit tenant/database is configured, so Chroma defaults apply.
- Spreadsheet rollup/row metadata is converted to text before `upsert_chunks()`. Final stored metadata includes `source`, `doc_type`, `chunk_id`, and `file_hash`; spreadsheet sheet/row labels are present in text, not separate persisted metadata.
- Parsing failures and empty/unsupported uploads are returned as warnings. Missing Gemini configuration produces a user-facing response. Gemini generation errors are surfaced in the response and evaluation rows. Chroma initialization failures surface rather than being silently converted to an empty result.
- `clear_collection()` deletes and recreates the active collection; it does not catch deletion errors. The indexing recipe calls `get_collection()` first so the collection exists before clearing it.
- Chunk IDs are derived from parsed text, not filename. Identical parsed content uploaded under different names can collide, and re-uploading edited content does not explicitly remove older content-hash IDs. Keep this limitation in mind when replacing documents; it was not changed as part of this documentation pass.
- The app’s effective UI defaults are `top_k=6` and vector weight `0.5`; lower-level function defaults differ (`5` and `0.65`) but are overridden by the UI and evaluation calls.
- `rag_app/.gitignore` excludes `.env`, `.venv`, Python caches, Chroma stores, and Chroma backup directories. Do not add local databases, backups, employee files, or credentials to Git.

## Troubleshooting

**Missing key:** confirm `GEMINI_API_KEY` is set in `rag_app/.env`. Retrieval-only evaluation does not need it.

**Port unavailable:** add `--server.port=8502` to the Streamlit command and open <http://127.0.0.1:8502>.

**Chroma or embedding initialization fails:** use the active `.venv` interpreter and check dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Do not delete or replace a local Chroma store as a troubleshooting shortcut; back it up first.
