import io
from pathlib import Path
import pandas as pd
from pypdf import PdfReader
from docx import Document
from core.config import SUPPORTED_EXTENSIONS


def load_uploaded_file(uploaded_file) -> tuple[str, str | None]:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return "", f"Unsupported file type ({suffix or 'none'})."

    raw = uploaded_file.getvalue()
    if not raw:
        return "", "File is empty."

    try:
        if suffix in {".txt", ".md"}:
            text = raw.decode("utf-8", errors="replace").strip()
            return (text, None) if text else ("", "No readable text found.")

        if suffix == ".pdf":
            reader = PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception:
                    return "", "PDF is encrypted or password-protected."
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            text = "\n\n".join(p for p in pages if p)
            return (text, None) if text else ("", "No extractable text (may be scanned).")

        if suffix == ".docx":
            doc = Document(io.BytesIO(raw))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            text = "\n".join(parts)
            return (text, None) if text else ("", "Word document has no text.")

        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(raw))
            return _dataframe_to_text("CSV", df), None

        if suffix in {".xlsx", ".xls"}:
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
            parts = [_dataframe_to_text(f"Sheet: {name}", df) for name, df in sheets.items()]
            text = "\n\n".join(p for p in parts if p.strip())
            return (text, None) if text else ("", "Spreadsheet has no rows.")

    except Exception as exc:
        return "", f"Failed to parse file: {exc}"

    return "", "Unsupported file."


def _dataframe_to_text(label: str, df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    lines = [f"[{label}] Columns: {', '.join(str(c) for c in df.columns)}"]
    for idx, row in df.iterrows():
        pairs = [f"{col}={val}" for col, val in row.items() if pd.notna(val)]
        if pairs:
            lines.append(f"Row {idx + 1}: " + "; ".join(pairs))
    return "\n".join(lines)

import pandas as pd


def classify_doc_type(filename: str) -> str:
    name = filename.lower()
    if any(k in name for k in ("catalog", "sku", "inventory", "product", "merch")):
        return "catalog"
    if any(k in name for k in ("size", "chart", "fit", "measurement")):
        return "size_guide"
    if any(k in name for k in ("return", "refund", "exchange", "sop", "policy", "shipping")):
        return "returns_sop"
    return "general"


def build_sheet_chunks(df: pd.DataFrame, filename: str, sheet_name: str) -> list[tuple[str, dict]]:
    doc_type = classify_doc_type(filename)
    chunks: list[tuple[str, dict]] = []

    # 1. Rollup chunk for hybrid/overview questions
    summary_parts = [
        f"[{filename} | {sheet_name}] {len(df)} rows, columns: {', '.join(map(str, df.columns))}."
    ]
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if not s.empty:
            summary_parts.append(f"{col}: min={s.min():,.0f}, avg={s.mean():,.2f}, max={s.max():,.0f}, sum={s.sum():,.0f}.")
    chunks.append((
        " ".join(summary_parts),
        {"source": filename, "sheet": sheet_name, "doc_type": doc_type, "chunk_kind": "rollup"},
    ))

    # 2. Row chunks so exact SKUs, prices, and stock states survive BM25
    for idx, row in df.iterrows():
        pairs = [f"{col}: {val}" for col, val in row.items() if pd.notna(val) and str(val).strip() != ""]
        if not pairs:
            continue
        sku = str(row.get("SKU") or row.get("sku") or "")
        chunks.append((
            " | ".join(pairs),
            {"source": filename, "sheet": sheet_name, "doc_type": doc_type, "chunk_kind": "row", "row_index": int(idx), "sku": sku},
        ))

    return chunks