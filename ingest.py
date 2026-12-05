"""
ingest.py  -  Punjab Livestock Rehnuma (RAG knowledge base builder)

Reads every PDF and Word (.docx) file in a folder, cleans the text,
splits it into chunks, creates embeddings and saves a FAISS index.

Run (Google Colab or your PC):
    python ingest.py --data_dir Data --index_dir faiss_index

Output folder (faiss_index/):
    index.faiss   -> vector index (cosine similarity)
    chunks.json   -> text + source file + page for every vector
    config.json   -> embedding model + settings (app.py reads this)
"""

import os
import re
import json
import hashlib
import argparse

import numpy as np
import faiss
from pypdf import PdfReader
from docx import Document
from fastembed import TextEmbedding

# ---------------- Default settings ----------------
DATA_DIR = "Data"
INDEX_DIR = "faiss_index"
CHUNK_SIZE = 500          # characters per chunk (model reads ~128 tokens)
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
# Multilingual model: Urdu questions can find English text and vice versa
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 64


# ---------------- 1. Read documents ----------------
def looks_garbled(text: str) -> bool:
    """
    Some Urdu PDFs use fonts without a proper Unicode map. Text extracted
    from them turns into random symbols (e.g. 'ᣜ ᘮ ᗷ'). Such text is useless
    for search, so we detect and skip it.
    """
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return True
    bad = sum(
        1 for c in letters
        if 0x1400 <= ord(c) <= 0x1AFF      # unrelated scripts used by broken fonts
        or 0xE000 <= ord(c) <= 0xF8FF      # private-use area
    )
    return bad / len(letters) > 0.02


def read_pdf(path):
    """Returns list of (page_number, text)."""
    pages = []
    reader = PdfReader(path)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            print(f"  [skip] encrypted PDF: {path}")
            return pages
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def read_docx(path):
    """Returns [(None, text)] - Word files have no fixed pages."""
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:                       # include table text too
        for row in table.rows:
            cells = []
            for c in row.cells:
                t = c.text.strip()
                if t and t not in cells:           # merged cells repeat text
                    cells.append(t)
            if cells:
                parts.append(" | ".join(cells))
    return [(None, "\n".join(parts))] if parts else []


def load_documents(data_dir):
    """Walks the folder (and sub-folders) and reads every supported file."""
    docs = []
    for root, _, files in os.walk(data_dir):
        for name in sorted(files):
            if name.startswith(("~$", "._")) or name.lower() in ("requirements.txt", "readme.md"):
                continue
            path = os.path.join(root, name)
            ext = os.path.splitext(name)[1].lower()
            try:
                if ext == ".pdf":
                    pages = read_pdf(path)
                elif ext == ".docx":
                    pages = read_docx(path)
                elif ext in (".txt", ".md"):
                    with open(path, encoding="utf-8", errors="ignore") as f:
                        pages = [(None, f.read())]
                elif ext == ".doc":
                    print(f"  [skip] old .doc format - save it as .docx: {name}")
                    continue
                else:
                    continue
            except Exception as e:
                print(f"  [error] could not read {name}: {e}")
                continue

            rel = os.path.relpath(path, data_dir)
            good, garbled = 0, 0
            for page_no, text in pages:
                if looks_garbled(text):
                    garbled += 1
                    continue
                docs.append({"source": rel, "page": page_no, "text": text})
                good += 1

            msg = f"  [ok] {rel}: {good} page(s) used"
            if garbled:
                msg += f", {garbled} page(s) SKIPPED (unreadable text, e.g. Urdu font problem)"
            if not good and not garbled:
                msg = f"  [warn] {rel}: no text found (scanned PDF?)"
            print(msg)
    return docs


# ---------------- 2. Split into chunks ----------------
def clean_text(text):
    text = text.replace("\x00", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # drop lines that simply repeat the line above (common in table PDFs)
    lines, prev = [], None
    for line in text.split("\n"):
        if line.strip() and line.strip() == prev:
            continue
        lines.append(line)
        prev = line.strip()
    return "\n".join(lines).strip()


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Cuts text into pieces of about `chunk_size` characters.
    Tries to end each piece at a paragraph / line / sentence / word boundary,
    and repeats `overlap` characters at the start of the next piece.
    """
    text = clean_text(text)
    chunks, start, n = [], 0, len(text)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            for sep in ["\n\n", "\n", "? ", ". ", "۔", " "]:
                pos = window.rfind(sep)
                if pos > chunk_size * 0.5:          # avoid tiny chunks
                    end = start + pos + len(sep)
                    break
        piece = text[start:end].strip()
        if len(piece) > 20:
            chunks.append(piece)
        if end >= n:
            break
        new_start = max(end - overlap, start + 1)
        while 0 < new_start < end and not text[new_start - 1].isspace():
            new_start += 1                          # start at a word boundary
        start = new_start
    return chunks


def make_chunks(docs, chunk_size, overlap):
    records, seen = [], set()
    duplicates = 0
    for d in docs:
        for piece in split_text(d["text"], chunk_size, overlap):
            key = hashlib.md5(re.sub(r"\s+", " ", piece.lower()).encode()).hexdigest()
            if key in seen:                         # same text in another file
                duplicates += 1
                continue
            seen.add(key)
            records.append({
                "id": len(records),
                "source": d["source"],
                "page": d["page"],
                "text": piece,
            })
    if duplicates:
        print(f"  removed {duplicates} duplicate chunk(s)")
    return records


# ---------------- 3. Embed and save FAISS index ----------------
def build_index(records, model_name, index_dir, batch_size=BATCH_SIZE):
    print(f"\nLoading embedding model: {model_name}  (first run downloads it)")
    model = TextEmbedding(model_name=model_name)

    texts = [r["text"] for r in records]
    print(f"Creating embeddings for {len(texts)} chunks...")
    vectors = np.array(list(model.embed(texts, batch_size=batch_size)), dtype="float32")
    faiss.normalize_L2(vectors)                    # unit length -> inner product = cosine

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    os.makedirs(index_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    with open(os.path.join(index_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model_name": model_name,
            "dimension": dim,
            "metric": "cosine (IndexFlatIP on normalized vectors)",
            "num_vectors": int(index.ntotal),
            "chunk_size": CHUNK_SIZE,
            "sources": sorted({r["source"] for r in records}),
        }, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Saved {index.ntotal} vectors (dim={dim}) to '{index_dir}/'")


# ---------------- Main ----------------
def main():
    global CHUNK_SIZE
    parser = argparse.ArgumentParser(description="Build FAISS index from PDF/DOCX files")
    parser.add_argument("--data_dir", default=DATA_DIR)
    parser.add_argument("--index_dir", default=INDEX_DIR)
    parser.add_argument("--chunk_size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk_overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()

    if args.chunk_overlap >= args.chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    CHUNK_SIZE = args.chunk_size

    print(f"Reading documents from '{args.data_dir}'...")
    docs = load_documents(args.data_dir)
    if not docs:
        raise SystemExit("No readable text found. Check the folder path and files.")

    records = make_chunks(docs, args.chunk_size, args.chunk_overlap)
    print(f"\n{len(docs)} pages/sections -> {len(records)} unique chunks")

    build_index(records, args.model, args.index_dir)


if __name__ == "__main__":
    main()
