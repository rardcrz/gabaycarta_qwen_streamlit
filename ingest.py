"""PDF ingestion, cleaning, OCR fallback, chunking, and FAISS index builder."""

from collections import Counter
from pathlib import Path
import pickle
import re
import unicodedata
from typing import TYPE_CHECKING, Any, Callable, Optional

import faiss
import numpy as np
import pymupdf

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from config import (
    BOTTOM_MARGIN,
    CHUNK_WORDS,
    EDGE_LINES,
    EMBEDDER_MAX_SEQ_LENGTH,
    HF_MIN_SHARE,
    MIN_CHUNK_WORDS,
    OCR_MIN_CHARS,
    OVERLAP_WORDS,
    TOP_MARGIN,
)


def _norm_line(s: str) -> str:
    return re.sub(r"\d+", "#", s.strip().lower())


def _strip_edges(text: str, pats: set[str]) -> str:
    lines = text.splitlines()
    idx = [i for i, line in enumerate(lines) if line.strip()]
    edge = set(idx[:EDGE_LINES] + idx[-EDGE_LINES:])
    keep = [
        line
        for i, line in enumerate(lines)
        if not (i in edge and len(line) <= 120 and _norm_line(line) in pats)
    ]
    return "\n".join(keep)


def _clean_page_text(text: str, pats: set[str], vocab: Counter) -> str:
    def fix_hyphen(match: re.Match) -> str:
        a, b = match.group(1), match.group(2)
        return a + b if vocab[(a + b).lower()] >= 1 else f"{a}-{b}"

    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u00ad", "")
    t = re.sub(r"[\u200b-\u200d\ufeff]", "", t)
    t = _strip_edges(t, pats)
    t = re.sub(r"([A-Za-z]+)-[ \t]*\n[ \t]*([a-z]+)", fix_hyphen, t)
    t = re.sub(r"(?:\s?\.){4,}", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def _clean_for_chunking(text: str) -> str:
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def extract_and_chunk_pdfs(
    pdf_dir: Path,
    enable_ocr: bool = True,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[list[dict], dict]:
    """Extract, OCR (when needed), clean, and chunk all PDFs in pdf_dir."""
    pdf_dir = Path(pdf_dir)
    pdf_files = sorted(
        f for f in pdf_dir.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"
    )
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    pages: list[dict] = []
    total_files = len(pdf_files)

    for idx, pdf_path in enumerate(pdf_files, start=1):
        if progress_cb:
            progress_cb(
                f"Extracting text from {pdf_path.name} ({idx}/{total_files})...",
                0.05 + 0.25 * (idx / total_files),
            )
        with pymupdf.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                h = page.rect.height
                blocks = page.get_text("blocks", sort=True)
                text = "\n".join(
                    b[4]
                    for b in blocks
                    if b[6] == 0 and TOP_MARGIN * h < b[1] < BOTTOM_MARGIN * h
                ).strip()
                pages.append({"doc": pdf_path.name, "page": page_num, "text": text})

    ocr_count = 0
    if enable_ocr:
        low_text_pages = [p for p in pages if len(p["text"]) < OCR_MIN_CHARS]
        if low_text_pages:
            try:
                import pytesseract
                from PIL import Image
            except ImportError as exc:
                raise RuntimeError(
                    "OCR requested for scanned pages, but pytesseract/Pillow is not installed."
                ) from exc

            open_pdfs: dict[str, pymupdf.Document] = {}
            try:
                for idx, p in enumerate(low_text_pages, start=1):
                    if progress_cb:
                        progress_cb(
                            f"Running OCR on scanned page {idx}/{len(low_text_pages)} ({p['doc']} p.{p['page']})...",
                            0.30 + 0.20 * (idx / len(low_text_pages)),
                        )
                    doc_name = p["doc"]
                    if doc_name not in open_pdfs:
                        open_pdfs[doc_name] = pymupdf.open(pdf_dir / doc_name)
                    page = open_pdfs[doc_name][p["page"] - 1]
                    pix = page.get_pixmap(dpi=300)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
                    p["text"] = pytesseract.image_to_string(
                        img, lang="eng", config="--psm 6"
                    ).strip()
                    ocr_count += 1
            finally:
                for doc in open_pdfs.values():
                    doc.close()

    if progress_cb:
        progress_cb("Cleaning headers, footers, and formatting...", 0.55)

    for p in pages:
        p["raw"] = p["text"]

    vocab = Counter(w for p in pages for w in re.findall(r"[a-z]+", p["raw"].lower()))

    patterns: dict[str, set[str]] = {}
    for doc_name in sorted({p["doc"] for p in pages}):
        doc_pages = [p for p in pages if p["doc"] == doc_name]
        if len(doc_pages) < 5:
            patterns[doc_name] = set()
            continue
        counts: Counter = Counter()
        for p in doc_pages:
            lines = [line for line in p["raw"].splitlines() if line.strip()]
            edge = lines[:EDGE_LINES] + lines[-EDGE_LINES:]
            counts.update({_norm_line(line) for line in edge if len(line) <= 120})
        patterns[doc_name] = {
            line for line, n in counts.items() if n >= HF_MIN_SHARE * len(doc_pages)
        }

    for p in pages:
        p["text"] = _clean_page_text(p["raw"], patterns[p["doc"]], vocab)

    if progress_cb:
        progress_cb("Chunking pages...", 0.65)

    chunks: list[dict] = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for p in pages:
        words = _clean_for_chunking(p["text"]).split()
        if not words:
            continue
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + CHUNK_WORDS])
            if len(piece.split()) < MIN_CHUNK_WORDS:
                continue
            chunks.append({"doc": p["doc"], "page": p["page"], "text": piece})

    stats = {
        "pdf_count": len(pdf_files),
        "page_count": len(pages),
        "ocr_pages": ocr_count,
        "chunk_count": len(chunks),
        "docs": [f.name for f in pdf_files],
    }
    return chunks, stats


def build_and_save_index(
    pdf_dir: Path,
    index_dir: Path,
    embedder: Any,
    enable_ocr: bool = True,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[faiss.Index, list[dict], dict]:
    """Build FAISS IndexFlatIP from PDFs and persist faiss.index + chunks.pkl."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks, stats = extract_and_chunk_pdfs(
        pdf_dir=pdf_dir,
        enable_ocr=enable_ocr,
        progress_cb=progress_cb,
    )
    if not chunks:
        raise ValueError("No text chunks were produced from the PDFs.")

    if progress_cb:
        progress_cb(f"Embedding {len(chunks)} chunks...", 0.75)

    embedder.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
    texts = [c["text"] for c in chunks]
    emb = embedder.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb = np.asarray(emb, dtype="float32")

    if progress_cb:
        progress_cb("Writing FAISS index and chunks...", 0.92)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    if progress_cb:
        progress_cb("Index build complete.", 1.0)

    return index, chunks, stats


def rebuild_index_from_chunks(
    index_dir: Path,
    embedder: Any,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[faiss.Index, list[dict]]:
    """Re-embed existing chunks.pkl and overwrite faiss.index without re-parsing PDFs."""
    index_dir = Path(index_dir)
    chunks_path = index_dir / "chunks.pkl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing {chunks_path}. Build index from PDFs first.")

    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    if not chunks:
        raise ValueError("chunks.pkl is empty.")

    if progress_cb:
        progress_cb(f"Re-embedding {len(chunks)} existing chunks...", 0.25)

    embedder.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
    texts = [c["text"] for c in chunks]
    emb = embedder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    emb = np.asarray(emb, dtype="float32")

    if progress_cb:
        progress_cb("Saving updated FAISS index...", 0.85)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(index_dir / "faiss.index"))

    if progress_cb:
        progress_cb("Index re-embedding complete.", 1.0)

    return index, chunks


def load_saved_index(index_dir: Path) -> tuple[faiss.Index, list[dict]]:
    """Load persisted faiss.index and chunks.pkl from index_dir."""
    index_dir = Path(index_dir)
    index_path = index_dir / "faiss.index"
    chunks_path = index_dir / "chunks.pkl"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"Missing index files in {index_dir}. Expected faiss.index and chunks.pkl."
        )

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks
