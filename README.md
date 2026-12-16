# GabayCarta — Streamlit RAG Web App (Qwen3 + BGE-M3 + FAISS)

Streamlit web interface for the **GabayCarta** RAG pipeline defined in `gabaycarta_qwen_llm_REVISED_patched_v3.ipynb`.

## Features
- **Exact notebook RAG pipeline**:
  - PDF extraction with `pymupdf` (`TOP_MARGIN = 0.0`, `BOTTOM_MARGIN = 0.825`), optional `pytesseract` OCR fallback (`dpi=300`), repeated header/footer removal, and word-based overlapping chunking (`250` words / `50` overlap).
  - Multilingual vector search via `BAAI/bge-m3` + `faiss.IndexFlatIP` (supports English, Filipino, and Taglish).
  - Grounded generation via `Qwen/Qwen3-4B-Instruct-2507` (`enable_thinking=False`, optional 4-bit NF4 quantization via `bitsandbytes`, `AutoModelForImageTextToText` fallback), retrieval score threshold (`min_score = 0.40`), inline `[document, p. X]` citations, and token streaming with TTFT and throughput metrics.
  - JSONL interaction logging (`logs/chat_log.jsonl`).
- **Built-in UI tools**:
  - Upload PDFs and build/rebuild the FAISS index from the sidebar.
  - Reuse an existing `faiss.index` + `chunks.pkl` (auto-detects `/content/drive/MyDrive/chatbot` when running in Google Colab).
  - View indexed documents, chunk counts, retrieved source excerpts with similarity scores, and interaction logs.
  - Inspect notebook evaluation exports (`scorecard.csv`, `headline_metrics.png`, `unanswerable_scores.png`, `per_query_scores.csv`, `unanswerable_results.csv`) in the **Evaluation** view.

## Running Locally (GPU / CPU)

```bash
pip install -r requirements-local.txt
streamlit run app.py
```

## Deploying to Streamlit Community Cloud (with GitHub)

1. Copy your pre-built `faiss.index` and `chunks.pkl` into `data/index/` (and optionally `evaluation/` into `data/evaluation/`).
2. Push this folder to GitHub (`requirements.txt` installs lightweight cloud dependencies and `packages.txt` installs `tesseract-ocr`).
3. On [share.streamlit.io](https://share.streamlit.io), deploy `app.py` and add `HF_TOKEN = "hf_..."` in **App settings → Secrets**.
4. In the app sidebar, select **Remote API (Streamlit Cloud / HF Router)** so `Qwen/Qwen3-4B-Instruct-2507` and `BAAI/bge-m3` run via Hugging Face Inference without exceeding Streamlit Cloud's RAM limit.

Place your PDFs in `data/pdfs/` (or upload them via the sidebar) and click **Build / Rebuild Index**. If you already built `faiss.index` and `chunks.pkl` in Google Colab, copy them into `data/index/` or set `Index Directory` in the sidebar.

> **Note on OCR & GPU:**
> - OCR for scanned PDF pages requires the Tesseract binary (`tesseract-ocr`) on your PATH. You can uncheck **OCR scanned pages** in the sidebar if your PDFs already have selectable text.
> - `Qwen/Qwen3-4B-Instruct-2507` runs in `fp16` on GPUs with >= 10 GB VRAM (e.g., Colab T4) and automatically defaults to 4-bit NF4 quantization on smaller CUDA GPUs (< 10 GB VRAM). CPU fallback is included, though generation will be slower.
> - Override defaults via `GABAYCARTA_BASE_DIR`, `GABAYCARTA_PDF_DIR`, `GABAYCARTA_INDEX_DIR`, `GABAYCARTA_LOG_DIR`, `GABAYCARTA_EVAL_DIR`, `GABAYCARTA_MODEL_ID`, or `GABAYCARTA_EMBEDDER_ID`.

## Running in Google Colab (Free T4 GPU)

If you want to launch this Streamlit app directly from Colab using your existing Google Drive files (`/content/drive/MyDrive/chatbot`):

```python
!pip install -q streamlit transformers accelerate bitsandbytes sentence-transformers faiss-cpu pymupdf pytesseract
!apt-get -qq install -y tesseract-ocr
```

Then upload this folder to Colab (or Drive) and expose port `8501` using a tunnel such as `cloudflared` or `localtunnel`:

```bash
streamlit run app.py --server.port 8501 &
npx localtunnel --port 8501
```
