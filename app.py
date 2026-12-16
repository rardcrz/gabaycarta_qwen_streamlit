"""GabayCarta Streamlit Web App — RAG Chatbot with Qwen3 and BGE-M3."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from config import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_ID,
    DEFAULT_CLOUD_EMBEDDER_ID,
    DEFAULT_EMBEDDER_ID,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MIN_SCORE,
    DEFAULT_MODEL_ID,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    EVAL_DIR as DEFAULT_EVAL_DIR,
    INDEX_DIR as DEFAULT_INDEX_DIR,
    LOG_DIR as DEFAULT_LOG_DIR,
    PDF_DIR as DEFAULT_PDF_DIR,
    SAMPLE_QUESTIONS,
)
from ingest import build_and_save_index, load_saved_index, rebuild_index_from_chunks
from rag_engine import (
    ask_rag,
    get_device,
    has_cuda,
    load_api_llm,
    load_embedder,
    load_qwen_model,
    stream_rag,
)

st.set_page_config(
    page_title="GabayCarta — Qwen RAG Assistant",
    page_icon="⚖️",
    layout="wide",
)


def _resolve_initial_dirs() -> tuple[str, str, str, str]:
    """Use Colab Drive paths automatically if present, else local data/ dirs."""
    colab_base = Path("/content/drive/MyDrive/chatbot")
    if colab_base.exists() and "GABAYCARTA_BASE_DIR" not in os.environ:
        return (
            str(colab_base / "pdfs"),
            str(colab_base / "index"),
            str(colab_base / "logs"),
            str(colab_base / "evaluation"),
        )
    return (
        str(DEFAULT_PDF_DIR),
        str(DEFAULT_INDEX_DIR),
        str(DEFAULT_LOG_DIR),
        str(DEFAULT_EVAL_DIR),
    )


def _default_use_4bit(cuda_available: bool) -> bool:
    """Use fp16 on >=10 GB GPUs (e.g. T4, matching notebook) and 4-bit on smaller GPUs."""
    if not cuda_available:
        return False
    try:
        import torch

        vram_bytes = torch.cuda.get_device_properties(0).total_memory
        return vram_bytes < 10 * 1024**3
    except Exception:
        return False


def _local_transformers_available() -> bool:
    """Return True if local torch/transformers/sentence-transformers are installed."""
    try:
        import sentence_transformers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except Exception:
        return False


def _fastembed_available() -> bool:
    """Return True if fastembed (lightweight ONNX embedder) is installed."""
    try:
        import fastembed  # noqa: F401

        return True
    except Exception:
        return False


def _get_default_api_token() -> str:
    """Read Groq / OpenRouter / OpenAI / HF API key from env or Streamlit secrets."""
    for key in (
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "GABAYCARTA_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
    ):
        val = os.environ.get(key)
        if val:
            return val
        try:
            if key in st.secrets:
                return str(st.secrets[key])
        except Exception:
            pass
    return ""


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(embedder_id: str, embed_backend: str, api_key: str):
    return load_embedder(embedder_id, backend=embed_backend, api_key=api_key)


@st.cache_resource(show_spinner="Loading Qwen model (this may take a moment)...")
def get_llm(
    model_id: str,
    backend: str,
    use_4bit: bool,
    api_base_url: str,
    api_key: str,
):
    if backend == "api":
        return load_api_llm(model_id, api_base_url=api_base_url, api_key=api_key)
    return load_qwen_model(model_id, use_4bit=use_4bit)


@st.cache_resource(show_spinner="Loading FAISS vector index...")
def get_vector_store(index_dir_str: str, index_mtime: float):
    # index_mtime invalidates cache automatically when index files are rebuilt
    _ = index_mtime
    return load_saved_index(Path(index_dir_str))


def _get_index_mtime(index_dir: Path) -> float:
    index_file = index_dir / "faiss.index"
    chunks_file = index_dir / "chunks.pkl"
    if index_file.exists() and chunks_file.exists():
        return max(index_file.stat().st_mtime, chunks_file.stat().st_mtime)
    return 0.0


def _render_sources(result: dict) -> None:
    hits = result.get("hits") or []
    best_score = hits[0][1] if hits else None
    meta_parts = [f"status: `{result.get('status', 'ok')}`"]
    if best_score is not None:
        meta_parts.append(f"best score: `{best_score:.3f}`")
    meta_parts.append(f"retrieval: `{result.get('retrieval_s', 0.0):.2f}s`")
    meta_parts.append(f"generation: `{result.get('generation_s', 0.0):.2f}s`")
    if result.get("ttft_s") is not None:
        meta_parts.append(f"TTFT: `{result['ttft_s']:.2f}s`")
    if result.get("tok_per_s") is not None:
        meta_parts.append(f"speed: `{result['tok_per_s']:.1f} tok/s`")
    if result.get("total_tokens") is not None:
        meta_parts.append(f"tokens: `{result['total_tokens']}`")

    with st.expander(f"Sources & Metrics ({len(hits)} chunks)", expanded=False):
        st.caption(" · ".join(meta_parts))
        if not hits:
            st.write("No chunks retrieved.")
            return
        for idx, (chunk, score) in enumerate(hits, start=1):
            st.markdown(
                f"**[{idx}] {chunk['doc']} — p. {chunk['page']}** (`score={score:.3f}`)"
            )
            preview = chunk["text"][:450] + ("..." if len(chunk["text"]) > 450 else "")
            st.caption(preview)


def _render_chat_view(
    pdf_dir: Path,
    index_dir: Path,
    log_path: Path,
    model_id: str,
    embedder_id: str,
    embed_backend: str,
    backend: str,
    use_4bit: bool,
    api_base_url: str,
    api_key: str,
    top_k: int,
    min_score: float,
    max_new_tokens: int,
    temperature: float,
    use_streaming: bool,
) -> None:
    st.title("⚖️ GabayCarta")
    st.caption(
        "Philippine Women's Rights & Gender Laws RAG Chatbot · Powered by Qwen & BGE-M3"
    )
    st.info(
        "**Disclaimer:** This assistant answers strictly from the indexed legal documents "
        "and primers. It provides general information only, not legal advice. "
        "You may ask in **English**, **Filipino**, or **Taglish**."
    )

    index_mtime = _get_index_mtime(index_dir)
    if index_mtime == 0.0:
        st.warning(
            f"No vector index found in `{index_dir}`. Upload PDFs in the sidebar and click "
            "**Build / Rebuild Index** (or point Index Directory to your existing `faiss.index` folder)."
        )
        return

    try:
        cached_idx, _ = get_vector_store(str(index_dir), index_mtime)
        if embed_backend == "fastembed" and "e5-small" in embedder_id and cached_idx.d != 384:
            st.warning(
                f"The saved FAISS index has dimension `{cached_idx.d}` (likely BGE-M3), "
                f"but `{embedder_id}` outputs `384`-dim vectors. Click below once to re-embed "
                "your existing 2,344 chunks for the free FastEmbed model."
            )
            if st.button("Re-embed Existing Chunks Now", type="primary"):
                with st.spinner("Re-embedding existing chunks for FastEmbed..."):
                    emb = get_embedder(embedder_id, embed_backend, api_key)
                    rebuild_index_from_chunks(index_dir=index_dir, embedder=emb)
                    get_vector_store.clear()
                st.success("Index updated! You can chat now.")
                st.rerun()
            return
    except Exception:
        pass

    if not st.session_state.messages:
        st.markdown("##### Try a sample question")
        cols = st.columns(2)
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if cols[i % 2].button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_sources(msg["meta"])

    prompt_input = st.chat_input("Ask a question in English, Filipino, or Taglish...")
    question = st.session_state.pop("pending_question", None) or prompt_input
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            embedder = get_embedder(embedder_id, embed_backend, api_key)
            index, chunks = get_vector_store(str(index_dir), index_mtime)
            tokenizer, model = get_llm(
                model_id, backend, use_4bit, api_base_url, api_key
            )
        except Exception as exc:
            err_msg = f"Failed to load model or index: `{exc}`"
            st.error(err_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": err_msg, "meta": None}
            )
            return

        if use_streaming:
            placeholder = st.empty()
            accumulated = ""
            final_result = None
            for token_piece, done_result in stream_rag(
                question=question,
                embedder=embedder,
                index=index,
                chunks=chunks,
                tokenizer=tokenizer,
                model=model,
                log_path=log_path,
                k=top_k,
                max_new_tokens=max_new_tokens,
                min_score=min_score,
                temperature=temperature,
                top_p=DEFAULT_TOP_P,
            ):
                if token_piece:
                    accumulated += token_piece
                    placeholder.markdown(accumulated + "▌")
                if done_result is not None:
                    final_result = done_result
            final_text = (final_result or {}).get("answer") or accumulated
            placeholder.markdown(final_text)
        else:
            with st.spinner("Searching documents and generating answer..."):
                final_result = ask_rag(
                    question=question,
                    embedder=embedder,
                    index=index,
                    chunks=chunks,
                    tokenizer=tokenizer,
                    model=model,
                    log_path=log_path,
                    k=top_k,
                    max_new_tokens=max_new_tokens,
                    min_score=min_score,
                    temperature=temperature,
                    top_p=DEFAULT_TOP_P,
                )
            final_text = final_result["answer"]
            st.markdown(final_text)

        if final_result:
            _render_sources(final_result)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": final_text,
                "meta": final_result,
            }
        )


def _render_documents_and_logs(pdf_dir: Path, index_dir: Path, log_path: Path) -> None:
    st.title("📚 Indexed Documents & Chat Logs")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("PDF Files in Directory")
        pdf_files = (
            sorted(f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf")
            if pdf_dir.exists()
            else []
        )
        if pdf_files:
            rows = [
                {
                    "Document": f.name,
                    "Size (KB)": round(f.stat().st_size / 1024, 1),
                }
                for f in pdf_files
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info(f"No PDF files found in `{pdf_dir}`.")

    with col2:
        st.subheader("Indexed Chunks Summary")
        index_mtime = _get_index_mtime(index_dir)
        if index_mtime > 0.0:
            index, chunks = get_vector_store(str(index_dir), index_mtime)
            st.metric("Total Vectors in FAISS", index.ntotal)
            doc_counts: dict[str, int] = {}
            for c in chunks:
                doc_counts[c["doc"]] = doc_counts.get(c["doc"], 0) + 1
            summary_rows = [
                {"Document": doc, "Chunks": count}
                for doc, count in sorted(doc_counts.items())
            ]
            st.dataframe(
                pd.DataFrame(summary_rows), use_container_width=True, hide_index=True
            )
        else:
            st.info("No saved FAISS index found yet.")

    st.divider()
    st.subheader("Interaction Logs (`chat_log.jsonl`)")
    if log_path.exists():
        records = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if records:
            df = pd.DataFrame(records[::-1])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Log file is empty.")
    else:
        st.info(f"No chat logs recorded yet at `{log_path}`.")


def _render_evaluation_view(eval_dir: Path) -> None:
    st.title("📊 Notebook Evaluation Results")
    st.caption(
        f"Displays evaluation outputs exported by `gabaycarta_qwen_llm_REVISED_patched_v3.ipynb` in `{eval_dir}`."
    )

    if not eval_dir.exists():
        st.info(
            f"Evaluation directory `{eval_dir}` does not exist yet. "
            "Run the evaluation cells in the notebook or point Evaluation Directory to your saved results."
        )
        return

    scorecard_path = eval_dir / "scorecard.csv"
    if scorecard_path.exists():
        st.subheader("Scorecard")
        st.dataframe(
            pd.read_csv(scorecard_path), use_container_width=True, hide_index=True
        )
    else:
        st.info(f"No `scorecard.csv` found in `{eval_dir}`.")

    chart_cols = st.columns(2)
    headline_chart = eval_dir / "headline_metrics.png"
    unans_chart = eval_dir / "unanswerable_scores.png"
    if headline_chart.exists():
        with chart_cols[0]:
            st.subheader("Headline Metrics")
            st.image(str(headline_chart), use_container_width=True)
    if unans_chart.exists():
        with chart_cols[1]:
            st.subheader("Retrieval Scores by Question Type")
            st.image(str(unans_chart), use_container_width=True)

    for label, filename in [
        ("Per-Query Scores", "per_query_scores.csv"),
        ("Unanswerable Results", "unanswerable_results.csv"),
    ]:
        csv_path = eval_dir / filename
        if csv_path.exists():
            with st.expander(f"{label} (`{filename}`)", expanded=False):
                st.dataframe(
                    pd.read_csv(csv_path), use_container_width=True, hide_index=True
                )


def main() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    init_pdf, init_index, init_logs, init_eval = _resolve_initial_dirs()

    with st.sidebar:
        st.header("Navigation")
        view = st.radio(
            "View",
            options=["💬 Chat", "📚 Documents & Logs", "📊 Evaluation"],
            label_visibility="collapsed",
        )

        st.divider()
        st.header("Qwen & Retrieval Settings")
        cuda_available = has_cuda()
        local_available = _local_transformers_available()
        fastembed_available = _fastembed_available()
        backend_options = ["api", "local"] if local_available else ["api"]
        default_backend = (
            1
            if (local_available and cuda_available and "api" not in os.environ.get("GABAYCARTA_LLM_BACKEND", ""))
            else 0
        )
        backend = st.radio(
            "Inference backend",
            options=backend_options,
            index=default_backend,
            format_func=lambda b: (
                "Remote API (Free Groq / OpenRouter)"
                if b == "api"
                else "Local (GPU / CPU Transformers)"
            ),
        )
        if backend == "api":
            model_id = st.text_input("Model ID", value=DEFAULT_API_MODEL_ID)
            api_base_url = st.text_input(
                "API Base URL", value=DEFAULT_API_BASE_URL
            )
            api_key = st.text_input(
                "API Key (GROQ_API_KEY / OpenRouter)",
                value=_get_default_api_token(),
                type="password",
                help="Free key from console.groq.com (set GROQ_API_KEY in Streamlit Secrets).",
            )
            embed_options = ["fastembed", "api"] if fastembed_available else ["api"]
            if local_available:
                embed_options.append("local")
            embed_backend = st.selectbox(
                "Embedding backend",
                options=embed_options,
                index=0,
                format_func=lambda eb: {
                    "fastembed": "FastEmbed ONNX (Free, Low RAM)",
                    "api": "HF Feature-Extraction API (Paid HF)",
                    "local": "Local SentenceTransformer",
                }[eb],
            )
            default_emb = (
                DEFAULT_CLOUD_EMBEDDER_ID
                if embed_backend == "fastembed"
                else DEFAULT_EMBEDDER_ID
            )
            embedder_id = st.text_input("Embedder ID", value=default_emb)
            use_4bit = False
            st.caption("Running LLM via remote API (free cloud-safe mode).")
        else:
            model_id = st.text_input("Model ID", value=DEFAULT_MODEL_ID)
            embed_backend = "local"
            embedder_id = st.text_input("Embedder ID", value=DEFAULT_EMBEDDER_ID)
            api_base_url = DEFAULT_API_BASE_URL
            api_key = _get_default_api_token()
            st.caption(f"Compute device: `{get_device()}`")
            use_4bit = st.checkbox(
                "Use 4-bit quantization (CUDA only)",
                value=_default_use_4bit(cuda_available),
                disabled=not cuda_available,
            )
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K)
        min_score = st.slider(
            "Min retrieval score",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_MIN_SCORE,
            step=0.05,
        )
        max_new_tokens = st.slider(
            "Max new tokens",
            min_value=100,
            max_value=1000,
            value=DEFAULT_MAX_NEW_TOKENS,
            step=50,
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TEMPERATURE,
            step=0.05,
        )
        use_streaming = st.checkbox("Stream tokens", value=True)

        st.divider()
        st.header("Knowledge Base")
        pdf_dir = Path(st.text_input("PDF Directory", value=init_pdf))
        index_dir = Path(st.text_input("Index Directory", value=init_index))
        log_dir = Path(st.text_input("Log Directory", value=init_logs))
        eval_dir = Path(st.text_input("Evaluation Directory", value=init_eval))
        pdf_dir.mkdir(parents=True, exist_ok=True)
        index_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "chat_log.jsonl"

        uploaded_pdfs = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded_pdfs:
            saved = 0
            for uf in uploaded_pdfs:
                target = pdf_dir / Path(uf.name).name
                if not target.exists() or target.stat().st_size != uf.size:
                    target.write_bytes(uf.getbuffer())
                    saved += 1
            if saved:
                st.success(f"Saved {saved} PDF(s) to `{pdf_dir}`.")

        enable_ocr = st.checkbox("OCR scanned pages (pytesseract)", value=True)
        if st.button("Build / Rebuild Index", use_container_width=True):
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def _on_progress(msg: str, pct: float) -> None:
                status_text.caption(msg)
                progress_bar.progress(min(max(pct, 0.0), 1.0))

            try:
                embedder = get_embedder(embedder_id, embed_backend, api_key)
                _, _, stats = build_and_save_index(
                    pdf_dir=pdf_dir,
                    index_dir=index_dir,
                    embedder=embedder,
                    enable_ocr=enable_ocr,
                    progress_cb=_on_progress,
                )
                get_vector_store.clear()
                st.success(
                    f"Indexed {stats['chunk_count']} chunks across "
                    f"{stats['pdf_count']} PDF(s) ({stats['ocr_pages']} OCR pages)."
                )
            except Exception as exc:
                st.error(f"Index build failed: {exc}")

        if (index_dir / "chunks.pkl").exists():
            if st.button("Re-embed Existing Chunks", use_container_width=True):
                re_bar = st.progress(0.0)
                re_status = st.empty()

                def _on_re_progress(msg: str, pct: float) -> None:
                    re_status.caption(msg)
                    re_bar.progress(min(max(pct, 0.0), 1.0))

                try:
                    embedder = get_embedder(embedder_id, embed_backend, api_key)
                    idx_new, ch_new = rebuild_index_from_chunks(
                        index_dir=index_dir,
                        embedder=embedder,
                        progress_cb=_on_re_progress,
                    )
                    get_vector_store.clear()
                    st.success(
                        f"Re-embedded {len(ch_new)} chunks ({idx_new.d}-dim FAISS index)."
                    )
                except Exception as exc:
                    st.error(f"Re-embedding failed: {exc}")

        index_mtime = _get_index_mtime(index_dir)
        pdf_count = len([f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf"])
        if index_mtime > 0.0:
            try:
                idx, _ = get_vector_store(str(index_dir), index_mtime)
                st.caption(f"✅ Index ready: **{idx.ntotal}** chunks | PDFs: **{pdf_count}**")
            except Exception:
                st.caption(f"⚠️ Index unreadable | PDFs: **{pdf_count}**")
        else:
            st.caption(f"⏳ No index built yet | PDFs: **{pdf_count}**")

        st.divider()
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if view == "💬 Chat":
        _render_chat_view(
            pdf_dir=pdf_dir,
            index_dir=index_dir,
            log_path=log_path,
            model_id=model_id,
            embedder_id=embedder_id,
            embed_backend=embed_backend,
            backend=backend,
            use_4bit=use_4bit,
            api_base_url=api_base_url,
            api_key=api_key,
            top_k=top_k,
            min_score=min_score,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_streaming=use_streaming,
        )
    elif view == "📚 Documents & Logs":
        _render_documents_and_logs(pdf_dir=pdf_dir, index_dir=index_dir, log_path=log_path)
    else:
        _render_evaluation_view(eval_dir=eval_dir)


if __name__ == "__main__":
    main()
