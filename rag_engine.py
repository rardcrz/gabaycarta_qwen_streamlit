"""Core RAG retrieval, Qwen generation (blocking & streaming), and logging."""

import datetime
import importlib
import json
from pathlib import Path
import re
from threading import Thread
import time
from typing import Any, Generator, Optional

import faiss
import numpy as np

from config import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MIN_SCORE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    EMBEDDER_MAX_SEQ_LENGTH,
    MAX_QUESTION_CHARS,
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
)


def _strip_thinking(text: str) -> str:
    """Remove any <think>...</think> reasoning block if emitted by a Qwen3 model."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def has_cuda() -> bool:
    """Return True when PyTorch is installed and CUDA is available."""
    try:
        torch = importlib.import_module("torch")
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_device() -> str:
    """Return 'cuda' when a GPU is available, otherwise 'cpu'."""
    return "cuda" if has_cuda() else "cpu"


class FastEmbedEmbedder:
    """Lightweight ONNX CPU embedder via fastembed (free, low RAM for Streamlit Cloud)."""

    def __init__(self, model_id: str) -> None:
        from fastembed import TextEmbedding

        self.model_id = model_id
        self.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
        self._is_e5 = "e5" in model_id.lower()
        try:
            self.model = TextEmbedding(model_name=model_id)
        except Exception:
            if model_id == "intfloat/multilingual-e5-small":
                from fastembed.common.model_description import ModelSource, PoolingType

                TextEmbedding.add_custom_model(
                    model="intfloat/multilingual-e5-small",
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf="intfloat/multilingual-e5-small"),
                    dim=384,
                    model_file="onnx/model.onnx",
                )
                self.model = TextEmbedding(model_name=model_id)
            else:
                raise

    def _encode_raw(self, inputs: list[str], normalize_embeddings: bool) -> np.ndarray:
        arr = np.asarray(list(self.model.embed(inputs)), dtype="float32")
        if arr.ndim == 1 and len(inputs) == 1:
            arr = arr.reshape(1, -1)
        if normalize_embeddings and len(arr):
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, 1e-12, None)
        return arr

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        _ = batch_size, show_progress_bar
        inputs = [f"passage: {t}" for t in texts] if self._is_e5 else list(texts)
        return self._encode_raw(inputs, normalize_embeddings=normalize_embeddings)

    def encode_query(
        self,
        question: str,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        q_text = f"query: {question}" if self._is_e5 else question
        return self._encode_raw([q_text], normalize_embeddings=normalize_embeddings)


class HFInferenceEmbedder:
    """Remote BGE-M3 embedder via Hugging Face InferenceClient (zero local model RAM)."""

    def __init__(self, model_id: str, api_key: Optional[str] = None) -> None:
        from huggingface_hub import InferenceClient

        self.model_id = model_id
        self.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
        self.client = InferenceClient(token=api_key or None)

    def encode(
        self,
        texts: list[str],
        batch_size: int = 16,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        _ = show_progress_bar
        vectors: list[np.ndarray] = []
        step = max(int(batch_size), 1)
        for i in range(0, len(texts), step):
            batch = texts[i : i + step]
            raw = self.client.feature_extraction(batch, model=self.model_id)
            arr = np.asarray(raw, dtype="float32")
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim == 3:
                # BGE-M3 uses [CLS] token pooling when token-level outputs are returned
                arr = arr[:, 0, :]
            vectors.append(arr)

        out = np.vstack(vectors) if vectors else np.empty((0, 0), dtype="float32")
        if normalize_embeddings and len(out):
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.clip(norms, 1e-12, None)
        return out


class RemoteLLMClient:
    """Lightweight OpenAI-compatible LLM wrapper for remote/cloud inference."""

    def __init__(self, model_id: str, api_base_url: str, api_key: str) -> None:
        from openai import OpenAI

        self.model_id = model_id
        self.api_base_url = api_base_url
        self.client = OpenAI(base_url=api_base_url, api_key=api_key)


def load_embedder(
    embedder_id: str,
    backend: str = "local",
    api_key: Optional[str] = None,
) -> Any:
    """Load FastEmbed (ONNX), Hugging Face API, or local SentenceTransformer embedder."""
    if backend == "fastembed":
        return FastEmbedEmbedder(embedder_id)
    if backend == "api":
        return HFInferenceEmbedder(embedder_id, api_key=api_key)
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(embedder_id, device=get_device())
    embedder.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
    return embedder


def load_api_llm(
    model_id: str,
    api_base_url: str = DEFAULT_API_BASE_URL,
    api_key: Optional[str] = None,
) -> tuple[None, RemoteLLMClient]:
    """Create a remote OpenAI-compatible LLM client (returns (None, client))."""
    if not api_key:
        raise ValueError(
            "An API token is required for Remote API mode (e.g., HF_TOKEN)."
        )
    return None, RemoteLLMClient(
        model_id=model_id,
        api_base_url=api_base_url.strip() or DEFAULT_API_BASE_URL,
        api_key=api_key.strip(),
    )


def load_qwen_model(
    model_id: str,
    use_4bit: bool = False,
) -> tuple[Any, Any]:
    """Load Qwen tokenizer and model with optional 4-bit quantization on CUDA."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cuda_ready = torch.cuda.is_available()

    load_kwargs: dict[str, Any] = {}
    if cuda_ready and use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs["device_map"] = "auto"
    elif cuda_ready:
        load_kwargs["torch_dtype"] = torch.float16
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

    model.eval()
    return tokenizer, model


def retrieve(
    question: str,
    embedder: Any,
    index: faiss.Index,
    chunks: list[dict],
    k: int = DEFAULT_TOP_K,
) -> list[tuple[dict, float]]:
    """Retrieve top-k chunks and cosine similarity scores from FAISS."""
    if hasattr(embedder, "encode_query"):
        q = embedder.encode_query(question, normalize_embeddings=True)
    else:
        q = embedder.encode([question], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")
    if q.shape[1] != index.d:
        raise ValueError(
            f"Index dimension ({index.d}) does not match embedder dimension ({q.shape[1]}). "
            "Click 'Re-embed Existing Chunks' in the sidebar to match your embedder."
        )
    top_k = min(max(int(k), 1), len(chunks))
    scores, ids = index.search(q, top_k)
    return [
        (chunks[i], float(s))
        for i, s in zip(ids[0], scores[0])
        if 0 <= i < len(chunks)
    ]


def log_interaction(result: dict, min_score: float, log_path: Path) -> None:
    """Append interaction metadata to chat_log.jsonl matching the notebook schema."""
    record = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "question": result["question"],
        "answer": result["answer"],
        "status": result["status"],
        "min_score": min_score,
        "retrieval_s": round(result["retrieval_s"], 3),
        "generation_s": round(result["generation_s"], 3),
        "sources": [
            {"doc": c["doc"], "page": c["page"], "score": round(s, 4)}
            for c, s in result["hits"]
        ],
    }
    try:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _build_messages(
    question: str,
    hits: list[tuple[dict, float]],
) -> list[dict[str, str]]:
    context = "\n\n".join(
        f"[{i + 1}] ({c['doc']}, p. {c['page']})\n{c['text']}"
        for i, (c, _) in enumerate(hits)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def _build_prompt(
    question: str,
    hits: list[tuple[dict, float]],
    tokenizer: Any,
) -> str:
    messages = _build_messages(question, hits)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _validate_and_retrieve(
    question: str,
    embedder: Any,
    index: faiss.Index,
    chunks: list[dict],
    k: int,
    min_score: float,
) -> tuple[dict, Optional[str]]:
    result = {
        "question": question,
        "answer": "",
        "hits": [],
        "retrieval_s": 0.0,
        "generation_s": 0.0,
        "status": "ok",
    }

    if not isinstance(question, str) or not question.strip():
        result["answer"] = "Please type a question."
        result["status"] = "empty_input"
        return result, None

    clean_q = question.strip()
    result["question"] = clean_q
    if len(clean_q) > MAX_QUESTION_CHARS:
        result["answer"] = (
            f"Your question is too long (limit: {MAX_QUESTION_CHARS} characters)."
        )
        result["status"] = "too_long"
        return result, None

    try:
        t0 = time.perf_counter()
        hits = retrieve(clean_q, embedder, index, chunks, k=k)
        result["retrieval_s"] = time.perf_counter() - t0
        result["hits"] = hits
    except ValueError as exc:
        result["answer"] = str(exc)
        result["status"] = f"retrieval_error: {exc}"
        return result, None
    except Exception as exc:
        result["answer"] = "Sorry, something went wrong while searching the documents."
        result["status"] = f"retrieval_error: {exc}"
        return result, None

    if not hits or hits[0][1] < min_score:
        result["answer"] = NOT_FOUND_MESSAGE
        result["status"] = "low_retrieval_score"
        return result, None

    return result, clean_q


def ask_rag(
    question: str,
    embedder: Any,
    index: faiss.Index,
    chunks: list[dict],
    tokenizer: Any,
    model: Any,
    log_path: Optional[Path] = None,
    k: int = DEFAULT_TOP_K,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    min_score: float = DEFAULT_MIN_SCORE,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> dict:
    """Run full retrieval + Qwen generation synchronously."""
    result, clean_q = _validate_and_retrieve(
        question, embedder, index, chunks, k=k, min_score=min_score
    )
    if clean_q is None:
        if log_path:
            log_interaction(result, min_score, log_path)
        return result

    if isinstance(model, RemoteLLMClient):
        try:
            t0 = time.perf_counter()
            messages = _build_messages(clean_q, result["hits"])
            resp = model.client.chat.completions.create(
                model=model.model_id,
                messages=messages,
                max_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
            )
            result["generation_s"] = time.perf_counter() - t0
            text = _strip_thinking(resp.choices[0].message.content or "")
            if getattr(resp, "usage", None):
                result["prompt_tokens"] = getattr(resp.usage, "prompt_tokens", None)
                result["completion_tokens"] = getattr(resp.usage, "completion_tokens", None)
                result["total_tokens"] = getattr(resp.usage, "total_tokens", None)
            result["answer"] = text or NOT_FOUND_MESSAGE
            result["status"] = "ok"
        except Exception as exc:
            result["answer"] = f"Inference API error: {exc}"
            result["status"] = f"api_error: {exc}"
        if log_path:
            log_interaction(result, min_score, log_path)
        return result

    import torch

    try:
        t0 = time.perf_counter()
        prompt = _build_prompt(clean_q, result["hits"], tokenizer)
        inputs = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).to(model.device)
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        gen_kwargs = {
            **inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0,
            "pad_token_id": pad_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with torch.no_grad():
            out = model.generate(**gen_kwargs)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        gen_ids = out[0][prompt_tokens:]
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True)
        result["generation_s"] = time.perf_counter() - t0
        result["prompt_tokens"] = prompt_tokens
        result["completion_tokens"] = int(len(gen_ids))
        result["total_tokens"] = prompt_tokens + int(len(gen_ids))
        result["answer"] = answer.strip() or NOT_FOUND_MESSAGE
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        result["answer"] = (
            "The model ran out of GPU memory. Please try a shorter question."
        )
        result["status"] = "oom_error"
    except Exception as exc:
        result["answer"] = "Sorry, something went wrong while generating the answer."
        result["status"] = f"generation_error: {exc}"

    if log_path:
        log_interaction(result, min_score, log_path)
    return result


def stream_rag(
    question: str,
    embedder: Any,
    index: faiss.Index,
    chunks: list[dict],
    tokenizer: Any,
    model: Any,
    log_path: Optional[Path] = None,
    k: int = DEFAULT_TOP_K,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    min_score: float = DEFAULT_MIN_SCORE,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> Generator[tuple[str, Optional[dict]], None, None]:
    """Stream generated tokens incrementally, yielding (token_text, final_result)."""
    result, clean_q = _validate_and_retrieve(
        question, embedder, index, chunks, k=k, min_score=min_score
    )
    if clean_q is None:
        if log_path:
            log_interaction(result, min_score, log_path)
        yield result["answer"], result
        return

    if isinstance(model, RemoteLLMClient):
        messages = _build_messages(clean_q, result["hits"])
        chunks_out: list[str] = []
        first_token_s: Optional[float] = None
        in_think = False
        raw_buffer = ""
        t0 = time.perf_counter()
        try:
            stream = model.client.chat.completions.create(
                model=model.model_id,
                messages=messages,
                max_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                stream=True,
            )
            for event in stream:
                if not getattr(event, "choices", None):
                    continue
                delta = getattr(event.choices[0].delta, "content", None)
                if not delta:
                    continue
                raw_buffer += delta
                if not in_think and "<think>" in raw_buffer:
                    in_think = True
                if in_think:
                    if "</think>" in raw_buffer:
                        after = raw_buffer.split("</think>", 1)[1].lstrip()
                        raw_buffer = ""
                        in_think = False
                        if after:
                            if first_token_s is None:
                                first_token_s = time.perf_counter() - t0
                            chunks_out.append(after)
                            yield after, None
                    continue
                # Hold brief partial '<think' prefix if at start
                if len(raw_buffer) < 8 and "<think>".startswith(raw_buffer.lstrip()):
                    continue
                emit = raw_buffer
                raw_buffer = ""
                if first_token_s is None and emit.strip():
                    first_token_s = time.perf_counter() - t0
                chunks_out.append(emit)
                yield emit, None

            if raw_buffer and not in_think:
                chunks_out.append(raw_buffer)
                yield raw_buffer, None

            result["generation_s"] = time.perf_counter() - t0
            result["ttft_s"] = first_token_s
            result["answer"] = _strip_thinking("".join(chunks_out)) or NOT_FOUND_MESSAGE
            result["status"] = "ok"
            if not chunks_out:
                yield result["answer"], result
            else:
                yield "", result
        except Exception as exc:
            result["generation_s"] = time.perf_counter() - t0
            result["answer"] = f"Inference API error: {exc}"
            result["status"] = f"api_error: {exc}"
            if not chunks_out:
                yield result["answer"], result
            else:
                yield "", result

        if log_path:
            log_interaction(result, min_score, log_path)
        return

    import torch
    from transformers import TextIteratorStreamer

    prompt = _build_prompt(clean_q, result["hits"], tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    prompt_tokens = int(inputs["input_ids"].shape[1])
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180
    )

    gen_kwargs = {
        **inputs,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": temperature > 0,
        "pad_token_id": pad_id,
        "streamer": streamer,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    errors: list[BaseException] = []

    def _run_generate() -> None:
        try:
            with torch.no_grad():
                model.generate(**gen_kwargs)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t0 = time.perf_counter()
    worker = Thread(target=_run_generate, daemon=True)
    worker.start()

    chunks_out: list[str] = []
    first_token_s: Optional[float] = None
    for piece in streamer:
        if piece:
            if first_token_s is None and piece.strip():
                first_token_s = time.perf_counter() - t0
            chunks_out.append(piece)
            yield piece, None

    worker.join()
    gen_total_s = time.perf_counter() - t0
    result["generation_s"] = gen_total_s
    result["ttft_s"] = first_token_s
    result["prompt_tokens"] = prompt_tokens

    if errors:
        exc = errors[0]
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
            result["answer"] = (
                "The model ran out of GPU memory. Please try a shorter question."
            )
            result["status"] = "oom_error"
        else:
            result["answer"] = (
                "Sorry, something went wrong while generating the answer."
            )
            result["status"] = f"generation_error: {exc}"
        if not chunks_out:
            yield result["answer"], result
        else:
            yield "", result
    else:
        full_answer = "".join(chunks_out).strip()
        completion_tokens = len(
            tokenizer(full_answer, add_special_tokens=False)["input_ids"]
        )
        decode_s = max(gen_total_s - (first_token_s or 0.0), 1e-6)
        result["completion_tokens"] = completion_tokens
        result["total_tokens"] = prompt_tokens + completion_tokens
        result["tok_per_s"] = completion_tokens / decode_s
        result["answer"] = full_answer or NOT_FOUND_MESSAGE
        result["status"] = "ok"
        if not chunks_out:
            yield result["answer"], result
        else:
            yield "", result

    if log_path:
        log_interaction(result, min_score, log_path)
