"""Configuration defaults for the GabayCarta Qwen RAG Streamlit application."""

import os
from pathlib import Path

# Base paths (override via environment variables or UI sidebar)
DEFAULT_BASE_DIR = Path(os.environ.get("GABAYCARTA_BASE_DIR", Path(__file__).resolve().parent / "data"))
PDF_DIR = Path(os.environ.get("GABAYCARTA_PDF_DIR", DEFAULT_BASE_DIR / "pdfs"))
INDEX_DIR = Path(os.environ.get("GABAYCARTA_INDEX_DIR", DEFAULT_BASE_DIR / "index"))
LOG_DIR = Path(os.environ.get("GABAYCARTA_LOG_DIR", DEFAULT_BASE_DIR / "logs"))
EVAL_DIR = Path(os.environ.get("GABAYCARTA_EVAL_DIR", DEFAULT_BASE_DIR / "evaluation"))

# Model & embedding identifiers (matching gabaycarta_qwen_llm_REVISED_patched_v3.ipynb)
DEFAULT_MODEL_ID = os.environ.get("GABAYCARTA_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
DEFAULT_EMBEDDER_ID = os.environ.get("GABAYCARTA_EMBEDDER_ID", "BAAI/bge-m3")
DEFAULT_API_BASE_URL = os.environ.get("GABAYCARTA_API_BASE_URL", "https://api.groq.com/openai/v1")
DEFAULT_API_MODEL_ID = os.environ.get("GABAYCARTA_API_MODEL_ID", "qwen/qwen3.8-27b")
DEFAULT_CLOUD_EMBEDDER_ID = os.environ.get("GABAYCARTA_CLOUD_EMBEDDER_ID", "intfloat/multilingual-e5-small")
EMBEDDER_MAX_SEQ_LENGTH = 512

# PDF extraction & cleaning settings
TOP_MARGIN = 0.0
BOTTOM_MARGIN = 0.825
OCR_MIN_CHARS = 50
HF_MIN_SHARE = 0.30
EDGE_LINES = 2

# Chunking settings
CHUNK_WORDS = 250
OVERLAP_WORDS = 50
MIN_CHUNK_WORDS = 20

# Retrieval & generation defaults
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.40
DEFAULT_MAX_NEW_TOKENS = 400
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9
MAX_QUESTION_CHARS = 1000

NOT_FOUND_MESSAGE = "I could not find that in the documents."

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "Cite the source in brackets, like [document, p. X]. "
    'If the answer is not in the context, say: "I could not find that in the documents." '
    "This is general information, not legal advice. "
    "Answer in the same language as the question."
)

SAMPLE_QUESTIONS = [
    "How many months of special leave with full pay is a woman entitled to after surgery caused by gynecological disorders?",
    "Where must a Violence Against Women (VAW) Desk be established?",
    "Ilang buwan ang special leave na may buong sahod para sa babaeng inoperahan dahil sa gynecological disorder?",
    "Pwede bang paalisin sa paaralan ang estudyanteng nabuntis nang hindi kasal?",
    "What is the minimum percentage of an agency's budget that must go to GAD plans and programs?",
    "Ano ang papel ng PCW sa Magna Carta of Women?",
]
