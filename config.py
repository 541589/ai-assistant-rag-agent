import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(BASE_DIR / ".env", override=True)


def _get_int(name: str, default: int, minimum: int = 1) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    return value


def _get_float(name: str, default: float, minimum: float = 0.0) -> float:
    value = float(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    return value


API_KEY = os.getenv("ARK_API_KEY", "").strip()
URL = os.getenv(
    "ARK_API_URL",
    "https://api.deepseek.com/chat/completions",
)
MODEL = os.getenv("ARK_MODEL","deepseek-flash")
LLM_TIMEOUT_SECONDS = _get_float("LLM_TIMEOUT_SECONDS", 60.0, 1.0)

MAX_ROUNDS = _get_int("MAX_ROUNDS", 10)
MAX_TOOL_STEPS = _get_int("MAX_TOOL_STEPS", 3)
MAX_STORED_MESSAGES = _get_int("MAX_STORED_MESSAGES", 100)
MAX_USER_INPUT_CHARS = _get_int("MAX_USER_INPUT_CHARS", 4000)
ALLOWED_ORIGINS = tuple(
    item.strip()
    for item in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if item.strip()
)

DATABASE_PATH = Path(
    os.getenv("DATABASE_PATH", str(BASE_DIR / "assistant.db"))
)

DOCS_FILE = Path(os.getenv("DOCS_FILE", str(BASE_DIR / "docs.txt")))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "docs")
CHUNK_SIZE = _get_int("CHUNK_SIZE", 500)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 80, 0)
TOP_K = _get_int("TOP_K", 6)
SIMILARITY_THRESHOLD = _get_float("SIMILARITY_THRESHOLD", 0.35)

MEMORY_EXTRACTION_ENABLED = (
    os.getenv("MEMORY_EXTRACTION_ENABLED", "true").lower()
    in {"1", "true", "yes", "on"}
)
MEMORY_MAX_ITEMS = _get_int("MEMORY_MAX_ITEMS", 20)
MEMORY_MAX_VALUE_CHARS = _get_int("MEMORY_MAX_VALUE_CHARS", 120)
MAX_MEMORY_PROMPT_CHARS = _get_int("MAX_MEMORY_PROMPT_CHARS", 1500)
MAX_RAG_PROMPT_CHARS = _get_int("MAX_RAG_PROMPT_CHARS", 6000)
MAX_TOTAL_TOOL_CALLS = _get_int("MAX_TOTAL_TOOL_CALLS", 5)
MAX_TOOL_CALLS_PER_ROUND = _get_int("MAX_TOOL_CALLS_PER_ROUND", 3)