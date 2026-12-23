import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).parent
ENV_FILE = PROJECT_DIR / ".env"

_ = load_dotenv(ENV_FILE)

DOCS_DIR = PROJECT_DIR / "docs"
TEST_FILE = PROJECT_DIR / "test_set.json"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_DIM = 768
CONTEXT_MODEL = "llama3.2:3b"
TABLE = "chunks"
FILES_TABLE = f"files_{TABLE}"
CHUNK_TOKENS = 200
OVERLAP_TOKENS = 40
MODEL = "gpt-4.1-mini"
K = 3
MIN_SCORE = 0.70
CANDIDATES = 5
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
MIN_KEYWORD = 2.5
FOLLOWUP_FILE = PROJECT_DIR / "followup_set.json"
HISTORY_FILE = PROJECT_DIR / "chat_history.json"
MAX_TURNS = 3
WORKERS = int(os.environ.get("WORKERS", "1"))

class PgConfig(BaseModel):
    """Postgres connection settings read from .env."""
    host: str
    port: str
    user: str
    password: str
    database: str


def pg_config() -> PgConfig:
    """Return the Postgres connection settings."""
    return PgConfig(
        host=os.environ["PG_HOST"],
        port=os.environ["PG_PORT"],
        user=os.environ["PG_USER"],
        password=os.environ["PG_PASSWORD"],
        database=os.environ["PG_DB"])


def make_index() -> VectorStoreIndex:
    """Set the Ollama embedder, disable the LlamaIndex LLM, and connect the index to Postgres."""
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_URL,
        text_instruction="search_document:",
        query_instruction="search_query:")
    Settings.llm = None
    pg = pg_config()
    store = PGVectorStore.from_params(
        host=pg.host,
        port=pg.port,
        user=pg.user,
        password=pg.password,
        database=pg.database,
        table_name=TABLE,
        embed_dim=EMBED_DIM)
    return VectorStoreIndex.from_vector_store(store)



