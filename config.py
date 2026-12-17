from pathlib import Path

PROJECT_DIR = Path(__file__).parent
ENV_FILE = PROJECT_DIR / ".env"
DOCS_DIR = PROJECT_DIR / "docs"
TEST_FILE = PROJECT_DIR / "test_set.json"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434"
EMBED_DIM = 768
TABLE = "chunks"
CHUNK_TOKENS = 80
OVERLAP_TOKENS = 20
MODEL = "gpt-4.1-mini"
K = 3
MIN_SCORE = 0.68
