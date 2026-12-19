import hashlib

import psycopg2
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document, TextNode

from config import CHUNK_TOKENS, DOCS_DIR, OVERLAP_TOKENS, TABLE, make_index, pg_config
from context import add_context, local_client
from hybrid import KeywordIndex, build_keyword_index
from loading import empty_pdfs, load_folder, to_documents


def content_id(source: str, text: str) -> str:
    """Stable 16-char id from source and text: same content, same id."""
    return hashlib.sha256(
        f"{source}\n{text}".encode("utf-8")
        ).hexdigest()[:16]


def make_nodes(documents: list[Document]) -> list[BaseNode]:
    """Split documents into chunks with content-hash ids, duplicates removed."""
    splitter = SentenceSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS)
    nodes = splitter.get_nodes_from_documents(documents)
    unique: dict[str, BaseNode] = {}
    for node in nodes:
        node.id_ = content_id(str(node.metadata["source"]), node.get_content())
        unique[node.id_] = node
    return list(unique.values())


def stored_ids() -> set[str]:
    """Return the node ids already stored in Postgres."""
    pg = pg_config()
    with psycopg2.connect(
        host=pg.host,
        port=pg.port,
        user=pg.user,
        password=pg.password,
        dbname=pg.database) as conn, conn.cursor() as cur:
            cur.execute(f"SELECT node_id FROM data_{TABLE}")
            rows: list[tuple[str]] = cur.fetchall()
    return {row[0] for row in rows}


def sync(index: VectorStoreIndex, nodes: list[BaseNode], pages: dict[str, str]) -> tuple[int, int]:
    """Add context to new nodes and insert them, delete stale ones; return (added, removed)."""
    stored = stored_ids()
    new = [node for node in nodes if node.id_ not in stored]
    for start in range(0, len(new), 20):
        batch = new[start:start + 20]
        add_context(local_client(), batch, pages)
        index.insert_nodes(batch)
        print(f"{start + len(batch)}/{len(new)} chunks saved")
    current = {node.id_ for node in nodes}
    stale = stored - current
    if stale:
        index.vector_store.delete_nodes(node_ids=list(stale))
    return len(new), len(stale)


def load_chunks() -> list[TextNode]:
    """Load every stored chunk from Postgres, keeping only source and context metadata."""
    pg = pg_config()
    with psycopg2.connect(
        host=pg.host,
        port=pg.port,
        user=pg.user,
        password=pg.password,
        dbname=pg.database) as conn, conn.cursor() as cur:
            cur.execute(f"Select node_id, text, metadata_ From data_{TABLE}")
            rows: list[tuple[str, str, dict[str, str]]] = cur.fetchall()
    return [
        TextNode(
            id_=node_id,
            text=text,
            metadata={"source": meta["source"], "context": meta.get("context", "")})
        for node_id, text, meta in rows]


def prepare() -> tuple[VectorStoreIndex, KeywordIndex]:
    """Sync the documents with Postgres; return the index (vector search) and the keyword index (BM25)."""
    for name in empty_pdfs(DOCS_DIR):
        print(f"Skipped {name} (no text).")
    index = make_index()
    sections = load_folder(DOCS_DIR)
    nodes = make_nodes(to_documents(sections))
    added, removed = sync(index, nodes, dict(sections))
    print(f"Chunks: {len(nodes)} ({added} added, {removed} removed)")
    return index, build_keyword_index(load_chunks())
