import hashlib
from pathlib import Path

import psycopg2
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document, TextNode
from psycopg2.extensions import connection

from config import (
    CHUNK_TOKENS,
    DOCS_DIR,
    FILES_TABLE,
    OVERLAP_TOKENS,
    TABLE,
    make_index,
    pg_config,
)
from context import add_context, local_client
from hybrid import KeywordIndex, build_keyword_index
from loading import find_files, load_file, to_documents


def content_id(source: str, text: str) -> str:
    """Stable 16-char id from source and text: same content, same id."""
    return hashlib.sha256(
        f"{source}\n{text}".encode()
        ).hexdigest()[:16]


def file_hash(file: Path) -> str:
    """Hash of the file's bytes plus the chunk settings: changes when either changes."""
    return hashlib.sha256(
        file.read_bytes() 
            + f"{CHUNK_TOKENS}/{OVERLAP_TOKENS}".encode()).hexdigest()[:12]


def connect() -> connection:
    """Open a connection to Postgres with the settings from .env."""
    pg = pg_config()
    return psycopg2.connect(
        host=pg.host,
        port=pg.port,
        user=pg.user,
        password=pg.password,
        dbname=pg.database)


def stored_files() -> dict[str, str]:
    """Name -> hash of every file that is fully stored; creates the table on the first run."""
    conn = connect()
    rows: dict[str, str] = {}
    with conn, conn.cursor() as cur:
        cur.execute(f"CREATE TABLE IF NOT EXISTS {FILES_TABLE}" 
            + " (name TEXT PRIMARY KEY, hash TEXT NOT NULL)")
        cur.execute(f"Select name, hash FROM {FILES_TABLE} ORDER BY name")
        rows = {name: hash for name, hash in cur.fetchall()}
    return rows


def save_file_hash(name: str, hash: str) -> None:
    """Remember that this version of the file is fully stored."""
    conn = connect()
    save = (f"INSERT INTO {FILES_TABLE} (name, hash) VALUES "
    "(%s, %s) ON CONFLICT (name) DO UPDATE SET hash = EXCLUDED.hash")
    with conn, conn.cursor() as cur:
        cur.execute(save, (name, hash))


def make_nodes(documents: list[Document]) -> list[BaseNode]:
    """Split documents into chunks with content-hash ids, duplicates removed."""
    splitter = SentenceSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS)
    nodes = splitter.get_nodes_from_documents(documents)
    unique: dict[str, BaseNode] = {}
    for node in nodes:
        node.id_ = content_id(str(node.metadata["source"]), node.get_content())
        unique[node.id_] = node
    return list(unique.values())


def stored_ids(name: str) -> set[str]:
    """Ids of the stored chunks that came from this file."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT node_id FROM data_{TABLE} WHERE metadata_->>'source' = %s " 
                + "OR starts_with(metadata_->>'source', %s)",
            (name, f"{name} (page "))
        rows: list[tuple[str]] = cur.fetchall()
    return {row[0] for row in rows}


def sync(index: VectorStoreIndex, name: str, nodes: list[BaseNode], pages: dict[str, str]) -> tuple[int, int]:
    """Make one file's stored chunks match nodes, adding context to new ones; return (added, removed)."""
    stored = stored_ids(name)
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


def forget_file(index: VectorStoreIndex, name: str) -> int:
    """Delete a file's chunks, then its hash; return how many chunks were deleted."""
    _, deleted = sync(index, name, [], {})
    conn = connect()
    with conn, conn.cursor() as cur:
        cur.execute(f"DELETE FROM {FILES_TABLE} WHERE name = %s", (name,))
    return deleted



def load_chunks() -> list[TextNode]:
    """Load every stored chunk from Postgres, keeping only source and context metadata."""
    conn = connect()
    with conn, conn.cursor() as cur:
        cur.execute(f"Select node_id, text, metadata_ From data_{TABLE}")
        rows: list[tuple[str, str, dict[str, str]]] = cur.fetchall()
    return [
        TextNode(
            id_=node_id,
            text=text,
            metadata={"source": meta["source"], "context": meta.get("context", "")})
        for node_id, text, meta in rows]


def prepare() -> tuple[VectorStoreIndex, KeywordIndex]:
    """Sync new, changed and deleted files with Postgres; return the index and the keyword index."""
    index = make_index()
    _ = index.vector_store.get_nodes(node_ids=["none"])
    stored = stored_files()
    found = find_files(DOCS_DIR)
    if stored and not found:
        raise RuntimeError(f"{DOCS_DIR} has no documents; refusing to delete everything that is stored")
    for name in stored:
        if name not in found:
            print(f"Deleted: {forget_file(index, name)} chunks from {name}")
    for file in found.items():
        if file_hash(file[1]) == stored.get(file[0]):
            continue
        else:
            sections = load_file(file[1])
            if not sections:
                print(f"{file[0]} no text")
        nodes = make_nodes(to_documents(sections))
        added, removed = sync(index, file[0], nodes, dict(sections))
        save_file_hash(file[0], file_hash(file[1]))
        print(f"Chunks: {len(nodes)} ({added} added, {removed} removed)")
    chunks = load_chunks()
    print(f"Chunks: {len(chunks)}")
    return index, build_keyword_index(chunks)
