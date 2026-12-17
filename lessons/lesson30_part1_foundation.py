# Lesson 30, part 1: the foundation of the RAG system project
#
# Goal of part 1: the same pipeline you built in Lessons 23-28 (load, chunk, embed,
# store, search, answer, test), now in its own project:
#   - LlamaIndex does the parts you already built by hand (chunking, embedding, storing, searching).
#   - Postgres + pgvector replaces Chroma.
#   - You write content-hash ids yourself (new), and the OpenAI answer call yourself (as before).
# Parts 2-4 add hybrid search, re-ranking and chat memory, all by hand.
#
# Run this file from the project folder:  python lessons\lesson30_part1_foundation.py
# It needs Ollama running and your .env filled in. It does not call OpenAI.
# It uses its own table (data_lesson_demo) and drops it at the end.

import hashlib
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import MetadataMode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

PROJECT_DIR = Path(__file__).parent.parent
_ = load_dotenv(PROJECT_DIR / ".env")


# ============================================================
# 1. Document: one page of text plus a label
# ============================================================
# Your load_folder (Lesson 27 A) returns [(source, text), ...].
# LlamaIndex wants the same thing wrapped in a Document object.
# metadata is a plain dict that travels with the text all the way to the search results.

doc = Document(
    text="A hotel in Paris and Zurich may cost at most 160 euros per night. "
         "In London it may cost 180 euros. Meals are paid back up to 25 euros per day.",
    metadata={"source": "travel_policy.pdf (page 1)"},
)
print(doc.metadata)                                  # {'source': 'travel_policy.pdf (page 1)'}
print(doc.id_)                                       # 'ff955f5a-e774-...'   random, new every run

# Document(
#     id_='ff955f5a-...',          random UUID; you won't use it
#     text='A hotel in Paris ...',
#     metadata={'source': 'travel_policy.pdf (page 1)'},
#     ...                           more fields you don't need
# )


# ============================================================
# 2. SentenceSplitter: LlamaIndex's chunk_text
# ============================================================
# Same job as your chunk_text + add_overlap (Lesson 24 A), two differences:
#   - It counts TOKENS, not characters. 80 tokens is roughly 300 characters,
#     the same size as your MAX_CHARS = 300.
#   - It tries to cut at sentence ends, then words, never inside a word.
# chunk_overlap=20 repeats ~20 tokens across each cut, like your OVERLAP_WORDS = 20.

splitter = SentenceSplitter(chunk_size=40, chunk_overlap=10)   # small, so this demo cuts
nodes = splitter.get_nodes_from_documents([doc])
print(len(nodes))                                    # 2   (plus a warning: the metadata eats 10 of the 40 tokens)
print(type(nodes[0]).__name__)                       # TextNode
print(nodes[0].get_content())                        # 'A hotel in Paris and Zurich may cost at most 160 euros per night. In London it may cost 180 euros.'
print(nodes[0].metadata)                             # {'source': 'travel_policy.pdf (page 1)'}  copied from the Document
print(nodes[0].id_)                                  # '8c1e...'  random again

# A TextNode is LlamaIndex's Chunk:
#   your Chunk(source, index, text)   ->   TextNode(id_, text, metadata={'source': ...})
# There is no index field. The id plays that role, and you are about to make it meaningful.


# ============================================================
# 3. Content-hash ids (by hand)
# ============================================================
# Problem: the random ids change every run. Your Lesson 26 "missing()" trick needs
# ids that stay the same when the chunk stays the same.
# Your old ids were "source#index". They stayed the same even when the TEXT changed,
# so a changed chunk was never re-embedded (that's why you deleted chroma_db after the overlap fix).
#
# Fix: build the id FROM the text. Same text -> same id. Changed text -> new id.
#
# hashlib is in the standard library. sha256 turns any bytes into a 64-character fingerprint.
#   - .encode("utf-8") turns the str into bytes, because hashing works on bytes.
#   - .hexdigest() gives the fingerprint as a hex string.

print(hashlib.sha256("hello".encode("utf-8")).hexdigest())
# '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'
print(hashlib.sha256("hello".encode("utf-8")).hexdigest()[:16])     # '2cf24dba5fb0a30e'
print(hashlib.sha256("hellO".encode("utf-8")).hexdigest()[:16])     # '04a6f55face2f46b'  one letter changed, totally different

# 16 hex characters = 64 bits. Two different chunks getting the same id is practically impossible
# at your size (you'd need billions of chunks before it becomes likely).
#
# Put the source in too: the same sentence in two files should still be two chunks,
# so each one keeps its own page label.
#   fingerprint of f"{source}\n{text}"
#
# You can set a node's id yourself: node.id_ = "..."


# ============================================================
# 4. Talking to Postgres by hand: psycopg2
# ============================================================
# psycopg2 is the standard Python driver for Postgres (PGVectorStore uses it inside too).
#   connect(...)  -> a connection: one open line to the database
#   conn.cursor() -> a cursor: the object you send SQL through and read rows from
#   cur.execute(sql)   runs one SQL statement
#   cur.fetchall()     returns all result rows as a list of tuples
# Both work as context managers ("with"), like open() for files.
# Careful: "with conn" commits the transaction at the end; it does NOT close the connection.
# For short scripts that's fine.

with psycopg2.connect(
    host=os.environ["PG_HOST"], port=os.environ["PG_PORT"], user=os.environ["PG_USER"],
    password=os.environ["PG_PASSWORD"], dbname=os.environ["PG_DB"],
) as conn, conn.cursor() as cur:
    cur.execute("SELECT version()")
    rows: list[tuple[str]] = cur.fetchall()
    print(rows)                                      # [('PostgreSQL 18.6, compiled by Visual C++ ...',)]
    #                                                    one row, one column -> a list with one 1-tuple

    cur.execute("SELECT extversion FROM pg_extension WHERE extname = %s", ("vector",))
    print(cur.fetchall())                            # [('0.8.1',)]

# %s is a placeholder. psycopg2 fills it in safely from the tuple you pass.
# Never build SQL with f-strings from user input: that's SQL injection
# (someone types  '; DROP TABLE data_chunks; --  and your f-string runs it).
# Exception: TABLE NAMES can't be placeholders. A table name from your own constant in an
# f-string is fine, because no user ever types it.


# ============================================================
# 5. PGVectorStore + VectorStoreIndex: storing and embedding
# ============================================================
# Settings is LlamaIndex's global config. Every part reads its defaults from it.
#   Settings.embed_model  -> what turns text into vectors (your nomic via Ollama)
#   Settings.llm = None   -> LlamaIndex must not call any LLM by itself. You call OpenAI yourself.
#
# OllamaEmbedding adds your nomic prefixes (Lesson 23 B) for you:
#   text_instruction  is put in front of every chunk:    "search_document: ..."
#   query_instruction is put in front of every question: "search_query: ..."

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text", base_url="http://localhost:11434",
    text_instruction="search_document:", query_instruction="search_query:",
)
Settings.llm = None                                  # prints "LLM is explicitly disabled. Using MockLLM."

# PGVectorStore = your ChunkStore (Lesson 26 A), for Postgres.
# table_name="lesson_demo" becomes the table data_lesson_demo (it always adds "data_").
# embed_dim=768 is nomic's vector size; it becomes the column type vector(768).
store = PGVectorStore.from_params(
    host=os.environ["PG_HOST"], port=os.environ["PG_PORT"], user=os.environ["PG_USER"],
    password=os.environ["PG_PASSWORD"], database=os.environ["PG_DB"],
    table_name="lesson_demo", embed_dim=768,
)

# VectorStoreIndex sits on top of the store. It knows the embed model, so:
#   index.insert_nodes(nodes)          embeds the nodes, then stores them (your embed_texts + store.add)
#   index.vector_store.delete_nodes(node_ids=[...])   deletes rows by node id (your delete_source)
index = VectorStoreIndex.from_vector_store(store)

for node in nodes:
    node.id_ = hashlib.sha256(f"{node.metadata['source']}\n{node.get_content()}".encode("utf-8")).hexdigest()[:16]
index.insert_nodes(nodes)

# What exactly got embedded? Not only the text. LlamaIndex puts the metadata in front:
print(nodes[0].get_content(metadata_mode=MetadataMode.EMBED))
# source: travel_policy.pdf (page 1)
#
# A hotel in Paris and Zurich may cost at most 160 euros per night. ...
# That's a free, small version of your Lesson 27 context sentence: the page label helps the match.


# ============================================================
# 6. Retriever: your search()
# ============================================================
retriever = index.as_retriever(similarity_top_k=3)  # top 3, like your K
found = retriever.retrieve("How much can a hotel in Paris cost per night?")

# found is a list of NodeWithScore, best first:
# [
#   NodeWithScore(
#       node=TextNode(id_='8c1e...', text='A hotel in Paris ...', metadata={'source': 'travel_policy.pdf (page 1)'}),
#       score=0.868,                  cosine similarity = 1 - distance, same scale as your Chroma scores
#   ),
#   NodeWithScore(node=..., score=0.652),
# ]
# NodeWithScore is your (score, Chunk) tuple as an object:  r.score, r.node

for r in found:
    print(round(r.score or 0, 3), r.node.metadata["source"], r.node.get_content()[:40])
# 0.868 travel_policy.pdf (page 1)  A hotel in Paris and Zurich may cost at
# 0.65  travel_policy.pdf (page 1)  In London it may cost 180 euros. Meals a
# (exact numbers vary a little)
#
# r.score is "float | None" (some retrievers have no score). That's why: r.score or 0.

# SimilarityPostprocessor = your filter_results with MIN_SCORE (Lesson 25 A).
kept = SimilarityPostprocessor(similarity_cutoff=0.8).postprocess_nodes(found)
print(len(found), len(kept))                         # 2 1


# ============================================================
# 7. Cleanup: drop the demo table
# ============================================================
with psycopg2.connect(
    host=os.environ["PG_HOST"], port=os.environ["PG_PORT"], user=os.environ["PG_USER"],
    password=os.environ["PG_PASSWORD"], dbname=os.environ["PG_DB"],
) as conn, conn.cursor() as cur:
    cur.execute("DROP TABLE IF EXISTS data_lesson_demo")
print("dropped data_lesson_demo")


# ============================================================
# 8. What the real documents scored (measured with your docs, chunk_size=80, overlap=20)
# ============================================================
# Best score per test question:
#   meals 0.771   business 0.703   Paris 0.822   approve 0.775   E2 0.778
#   descale 0.823   hot water 0.790   dict 0.818
#   CEO 0.525   vacation 0.645
# Lowest answerable 0.703, highest unanswerable 0.645.
# Your old MIN_SCORE 0.65 would sit only 0.005 above vacation: too tight.
# 0.68 sits in the middle of the gap, so that's the new MIN_SCORE.
# Every chunking or embedding change moves these numbers. Your test set is how you find out.
