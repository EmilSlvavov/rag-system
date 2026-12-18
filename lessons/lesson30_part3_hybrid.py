"""Lesson 30, part 3: hybrid search (BM25 + RRF), by hand.

Run:  python lessons\\lesson30_part3_hybrid.py
Needs nothing: no Postgres, no Ollama, no OpenAI. Everything runs on tiny toy texts.
"""
import math
import re
from collections import Counter

from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

# ---------------------------------------------------------------------------
# 1. Why: vector search is bad at exact strings
# ---------------------------------------------------------------------------
# Measured on your real chunks (with context sentences):
#
#   "What does E5 mean?"
#     vector top 1:  python_notes.txt          0.548   <- wrong page, and below MIN_SCORE 0.70
#     BM25   top 1:  coffee_machine.pdf (p3)   2.718   <- the error code page
#
# To an embedding, "E5" is just a short odd token. It looks almost the same
# as "E2" or "f-string". A keyword search simply checks: does the chunk
# contain the word "e5"? Only one chunk does, so it wins clearly.
#
# Hybrid search = run both searches, then merge the two ranked lists.

# ---------------------------------------------------------------------------
# 2. Tokenizing: text -> list of lowercase words
# ---------------------------------------------------------------------------
# re (regular expressions, built-in module): a mini language for patterns in text.
# re.findall(pattern, text) returns every piece of text that matches, as a list[str].
# r"\w+" means "one or more word characters": letters, digits, underscore.
# Everything else (spaces, "-", "?", ":") splits words and is dropped.

print("== 2. tokenize ==")
print(re.findall(r"\w+", "What does E5 mean? CM-200, f-string {price:.2f}".lower()))
# ['what', 'does', 'e5', 'mean', 'cm', '200', 'f', 'string', 'price', '2f']

# Stopwords: words so common they say nothing about the topic.
# Without removing them, "How many vacation days do employees get?" matched
# python_notes.txt because of "how" and "many" ("no matter how many keys").
STOPWORDS = {"what", "does", "how", "many", "do", "is", "the", "a"}
words = [w for w in re.findall(r"\w+", "How many vacation days do employees get?".lower()) if w not in STOPWORDS]
print(words)
# ['vacation', 'days', 'employees', 'get']

# ---------------------------------------------------------------------------
# 3. Counting words: Counter
# ---------------------------------------------------------------------------
# collections.Counter (built-in): a dict that counts. Counter(list) -> {item: how_many}.
# A missing key gives 0 instead of KeyError.

print("\n== 3. Counter ==")
counts = Counter(["e5", "machine", "hot", "e5"])
print(counts)                # Counter({'e5': 2, 'machine': 1, 'hot': 1})
print(counts["e5"], counts["coffee"])   # 2 0

# ---------------------------------------------------------------------------
# 4. The two ideas inside BM25: TF and IDF
# ---------------------------------------------------------------------------
# BM25 = "Best Matching 25", the 25th version of a scoring formula from
# search engine research (1990s). It is still the default in Elasticsearch.
#
# TF  = term frequency:  how often the word appears in THIS chunk.  More = better,
#       but with diminishing returns (the 5th "e5" adds less than the 1st).
# IDF = inverse document frequency: how RARE the word is across ALL chunks.
#       A word in every chunk ("machine" in all coffee pages) tells little.
#       A word in one chunk ("e5") is a strong signal.

docs = [
    ["e1", "tank", "empty", "e2", "grounds", "full", "e5", "machine", "hot"],   # doc 0: error codes
    ["fill", "tank", "cold", "water", "hot", "water", "damages", "pump"],         # doc 1: quick guide
    ["descale", "machine", "every", "month", "water"],                          # doc 2: cleaning
]

print("\n== 4. IDF ==")
n = len(docs)
# df = document frequency: in how many docs each word appears (count each doc once -> set(doc))
df = Counter(word for doc in docs for word in set(doc))
for word in ["e5", "hot", "water", "tank"]:
    idf = math.log((n - df[word] + 0.5) / (df[word] + 0.5) + 1)
    print(f"{word:6} in {df[word]} of {n} docs -> idf {idf:.3f}")
# e5     in 1 of 3 docs -> idf 0.981     rare = strong
# hot    in 2 of 3 docs -> idf 0.470
# water  in 2 of 3 docs -> idf 0.470
# tank   in 2 of 3 docs -> idf 0.470
#
# math.log is the natural logarithm. The "+ 1" inside keeps idf above 0 even
# for a word that is in every doc.

# ---------------------------------------------------------------------------
# 5. The full BM25 score of one chunk
# ---------------------------------------------------------------------------
# For each query word that the chunk contains:
#
#   idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))
#
# k1 = 1.5  how fast extra repeats stop helping (saturation).
# b  = 0.75 how much a LONG chunk is punished. A long chunk contains many
#           words by chance, so one match in it is worth less.
# The chunk's score = the sum over the query words. 0 = no word matched.

K1, B = 1.5, 0.75
avg_len = sum(len(doc) for doc in docs) / n


def bm25_one(query: list[str], doc: list[str]) -> float:
    counts = Counter(doc)
    score = 0.0
    for word in set(query):
        if word not in counts:
            continue
        idf = math.log((n - df[word] + 0.5) / (df[word] + 0.5) + 1)
        tf = counts[word]
        score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(doc) / avg_len))
    return score


print("\n== 5. BM25 ==")
for query in (["e5", "mean"], ["hot", "water"]):
    print(query, [round(bm25_one(query, doc), 3) for doc in docs])
# ['e5', 'mean'] [0.89, 0.0, 0.0]            only doc 0 has "e5"; "mean" is nowhere
# ['hot', 'water'] [0.426, 1.104, 0.549]    doc 1 has "water" twice + "hot"
#
# Note: BM25 scores are NOT between 0 and 1. They grow with rare words and
# with more query words. You cannot compare them to cosine scores.

# ---------------------------------------------------------------------------
# 6. Ranking: zip + sorted(key=...)
# ---------------------------------------------------------------------------
# zip(a, b) pairs items by position: zip([0.9, 0.0], ["x", "y"]) -> (0.9, "x"), (0.0, "y").
# sorted(items, key=f, reverse=True) sorts by f(item), biggest first.
# lambda pair: pair[0] is a tiny unnamed function: "take the first item of the pair".

print("\n== 6. ranking ==")
names = ["errors", "guide", "cleaning"]
scores = [bm25_one(["hot", "water"], doc) for doc in docs]
ranked = sorted(zip(scores, names), key=lambda pair: pair[0], reverse=True)
print([(name, round(score, 3)) for score, name in ranked])
# [('guide', 1.104), ('cleaning', 0.549), ('errors', 0.426)]

# ---------------------------------------------------------------------------
# 7. RRF: merging two ranked lists
# ---------------------------------------------------------------------------
# RRF = Reciprocal Rank Fusion. Problem: cosine 0.8 and BM25 6.9 are on
# different scales, so you cannot add them. RRF ignores the scores and uses
# only the position (rank 1, 2, 3...):
#
#   rrf(chunk) = sum over lists of  1 / (60 + rank in that list)
#
# 60 is the constant from the original paper (2009). It keeps rank 1 from
# dominating: 1/61 = 0.0164, 1/62 = 0.0161 -> being in BOTH lists matters
# more than being first in one.
#
# Analogy: two judges each give their own top 5. You don't trust their
# point scales, only their order. A chunk both judges like beats a chunk
# only one judge loves.

print("\n== 7. RRF ==")
vector_ranking = ["notes_2", "errors", "notes_1"]     # "What does E5 mean?" by meaning
keyword_ranking = ["errors"]                          # by exact word: only one chunk has "e5"
fused: dict[str, float] = {}
for ranking in (vector_ranking, keyword_ranking):
    for rank, chunk_id in enumerate(ranking, start=1):
        # dict.get(key, default): the value, or default if the key is missing
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (60 + rank)
order = sorted(fused, key=lambda chunk_id: fused[chunk_id], reverse=True)
print([(chunk_id, round(fused[chunk_id], 4)) for chunk_id in order])
# [('errors', 0.0325), ('notes_2', 0.0164), ('notes_1', 0.0159)]
#  errors: 1/62 (vector rank 2) + 1/61 (keyword rank 1) -> moves to the top
#
# sorted(a_dict, ...) sorts the dict's KEYS. key=... looks up each key's value.

# ---------------------------------------------------------------------------
# 8. Making LlamaIndex objects yourself: TextNode and NodeWithScore
# ---------------------------------------------------------------------------
# So far LlamaIndex created these for you. For the keyword side you build
# them yourself from Postgres rows.
#   TextNode(id_=..., text=..., metadata={...})        same class SentenceSplitter returns
#   NodeWithScore(node=a_node, score=a_float)          same class the retriever returns
# Because your keyword results and fused results are NodeWithScore too,
# build_prompt and unique_sources keep working unchanged.

print("\n== 8. TextNode / NodeWithScore ==")
node = TextNode(
    id_="fa1ad0664170e2b9",
    text="E5: the machine is too hot. Switch it off and wait 30 minutes.",
    metadata={"source": "coffee_machine.pdf (page 3)",
              "context": "This chunk lists the error codes of the coffee machine."})
result = NodeWithScore(node=node, score=2.718)
print(result.node.node_id, result.score, result.node.metadata["source"])
# fa1ad0664170e2b9 2.718 coffee_machine.pdf (page 3)

# MetadataMode.EMBED (part 1): the text that was embedded, metadata included.
# Use the same text for BM25, so both searches see the context sentence.
print(node.get_content(metadata_mode=MetadataMode.EMBED))
# source: coffee_machine.pdf (page 3)
# context: This chunk lists the error codes of the coffee machine.
#
# E5: the machine is too hot. Switch it off and wait 30 minutes.

# ---------------------------------------------------------------------------
# 9. Reading the chunks back from Postgres (shape only, not run here)
# ---------------------------------------------------------------------------
# SELECT node_id, text, metadata_ FROM data_chunks
#
# psycopg2 turns the json column metadata_ into a Python dict for you.
# One row looks like:
#   ('fa1ad0664170e2b9',                               node_id: str
#    'Error codes E1: the water tank is empty. ...',   text: str      (chunk text only)
#    {'source': 'coffee_machine.pdf (page 3)',        metadata_: dict
#     'context': 'This chunk contains error codes ...',
#     '_node_content': '...', 'doc_id': '...', ...})  <- LlamaIndex bookkeeping, ignore it
#
# Keep only "source" and "context" when you build the TextNode.

# ---------------------------------------------------------------------------
# 10. The "I don't know" gate needs a second door
# ---------------------------------------------------------------------------
# Part 2 rule: answer only if the best cosine >= MIN_SCORE (0.70).
# But "What does E5 mean?" has best cosine 0.548, so hybrid search would
# find the right chunk and the gate would still throw it away.
#
# New rule: answer if   best cosine >= 0.70   OR   best BM25 >= MIN_KEYWORD.
# Measured best BM25 (stopwords removed):
#   answerable, exact terms:  extension 4410  3.738   E5  2.718
#   unanswerable:             canteen 1.952   vacation 1.838   CEO 1.231
#   -> MIN_KEYWORD = 2.5, between 1.952 and 2.718.
#
# Honest note: the gap is thin, and BM25 scores change when you add documents
# (IDF depends on the whole collection). Part 4 (re-ranking) replaces both
# thresholds with one real relevance score.
