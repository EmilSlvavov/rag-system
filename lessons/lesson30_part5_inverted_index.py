"""Lesson 30, part 5: an inverted index for BM25, by hand.

Run:  python lessons\\lesson30_part5_inverted_index.py
Needs nothing: no Postgres, no Ollama, no OpenAI. Uses the same 3 toy docs as part 3.
"""
import math
from collections import Counter

from llama_index.core.schema import NodeWithScore, TextNode
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 1. Why: today keyword_search re-reads the whole "book" for every question
# ---------------------------------------------------------------------------
# For EVERY question, your part 3 keyword_search:
#   - tokenizes all chunks again           (10 chunks x ~50 words)
#   - counts df over all chunks again      (Counter over every word)
#   - scores all chunks, even ones with no matching word (they get 0.0)
#
# An inverted index is the index at the back of a book: word -> where it is.
# You build it ONCE when the program starts. A question then looks up only
# its own words and touches only the chunks that contain them.
#
# The BM25 formula does not change at all. Only where the numbers come from.

docs = {  # chunk id -> words (already tokenized), same docs as part 3
    "errors":   ["e1", "tank", "empty", "e2", "grounds", "full", "e5", "machine", "hot"],
    "guide":    ["fill", "tank", "cold", "water", "hot", "water", "damages", "pump"],
    "cleaning": ["descale", "machine", "every", "month", "water"],
}
K1, B = 1.5, 0.75

# ---------------------------------------------------------------------------
# 2. Building the postings: word -> {chunk id: count}
# ---------------------------------------------------------------------------
# One entry in it is called a "posting list": all places one word appears.
# The type is a dict inside a dict:  dict[str, dict[str, int]]
#
# Counter(words).items() gives (word, count) pairs   (Counter: part 3, section 3).
# dict.setdefault(key, {}) returns the inner dict for key, creating an empty
# one first if key is missing (you used setdefault in rrf, part 3).

print("== 2. postings ==")
postings: dict[str, dict[str, int]] = {}
for chunk_id, words in docs.items():
    for word, count in Counter(words).items():
        postings.setdefault(word, {})[chunk_id] = count

print(postings["water"])   # {'guide': 2, 'cleaning': 1}
print(postings["e5"])      # {'errors': 1}
print(postings["hot"])     # {'errors': 1, 'guide': 1}
print(len(postings), "different words")   # 17 different words

# ---------------------------------------------------------------------------
# 3. Lengths and average length (BM25 needs both)
# ---------------------------------------------------------------------------
print("\n== 3. lengths ==")
lengths = {chunk_id: len(words) for chunk_id, words in docs.items()}
avg_len = sum(lengths.values()) / len(lengths)
print(lengths, round(avg_len, 3))   # {'errors': 9, 'guide': 8, 'cleaning': 5} 7.333

# ---------------------------------------------------------------------------
# 4. df is now free
# ---------------------------------------------------------------------------
# df = in how many chunks the word appears. That is just the size of its
# posting list. No counting over all chunks any more.

print("\n== 4. df ==")
for word in ["e5", "hot", "water", "tank"]:
    print(word, len(postings[word]))
# e5 1 / hot 2 / water 2 / tank 2      same numbers as the Counter in part 3

# ---------------------------------------------------------------------------
# 5. Scoring: only chunks that contain a question word
# ---------------------------------------------------------------------------
# dict.get(key, default) returns default instead of raising KeyError.
#   postings.get("pizza", {})  -> {}           (unknown word: nothing to score)
#   scores.get("guide", 0.0)   -> 0.0 the first time, then the running sum

print("\n== 5. scoring ==")
n = len(lengths)


def search(query: list[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for word in set(query):
        found = postings.get(word, {})
        if not found:
            continue
        idf = math.log((n - len(found) + 0.5) / (len(found) + 0.5) + 1)
        for chunk_id, tf in found.items():
            part = idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[chunk_id] / avg_len))
            scores[chunk_id] = scores.get(chunk_id, 0.0) + part
    return scores


print({k: round(v, 3) for k, v in search(["hot", "water"]).items()})
# {'guide': 1.104, 'cleaning': 0.549, 'errors': 0.426}   (order can change between runs: set order is random)
print({k: round(v, 3) for k, v in search(["e5", "mean"]).items()})
# {'errors': 0.89}        "guide" and "cleaning" were never touched, "mean" not in any chunk
print(search(["pizza"]))
# {}

# Same numbers as part 3: [0.426, 1.104, 0.549] and [0.89, 0.0, 0.0].
# The zeros are simply missing now, so there is no "score > 0" filter needed.

# ---------------------------------------------------------------------------
# 6. Ranking a dict: sorted(dict.items(), key=...)
# ---------------------------------------------------------------------------
# dict.items() gives (key, value) pairs. pair[1] is the score.

print("\n== 6. ranking ==")
ranked = sorted(search(["hot", "water"]).items(), key=lambda pair: pair[1], reverse=True)
print([(chunk_id, round(score, 3)) for chunk_id, score in ranked[:2]])
# [('guide', 1.104), ('cleaning', 0.549)]       [:2] = top 2, like [:CANDIDATES]

# ---------------------------------------------------------------------------
# 7. Proving it: compare with the old way using math.isclose
# ---------------------------------------------------------------------------
# Floats can differ in the last digit when you add in another order, so never
# compare them with ==. math.isclose(a, b) is True when they are equal up to
# a tiny relative difference (1e-09 by default).

print("\n== 7. same as part 3? ==")
df = Counter(word for words in docs.values() for word in set(words))   # the part 3 way


def old_score(query: list[str], words: list[str]) -> float:
    counts = Counter(words)
    score = 0.0
    for word in set(query):
        if word not in counts:
            continue
        idf = math.log((n - df[word] + 0.5) / (df[word] + 0.5) + 1)
        tf = counts[word]
        score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(words) / avg_len))
    return score


new = search(["hot", "water"])
print(all(math.isclose(new.get(k, 0.0), old_score(["hot", "water"], words)) for k, words in docs.items()))   # True
print(math.isclose(0.1 + 0.2, 0.3), 0.1 + 0.2 == 0.3)                 # True False

# ---------------------------------------------------------------------------
# 8. Keeping it together: a pydantic model with a llama_index type inside
# ---------------------------------------------------------------------------
# keyword_search must return NodeWithScore(node=TextNode, ...), so the index
# also keeps each chunk by id. TextNode is itself a pydantic BaseModel, so it
# can be a field type in your own BaseModel without anything special.

print("\n== 8. model ==")


class ToyIndex(BaseModel):
    postings: dict[str, dict[str, int]]
    lengths: dict[str, int]
    avg_len: float
    chunks: dict[str, TextNode]


toy = ToyIndex(
    postings=postings, lengths=lengths, avg_len=avg_len,
    chunks={chunk_id: TextNode(id_=chunk_id, text=" ".join(words)) for chunk_id, words in docs.items()})
best_id, best_score = ranked[0]
print(NodeWithScore(node=toy.chunks[best_id], score=best_score).node.get_content())
# fill tank cold water hot water damages pump
