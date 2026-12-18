import math
import re
from collections import Counter

from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode

from config import BM25_B, BM25_K1, CANDIDATES, RRF_K

STOPWORDS = set("""a an the is are was be do does did what when where why how who which
can could i you we my your it its to of in on for and or not with at by from as
this that there should much many s""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, punctuation and stopwords dropped."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


def bm25_scores(query: list[str], docs: list[list[str]]) -> list[float]:
    """BM25 score of every doc for the query, same order as docs; 0.0 = no word matched."""
    scores: list[float] = []
    df = Counter(word for doc in docs for word in set(doc))
    avg_len = sum(len(doc) for doc in docs) / len(docs)
    for doc in docs:
        counts = Counter(doc)
        score = 0.0
        for word in set(query):
            if word not in counts:
                continue
            idf = math.log((len(docs) - df[word] + 0.5) / (df[word] + 0.5) + 1)
            tf = counts[word]
            score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * len(doc) / avg_len))
        scores.append(score)
    return scores


def keyword_search(chunks: list[TextNode], question: str) -> list[NodeWithScore]:
    """Top CANDIDATES chunks by BM25 over their embedded text, best first, zero scores dropped."""
    docs: list[list[str]] = []
    for chunk in chunks:
        docs.append(tokenize(chunk.get_content(metadata_mode=MetadataMode.EMBED)))
    scores = bm25_scores(tokenize(question), docs)
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [NodeWithScore(node=chunk, score=score) for score, chunk in ranked[:CANDIDATES] if score > 0]

def rrf(rankings: list[list[NodeWithScore]]) -> list[NodeWithScore]:
    """Merge ranked lists by rank only: each list adds 1 / (RRF_K + rank); best first."""
    fused: dict[str, NodeWithScore] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            node_id = result.node.node_id
            _ = fused.setdefault(node_id, NodeWithScore(node=result.node, score=0.0))
            fused[node_id].score = (fused[node_id].score or 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda node: node.score or 0.0, reverse=True)



