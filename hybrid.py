import math
import re
from collections import Counter

from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode
from pydantic import BaseModel

from config import BM25_B, BM25_K1, CANDIDATES, RRF_K

STOPWORDS = set("""a an the is are was be do does did what when where why how who which
can could i you we my your it its to of in on for and or not with at by from as
this that there should much many s""".split())

class KeywordIndex(BaseModel):
    """Inverted index for BM25: word -> {chunk id: count}, plus chunk lengths and the chunks by id."""
    postings: dict[str, dict[str, int]]
    lengths: dict[str, int]
    avg_len: float
    chunks: dict[str, TextNode]


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, punctuation and stopwords dropped."""
    return [word for word in re.findall(r"\w+", text.lower()) if word not in STOPWORDS]


def keyword_search(keywords: KeywordIndex, question: str) -> list[NodeWithScore]:
    """Top CANDIDATES chunks by BM25, best first, scoring only chunks that contain a question word."""
    n = len(keywords.lengths)
    scores: dict[str, float] = {}
    for word in set(tokenize(question)):
        found = keywords.postings.get(word, {})
        if not found:
            continue
        df = len(found)
        idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
        for chunk_id, tf in found.items():
            score = idf * tf * (BM25_K1 + 1) / (
                tf + BM25_K1 * (
                    1 - BM25_B + BM25_B * keywords.lengths[chunk_id] 
                    / keywords.avg_len))
            scores[chunk_id] = scores.get(chunk_id, 0.0) + score
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [NodeWithScore(node=keywords.chunks[chunk_id], score=score) for chunk_id, score in ranked[:CANDIDATES]]

def rrf(rankings: list[list[NodeWithScore]]) -> list[NodeWithScore]:
    """Merge ranked lists by rank only: each list adds 1 / (RRF_K + rank); best first."""
    fused: dict[str, NodeWithScore] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            node_id = result.node.node_id
            _ = fused.setdefault(node_id, NodeWithScore(node=result.node, score=0.0))
            fused[node_id].score = (fused[node_id].score or 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda node: node.score or 0.0, reverse=True)


def build_keyword_index(chunks: list[TextNode]) -> KeywordIndex:
    """Tokenize every chunk once and record which chunks contain each word, and how often."""
    postings: dict[str, dict[str, int]] = {}
    lengths: dict[str, int] = {}
    for chunk in chunks:
        words = tokenize(chunk.get_content(metadata_mode=MetadataMode.EMBED))
        lengths[chunk.node_id] = len(words)
        for word, count in Counter(words).items():
            postings.setdefault(word, {})[chunk.node_id] = count
    return KeywordIndex(
        postings=postings, 
        lengths=lengths,
        avg_len=sum(lengths.values()) / len(chunks) if chunks else 0.0,
        chunks={chunk.node_id: chunk for chunk in chunks})
