"""Zero-dependency Okapi BM25 lexical scorer for hybrid multimodal retrieval."""

import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BM25_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, removing common stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _BM25_STOPWORDS]


def bm25_score_documents(
    query: str,
    documents: dict[str, str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """Score documents against query using non-negative Okapi BM25."""
    query_terms = tokenize_bm25(query)
    if not query_terms or not documents:
        return {}

    tokenized_docs = {doc_id: tokenize_bm25(text) for doc_id, text in documents.items()}
    non_empty_lens = [len(tokens) for tokens in tokenized_docs.values() if tokens]
    if not non_empty_lens:
        return {}

    n_docs = len(tokenized_docs)
    avgdl = sum(non_empty_lens) / len(non_empty_lens)

    doc_freqs: dict[str, int] = {}
    unique_query_terms = set(query_terms)
    for tokens in tokenized_docs.values():
        token_set = set(tokens)
        for term in unique_query_terms:
            if term in token_set:
                doc_freqs[term] = doc_freqs.get(term, 0) + 1

    scores: dict[str, float] = {}
    for doc_id, tokens in tokenized_docs.items():
        if not tokens:
            continue
        tf_counts: dict[str, int] = {}
        for tok in tokens:
            if tok in unique_query_terms:
                tf_counts[tok] = tf_counts.get(tok, 0) + 1
        if not tf_counts:
            continue

        doc_len = len(tokens)
        norm_len = 1.0 - b + b * (doc_len / avgdl)
        total = 0.0
        for term in query_terms:
            tf = tf_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            total += idf * ((tf * (k1 + 1.0)) / (tf + k1 * norm_len))
        if total > 0.0:
            scores[doc_id] = total

    return scores
