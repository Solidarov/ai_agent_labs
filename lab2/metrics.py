"""Retrieval evaluation helpers for lab 2.

Every function takes a search function `search_fn(question, k)` that returns a
list of hits (dicts with at least "text"; "source" is used if present), so the
same code can evaluate vector search, BM25 or hybrid search.

Hit criterion: a question is a hit at k if the key phrase is contained
(test_data.contains_phrase) in at least one of the top-k chunks.
"""

from test_data import contains_phrase


def first_hit_rank(hits, phrase):
    """Return the 1-based rank of the first hit containing phrase, else None."""
    for rank, hit in enumerate(hits, 1):
        if contains_phrase(hit["text"], phrase):
            return rank
    return None


def recall_at_k(tests, search_fn, k=3):
    """Share of tests whose key phrase is found in the top-k chunks."""
    found_count = 0
    for t in tests:
        hits = search_fn(t["question"], k)
        if any(contains_phrase(h["text"], t["phrase"]) for h in hits):
            found_count += 1
    return found_count / len(tests)


def evaluate(tests, search_fn, k=3):
    """Run search_fn once per test and return per-question details.

    Each row: id, type, phrase, rank (1-based within top-k, or None),
    hit (bool), sources (top-k source names), lengths (top-k chunk lengths).
    Metrics for any k' <= k can be derived from the rows (see recall_from_rows).
    """
    rows = []
    for t in tests:
        hits = search_fn(t["question"], k)
        rank = first_hit_rank(hits, t["phrase"])
        rows.append(
            {
                "id": t["id"],
                "type": t["type"],
                "phrase": t["phrase"],
                "rank": rank,
                "hit": rank is not None,
                "sources": [h.get("source") for h in hits],
                "lengths": [len(h["text"]) for h in hits],
            }
        )
    return rows


def recall_from_rows(rows, k):
    """Recall@k from evaluate() rows (k must not exceed the k used there)."""
    if not rows:
        return 0.0
    return sum(1 for r in rows if r["rank"] is not None and r["rank"] <= k) / len(rows)


def mrr(tests, search_fn, k=10):
    """Mean Reciprocal Rank@k: mean of 1/rank of the first chunk containing
    the key phrase within top-k (0 if it is not there)."""
    total = 0.0
    for t in tests:
        hits = search_fn(t["question"], k)
        rank = first_hit_rank(hits, t["phrase"])
        if rank is not None:
            total += 1 / rank
    return total / len(tests)


def mrr_from_rows(rows):
    """MRR from evaluate() rows (MRR@k for the k used in evaluate)."""
    if not rows:
        return 0.0
    return sum(1 / r["rank"] for r in rows if r["rank"] is not None) / len(rows)
