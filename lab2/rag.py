"""Core RAG library for the "Основи здорового харчування" document corpus.

The system works in two phases:
1. Indexing: read documents from docs/, split them into overlapping chunks,
   embed each chunk (multilingual-e5-small) and store it in a persistent
   Chroma collection (rag_db/).
2. Answering: embed the question, retrieve the top-k most similar chunks,
   build a numbered context and ask the Gemini LLM to answer only from it,
   citing the source numbers.
"""

import os
import re
import time

import chromadb
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from sentence_transformers import SentenceTransformer

# Paths are resolved relative to this file, so scripts work from any cwd.
LAB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(LAB_DIR)
DOCS_DIR = os.path.join(LAB_DIR, "docs")
DB_DIR = os.path.join(LAB_DIR, "rag_db")

load_dotenv(os.path.join(ROOT_DIR, ".env"))

EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
DOC_PREFIX = "passage: "
QUERY_PREFIX = "query: "

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM = (
    "Ти — асистент, який відповідає на запитання ЛИШЕ на основі наданого "
    "контексту. Якщо відповіді в контексті немає, напиши: «У наданих "
    "документах немає інформації». Наприкінці вкажи номери використаних "
    "джерел у квадратних дужках. Відповідай українською."
)

# Refusal text (same wording as in SYSTEM); returned without calling the LLM
# when the best chunk is not similar enough to the question.
REFUSAL = "У наданих документах немає інформації."

# Minimal cosine similarity of the best chunk for the question to be answered.
# Calibrated for the "docs_800" collection (multilingual-e5-small):
# see filter_refusal_experiment.py and results/filter_refusal.md.
SCORE_THRESHOLD = 0.794

# Collection the threshold was calibrated on (800-char chunks); used by the chat.
DEFAULT_COLLECTION = "docs_800"

# Lazily created singletons (importing this module stays cheap).
_embedder = None
_llm_client = None
_chroma_client = None
_collections = {}
_bm25_indexes = {}


# ---------- Phase 1: indexing ----------

def split_text(text, chunk_size=600, overlap=100):
    """Split text into overlapping character chunks."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def get_embedder():
    """Return the shared SentenceTransformer model (loaded on first use)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def get_collection(collection_name="docs"):
    """Return a persistent Chroma collection with cosine distance (cached)."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=DB_DIR)
    if collection_name not in _collections:
        _collections[collection_name] = _chroma_client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )
    return _collections[collection_name]


def build_index(folder=DOCS_DIR, chunk_size=600, overlap=100, collection_name="docs"):
    """Chunk all .txt files in folder, embed them and upsert into Chroma."""
    ids, documents, metadatas = [], [], []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            text = f.read()
        for i, chunk in enumerate(split_text(text, chunk_size, overlap)):
            ids.append(f"{name}-{i}")
            documents.append(chunk)
            metadatas.append({"source": name, "chunk": i})

    embeddings = get_embedder().encode(
        [DOC_PREFIX + d for d in documents], normalize_embeddings=True
    )
    collection = get_collection(collection_name)
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )
    print(f"Проіндексовано чанків: {len(ids)}")
    return len(ids)


# ---------- Phase 2: retrieval and answering ----------

def search(question, k=3, collection_name="docs", source=None):
    """Return the top-k chunks most similar to the question.

    source -- optional file name (e.g. "01_proteins.txt"): search only among
    chunks of that file (metadata filter). If the filter matches fewer than k
    chunks, fewer hits are returned; an unknown file name gives [].
    """
    hits = _vector_hits(_embed_query(question), k, collection_name, source)
    for h in hits:
        del h["id"]  # keep the original search() hit format unchanged
    return hits


def _embed_query(question):
    """Normalized e5 query embedding (numpy vector)."""
    return get_embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True)


def _vector_hits(q_emb, k, collection_name, source=None):
    """Vector top-k for an already encoded query (used by search and search_hybrid)."""
    kwargs = {"query_embeddings": [q_emb.tolist()], "n_results": k}
    if source is not None:
        kwargs["where"] = {"source": source}
    res = get_collection(collection_name).query(**kwargs)
    if not res["ids"] or not res["ids"][0]:
        return []
    hits = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                    res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "chunk": meta["chunk"],
            "score": 1 - dist,
            "id": cid,
        })
    return hits


# ---------- Lexical search (BM25) and hybrid search (RRF) ----------

def tokenize(text):
    """Lowercase word tokens (letters, digits, underscore)."""
    return re.findall(r"\w+", text.lower())


def tokenize_stem(text, n=5):
    """tokenize() + crude stemming: every token is cut to its first n characters.

    Ukrainian is highly inflected ("білок" / "білка" / "білки"), and BM25 compares
    words literally; truncating endings makes such forms equal ("біло", "білк"...).
    """
    return [t[:n] for t in tokenize(text)]


def _tokenizer(stem):
    return tokenize if stem is None else (lambda text: tokenize_stem(text, n=stem))


def get_bm25_index(collection_name="docs", stem=None):
    """BM25Okapi index over all chunks of a Chroma collection (cached).

    stem -- None for plain tokenize(), or n for tokenize_stem(text, n).
    Returns dict: ids, texts, metadatas (sorted by id) and bm25.
    """
    key = (collection_name, stem)
    if key not in _bm25_indexes:
        from rank_bm25 import BM25Okapi

        data = get_collection(collection_name).get(include=["documents", "metadatas"])
        order = sorted(range(len(data["ids"])), key=lambda i: data["ids"][i])
        ids = [data["ids"][i] for i in order]
        texts = [data["documents"][i] for i in order]
        metas = [data["metadatas"][i] for i in order]
        tok = _tokenizer(stem)
        _bm25_indexes[key] = {
            "ids": ids,
            "texts": texts,
            "metadatas": metas,
            "bm25": BM25Okapi([tok(t) for t in texts]),
        }
    return _bm25_indexes[key]


def search_bm25(question, k=3, collection_name="docs", source=None, stem=None):
    """Return the top-k chunks by BM25 score, in the same format as search().

    "score" is the BM25 score. Chunks with score <= 0 (no common terms with the
    question) are dropped, so fewer than k hits may be returned. source restricts
    the result to chunks of that file (IDF is still computed over the whole
    collection). stem -- None (exact words) or n (compare first n letters).
    """
    index = get_bm25_index(collection_name, stem)
    scores = index["bm25"].get_scores(_tokenizer(stem)(question))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], index["ids"][i]))
    hits = []
    for i in order:
        if scores[i] <= 0 or len(hits) == k:
            break
        meta = index["metadatas"][i]
        if source is not None and meta["source"] != source:
            continue
        hits.append({
            "text": index["texts"][i],
            "source": meta["source"],
            "chunk": meta["chunk"],
            "score": float(scores[i]),
            "id": index["ids"][i],
        })
    return hits


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion of several ranked lists of chunk ids.

    score(id) = sum over lists of 1 / (k + position), position is 1-based.
    Returns a list of (id, score) sorted by descending score (ties: by id).
    """
    scores = {}
    for ranking in rank_lists:
        for position, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def search_hybrid(question, k=3, collection_name="docs", source=None, stem=None,
                  candidates=20):
    """Hybrid search: top-`candidates` of vector search and of BM25 fused by RRF.

    Returns top-k hits in the search() format, where "score" is the RRF score
    (NOT comparable with cosine similarity), plus:
      "vector_score" -- cosine similarity of the chunk to the question (computed
                        for every returned chunk, also if it came only from BM25;
                        use the best vector_score for the refusal threshold),
      "ranks"        -- {"vector": r or None, "bm25": r or None} positions in the
                        candidate lists (1-based).
    """
    q_emb = _embed_query(question)
    vec_hits = _vector_hits(q_emb, candidates, collection_name, source)
    bm25_hits = search_bm25(question, k=candidates, collection_name=collection_name,
                            source=source, stem=stem)
    vec_ids = [h["id"] for h in vec_hits]
    bm25_ids = [h["id"] for h in bm25_hits]
    fused = rrf([vec_ids, bm25_ids])[:k]

    by_id = {h["id"]: h for h in bm25_hits}
    by_id.update({h["id"]: h for h in vec_hits})
    vec_score = {h["id"]: h["score"] for h in vec_hits}
    missing = [cid for cid, _ in fused if cid not in vec_score]
    if missing:
        got = get_collection(collection_name).get(ids=missing, include=["embeddings"])
        for cid, emb in zip(got["ids"], got["embeddings"]):
            vec_score[cid] = float(np.dot(np.asarray(emb), q_emb))

    hits = []
    for cid, score in fused:
        h = by_id[cid]
        hits.append({
            "text": h["text"],
            "source": h["source"],
            "chunk": h["chunk"],
            "score": score,
            "id": cid,
            "vector_score": vec_score[cid],
            "ranks": {
                "vector": vec_ids.index(cid) + 1 if cid in vec_ids else None,
                "bm25": bm25_ids.index(cid) + 1 if cid in bm25_ids else None,
            },
        })
    return hits


def get_llm_client():
    """Return the shared Gemini client; requires GEMINI_API_KEY."""
    global _llm_client
    if _llm_client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY не задано у файлі .env")
        _llm_client = genai.Client(api_key=api_key)
    return _llm_client


def generate(user_text, max_attempts=3, base_delay=15):
    """Call Gemini once; retry only on rate-limit (429) or overload (503)."""
    client = get_llm_client()
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=user_text,
                config={"system_instruction": SYSTEM},
            )
            return response.text
        except genai_errors.APIError as e:
            if e.code not in (429, 503) or attempt == max_attempts:
                raise
            delay = base_delay * attempt
            print(f"Gemini повернув {e.code}, повтор через {delay} с "
                  f"(спроба {attempt}/{max_attempts})")
            time.sleep(delay)


def answer(question, k=3, collection_name="docs", source=None,
           threshold=SCORE_THRESHOLD, method="vector"):
    """Retrieve context for the question and ask the LLM. Returns (text, hits).

    method -- "vector" (search) or "hybrid" (search_hybrid: vector + BM25, RRF).
    Safeguard 1: if nothing is found or the best cosine similarity is below
    threshold, return REFUSAL without calling the LLM (threshold=None disables
    this). For "hybrid" the RRF score is not comparable with cosine similarity,
    so the best "vector_score" among the hits is compared instead.
    Safeguard 2: SYSTEM tells the LLM to refuse if the context has no answer.
    Each call is a single stateless LLM request: no conversation history is sent.
    """
    if method == "vector":
        hits = search(question, k=k, collection_name=collection_name, source=source)
    elif method == "hybrid":
        hits = search_hybrid(question, k=k, collection_name=collection_name,
                             source=source)
    else:
        raise ValueError(f"unknown method: {method!r} (expected 'vector' or 'hybrid')")
    if not hits or (threshold is not None and best_similarity(hits) < threshold):
        return REFUSAL, hits
    context = "\n\n".join(
        f"[{i}] (джерело: {h['source']})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    )
    user_text = f"Контекст:\n{context}\n\nЗапитання: {question}"
    return generate(user_text), hits


def best_similarity(hits):
    """Best cosine similarity among hits of search() or search_hybrid() (None if empty)."""
    if not hits:
        return None
    if "vector_score" in hits[0]:
        return max(h["vector_score"] for h in hits)
    return hits[0]["score"]
