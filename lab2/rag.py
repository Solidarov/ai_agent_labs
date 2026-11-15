"""Core RAG library for lab 2 ("Основи здорового харчування").

The system works in two phases:
1. Indexing: read documents from docs/, split them into overlapping chunks,
   embed each chunk (multilingual-e5-small) and store it in a persistent
   Chroma collection (rag_db/).
2. Answering: embed the question, retrieve the top-k most similar chunks,
   build a numbered context and ask the Gemini LLM to answer only from it,
   citing the source numbers.
"""

import os
import time

import chromadb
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
# Calibrated in step 6 for the "docs_800" collection (multilingual-e5-small):
# see step6_filter_refusal.py and results/step6_filter_refusal.md.
SCORE_THRESHOLD = 0.794

# Lazily created singletons (importing this module stays cheap).
_embedder = None
_llm_client = None
_chroma_client = None
_collections = {}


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
    q_emb = get_embedder().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    kwargs = {"query_embeddings": [q_emb.tolist()], "n_results": k}
    if source is not None:
        kwargs["where"] = {"source": source}
    res = get_collection(collection_name).query(**kwargs)
    if not res["ids"] or not res["ids"][0]:
        return []
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "chunk": meta["chunk"],
            "score": 1 - dist,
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
           threshold=SCORE_THRESHOLD):
    """Retrieve context for the question and ask the LLM. Returns (text, hits).

    Safeguard 1: if nothing is found or the best score is below threshold,
    return REFUSAL without calling the LLM (threshold=None disables this).
    Safeguard 2: SYSTEM tells the LLM to refuse if the context has no answer.
    """
    hits = search(question, k=k, collection_name=collection_name, source=source)
    if not hits or (threshold is not None and hits[0]["score"] < threshold):
        return REFUSAL, hits
    context = "\n\n".join(
        f"[{i}] (джерело: {h['source']})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    )
    user_text = f"Контекст:\n{context}\n\nЗапитання: {question}"
    return generate(user_text), hits
