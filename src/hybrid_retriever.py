
import math
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

COLLECTION_NAME = "adaptive_rag"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RRF_K = 60

_model = None
_collection = None


# ============================================================
# INITIALIZATION
# ============================================================

def initialize():
    global _model, _collection

    if _model is None:
        print("Loading embedding model...")
        _model = SentenceTransformer(MODEL_NAME)

    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        _collection = client.get_collection(
            name=COLLECTION_NAME
        )

    return _collection


# ============================================================
# TEXT PROCESSING
# ============================================================

STOPWORDS = {
    "what", "is", "are", "the", "a", "an",
    "of", "in", "on", "to", "for", "and",
    "or", "how", "why", "does", "do",
    "explain", "tell", "me", "about",
    "with", "from", "by", "can", "could"
}


def tokenize(text):
    tokens = re.findall(
        r"\b[a-z0-9]+\b",
        text.lower()
    )

    return [
        token for token in tokens
        if token not in STOPWORDS
    ]


def keyword_coverage(query, content):
    query_terms = set(tokenize(query))
    content_terms = set(tokenize(content))

    if not query_terms:
        return 0.0

    matched_terms = query_terms.intersection(
        content_terms
    )

    return len(matched_terms) / len(query_terms)


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def bm25_search(query, documents, top_k=5):
    """
    Return document indices and BM25 scores,
    ranked from highest to lowest.
    """

    tokenized_docs = [
        tokenize(doc["content"])
        for doc in documents
    ]

    query_tokens = tokenize(query)

    total_docs = len(tokenized_docs)

    if total_docs == 0 or not query_tokens:
        return []

    doc_lengths = [
        len(tokens)
        for tokens in tokenized_docs
    ]

    average_length = (
        sum(doc_lengths) / total_docs
    )

    document_frequency = {}

    for tokens in tokenized_docs:
        for term in set(tokens):
            document_frequency[term] = (
                document_frequency.get(term, 0) + 1
            )

    k1 = 1.5
    b = 0.75

    scores = []

    for index, tokens in enumerate(tokenized_docs):

        term_frequency = {}

        for term in tokens:
            term_frequency[term] = (
                term_frequency.get(term, 0) + 1
            )

        score = 0.0
        doc_length = doc_lengths[index]

        for term in query_tokens:

            frequency = term_frequency.get(
                term, 0
            )

            if frequency == 0:
                continue

            df = document_frequency.get(
                term, 0
            )

            idf = math.log(
                1 + (
                    total_docs - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b
                + b * doc_length / max(average_length, 1)
            )

            score += idf * (
                frequency * (k1 + 1)
                / denominator
            )

        scores.append((index, score))

    scores.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return [
        (index, score)
        for index, score in scores[:top_k]
        if score > 0
    ]


# ============================================================
# HYBRID RETRIEVAL
# ============================================================

def hybrid_retrieve(query, top_k=5):
    """
    Combine dense vector retrieval and BM25
    using Reciprocal Rank Fusion (RRF).
    """

    collection = initialize()

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # --------------------------------------------------------
    # LOAD DOCUMENTS
    # --------------------------------------------------------

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for content, metadata in zip(
        stored["documents"],
        stored["metadatas"]
    ):

        documents.append({
            "content": content,
            "source": metadata["source"]
        })

    # --------------------------------------------------------
    # DENSE VECTOR RETRIEVAL
    # --------------------------------------------------------

    query_embedding = _model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    dense_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=total_chunks,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    dense_ranking = []

    for content, metadata, distance in zip(
        dense_results["documents"][0],
        dense_results["metadatas"][0],
        dense_results["distances"][0]
    ):

        dense_ranking.append({
            "content": content,
            "source": metadata["source"],
            "similarity": 1 - distance
        })

    # --------------------------------------------------------
    # RECIPROCAL RANK FUSION INITIALIZATION
    # --------------------------------------------------------

    fused_scores = {}

    bm25_score_lookup = {}

    # --------------------------------------------------------
    # DENSE RANK FUSION
    # --------------------------------------------------------

    for rank, item in enumerate(
        dense_ranking,
        start=1
    ):

        key = item["content"]

        fused_scores[key] = (
            fused_scores.get(key, 0)
            + 1 / (RRF_K + rank)
        )

    # --------------------------------------------------------
    # BM25 RETRIEVAL
    # --------------------------------------------------------

    bm25_results = bm25_search(
        query,
        documents,
        top_k=total_chunks
    )

    for rank, (index, bm25_score) in enumerate(
        bm25_results,
        start=1
    ):

        key = documents[index]["content"]

        bm25_score_lookup[key] = bm25_score

        fused_scores[key] = (
            fused_scores.get(key, 0)
            + 1 / (RRF_K + rank)
        )

    # --------------------------------------------------------
    # PREPARE LOOKUP
    # --------------------------------------------------------

    dense_lookup = {
        item["content"]: item
        for item in dense_ranking
    }

    ranked = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # --------------------------------------------------------
    # BUILD FINAL RESULTS
    # --------------------------------------------------------

    results = []

    for content, hybrid_score in ranked[:top_k]:

        item = dense_lookup[content]

        results.append({

            "content": content,

            "source": item["source"],

            "similarity": item["similarity"],

            "hybrid_score": hybrid_score,

            "bm25_score": bm25_score_lookup.get(
                content, 0.0
            ),

            "keyword_coverage": keyword_coverage(
                query,
                content
            )

        })

    return results
