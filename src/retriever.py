
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_DIR / "data" / "chroma"

COLLECTION_NAME = "adaptive_rag"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MIN_SIMILARITY = 0.35

_model = None
_collection = None


def initialize_retriever():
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


def retrieve(query, top_k=3, apply_threshold=True):
    collection = initialize_retriever()

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    query_embedding = _model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_chunks),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for i, document in enumerate(results["documents"][0]):
        distance = results["distances"][0][i]

        retrieved_chunks.append({
            "content": document,
            "source": results["metadatas"][0][i]["source"],
            "distance": distance,
            "similarity": 1 - distance
        })

    if not apply_threshold:
        return retrieved_chunks

    return [
        chunk for chunk in retrieved_chunks
        if chunk["similarity"] >= MIN_SIMILARITY
    ]


if __name__ == "__main__":
    query = "How does Java execute programs?"

    print("\nFiltered results:")
    filtered = retrieve(query, top_k=3)

    for index, result in enumerate(filtered, 1):
        print(
            f"{index}. {result['source']} "
            f"(similarity: {result['similarity']:.4f})"
        )

    print("\nUnfiltered results:")
    unfiltered = retrieve(
        query,
        top_k=3,
        apply_threshold=False
    )

    for index, result in enumerate(unfiltered, 1):
        print(
            f"{index}. {result['source']} "
            f"(similarity: {result['similarity']:.4f})"
        )
