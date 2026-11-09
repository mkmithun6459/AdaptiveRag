
import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the Hybrid Retriever
from src.hybrid_retriever import hybrid_retrieve


# Questions used to inspect retrieval quality
queries = [
    "What is the difference between stack and heap memory in C++?",
    "Explain pointers in C++.",
    "Explain Python's Global Interpreter Lock.",
    "Explain Python memory management.",
    "What is the difference between Java and C++?",
    "What is the OSI model?",
    "Explain all seven OSI layers and their functions.",
    "Explain database normalization.",
    "Why do database indexes improve query performance?"
]


def inspect_retrieval():
    print("\n" + "=" * 90)
    print("             ADAPTIVERAG - RETRIEVAL INSPECTION")
    print("=" * 90)

    for query_number, query in enumerate(queries, start=1):

        print("\n" + "=" * 90)
        print(f"QUERY {query_number}: {query}")
        print("=" * 90)

        # Retrieve the top 3 relevant chunks
        results = hybrid_retrieve(query, top_k=3)

        if not results:
            print("\nNo relevant chunks retrieved.")
            continue

        for rank, item in enumerate(results, start=1):

            print(f"\n--- RANK {rank} ---")
            print(f"SOURCE: {item.get('source', 'Unknown')}")
            print(
                "DENSE SIMILARITY:",
                round(item.get("similarity", 0), 4)
            )
            print(
                "BM25 SCORE:",
                round(item.get("bm25_score", 0), 4)
            )
            print(
                "HYBRID SCORE:",
                round(item.get("hybrid_score", 0), 6)
            )
            print(
                "KEYWORD COVERAGE:",
                round(item.get("keyword_coverage", 0), 4)
            )

            print("\nRETRIEVED CONTENT:")
            print(item.get("content", "No content available"))

        print("\n" + "-" * 90)


if __name__ == "__main__":
    inspect_retrieval()
