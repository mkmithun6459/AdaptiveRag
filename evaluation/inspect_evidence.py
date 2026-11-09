import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_retriever import hybrid_retrieve

queries = [
    "What is the difference between stack and heap memory in C++?",
    "Explain SQL joins.",
    "Explain the TCP handshake.",
    "Explain pointers in C++.",
    "What are database transactions?",
    "What is the difference between TCP and UDP?",
    "Explain ACID properties."
]

for query in queries:
    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    results = hybrid_retrieve(query, top_k=3)

    if not results:
        print("No results found.")
        continue

    for rank, item in enumerate(results, start=1):
        print(f"\n--- RANK {rank} ---")
        print("SOURCE:", item["source"])
        print("DENSE SIMILARITY:", round(item["similarity"], 4))
        print("BM25 SCORE:", round(item["bm25_score"], 4))
        print("KEYWORD COVERAGE:", round(item["keyword_coverage"], 3))

        print("\nRETRIEVED CONTENT:\n")
        print(item["content"])