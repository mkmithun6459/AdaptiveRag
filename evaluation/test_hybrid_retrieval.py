
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_retriever import hybrid_retrieve


queries = [
    "Explain ACID properties",
    "Why does RAG reduce hallucinations?",
    "What is Python?",
    "What is quantum computing?",
    "What is a Linux process?",
    "Explain the TCP handshake"
]


for query in queries:
    print("\n" + "=" * 70)
    print("QUERY:", query)

    results = hybrid_retrieve(query, top_k=5)

    for rank, item in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Source:", item["source"])
        print("Similarity:", round(item["similarity"], 4))
        print("Hybrid score:", round(item["hybrid_score"], 5))
        print("Keyword coverage:", round(item["keyword_coverage"], 5))
        print("Content:", item["content"][:250])
