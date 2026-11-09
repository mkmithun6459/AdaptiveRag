
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_retriever import hybrid_retrieve


DATASET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_dataset.json"

TOP_K = 5


def evaluate():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    answerable = [
        item for item in dataset
        if item["type"] == "answerable"
    ]

    unanswerable = [
        item for item in dataset
        if item["type"] == "unanswerable"
    ]

    conversational = [
        item for item in dataset
        if item["type"] == "conversational"
    ]

    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks = []

    print("=" * 75)
    print("HYBRID RETRIEVAL EVALUATION")
    print("=" * 75)

    for index, item in enumerate(answerable, start=1):
        query = item["query"]
        expected_sources = set(item["expected_sources"])

        results = hybrid_retrieve(query, top_k=TOP_K)

        # Remove duplicate sources while preserving ranking
        ranked_sources = []

        for result in results:
            source = result["source"]

            if source not in ranked_sources:
                ranked_sources.append(source)

        first_rank = None

        for rank, source in enumerate(ranked_sources, start=1):
            if source in expected_sources:
                first_rank = rank
                break

        if first_rank == 1:
            hits_at_1 += 1

        if first_rank is not None and first_rank <= 3:
            hits_at_3 += 1

        reciprocal_ranks.append(
            1 / first_rank if first_rank else 0
        )

        print(f"\n{index}. {query}")
        print("Expected:", sorted(expected_sources))
        print("Retrieved:", ranked_sources)
        print("First relevant rank:", first_rank)

    total = len(answerable)

    hit_at_1 = hits_at_1 / total if total else 0
    hit_at_3 = hits_at_3 / total if total else 0

    mrr = (
        sum(reciprocal_ranks) / total
        if total else 0
    )

    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)

    print(f"Total answerable queries: {total}")
    print(f"Hit@1: {hit_at_1:.2%} ({hits_at_1}/{total})")
    print(f"Hit@3: {hit_at_3:.2%} ({hits_at_3}/{total})")
    print(f"MRR: {mrr:.4f}")

    print("\nAdditional dataset counts:")
    print(f"Unanswerable queries: {len(unanswerable)}")
    print(f"Conversational queries: {len(conversational)}")

    print("\nUnanswerable query diagnostic:")

    for item in unanswerable:
        results = hybrid_retrieve(item["query"], top_k=TOP_K)

        print(f"\nQuery: {item['query']}")

        if results:
            top = results[0]

            print("Top candidate:", top["source"])
            print("Dense similarity:", round(top["similarity"], 4))
            print("BM25 score:", round(top["bm25_score"], 4))
            print("Hybrid score:", round(top["hybrid_score"], 5))
            print("Keyword coverage:", round(top["keyword_coverage"], 3))
        else:
            print("No candidates returned")


if __name__ == "__main__":
    evaluate()
