
import json
import statistics
from pathlib import Path

from src.retriever import retrieve

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "evaluation" / "retrieval_dataset.json"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_query(item):
    query = item["query"]
    expected_sources = set(item["expected_sources"])

    results = retrieve(query, top_k=3, apply_threshold=False)

    retrieved_sources = list(dict.fromkeys(
    result["source"] for result in results
    ))

    relevant_ranks = [
        rank
        for rank, source in enumerate(retrieved_sources, start=1)
        if source in expected_sources
    ]

    hit_at_1 = bool(
        relevant_ranks and relevant_ranks[0] == 1
    )

    hit_at_3 = bool(relevant_ranks)

    reciprocal_rank = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0
    )

    return {
        "query": query,
        "expected_sources": sorted(expected_sources),
        "retrieved_sources": retrieved_sources,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "reciprocal_rank": reciprocal_rank,
    }


def main():
    dataset = load_dataset()

    answerable = [
        item for item in dataset
        if item["type"] == "answerable"
    ]

    results = [
        evaluate_query(item)
        for item in answerable
    ]

    total = len(results)

    hit_at_1 = sum(
        result["hit_at_1"] for result in results
    ) / total

    hit_at_3 = sum(
        result["hit_at_3"] for result in results
    ) / total

    mrr = statistics.mean(
        result["reciprocal_rank"] for result in results
    )

    print("\n" + "=" * 50)
    print("       ADAPTIVERAG RETRIEVAL EVALUATION")
    print("=" * 50)

    print(f"Answerable queries: {total}")
    print(f"Hit@1: {hit_at_1 * 100:.2f}%")
    print(f"Hit@3: {hit_at_3 * 100:.2f}%")
    print(f"MRR:   {mrr:.4f}")

    print("\nDetailed results:")

    for result in results:
        status = "PASS" if result["hit_at_3"] else "MISS"

        print(f"\n[{status}] {result['query']}")
        print("Expected:", result["expected_sources"])
        print("Retrieved:", result["retrieved_sources"])

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
