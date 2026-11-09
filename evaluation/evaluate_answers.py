
import json
import sys
import time
from pathlib import Path

# Ensure the project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import adaptive_rag


DATASET_PATH = PROJECT_ROOT / "evaluation" / "answer_quality_dataset.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "answer_quality_results.json"


def evaluate_answers():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    print("=" * 60)
    print("       ADAPTIVERAG ANSWER QUALITY EVALUATION")
    print("=" * 60)
    print(f"Total test queries: {len(dataset)}")

    for index, item in enumerate(dataset, start=1):
        query = item["query"]

        print(f"\n[{index}/{len(dataset)}] Evaluating: {query}")

        try:
            start_time = time.perf_counter()

            result = adaptive_rag(query, verbose=False)

            elapsed = time.perf_counter() - start_time

            retrieved_evidence = [
                {
                    "source": chunk["source"],
                    "content": chunk["content"],
                    "similarity": chunk["similarity"]
                }
                for chunk in result["retrieved_chunks"]
            ]

            record = {
                "query": query,
                "type": item["type"],
                "expected_facts": item["expected_facts"],
                "category": result["category"],
                "retrieval_attempted": result["retrieval_attempted"],
                "retrieved_sources": result["retrieved_sources"],
                "retrieved_evidence": retrieved_evidence,
                "answer": result["answer"],
                "retrieval_latency_ms": round(
                    result["retrieval_latency_ms"], 2
                ),
                "generation_latency_ms": round(
                    result["generation_latency_ms"], 2
                ),
                "total_latency_ms": round(
                    result["total_latency_ms"], 2
                ),
                "evaluation_runtime_seconds": round(elapsed, 2),
                "error": None
            }

            print("Category:", result["category"])
            print("Retrieved sources:", result["retrieved_sources"])
            print("Answer:", result["answer"][:250].replace("\n", " "))
            print(f"Latency: {result['total_latency_ms']:.2f} ms")

        except Exception as error:
            record = {
                "query": query,
                "type": item["type"],
                "expected_facts": item["expected_facts"],
                "answer": None,
                "retrieved_sources": [],
                "retrieved_evidence": [],
                "error": str(error)
            }

            print("ERROR:", error)

        results.append(record)

        # Save after every query so completed work is not lost
        with open(RESULTS_PATH, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

    successful = sum(1 for item in results if item.get("error") is None)
    failed = len(results) - successful

    print("\n" + "=" * 60)
    print("EVALUATION COLLECTION COMPLETE")
    print("=" * 60)
    print("Total queries:", len(results))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    evaluate_answers()
