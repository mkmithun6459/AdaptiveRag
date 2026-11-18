
import json
import time
from pathlib import Path

from evaluation.evaluate_hybrid import PROJECT_ROOT
from src.question_analyzer import analyze_question


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "requirement_generation_v3.json"

OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "requirement_generation_v3_prompt_v3_results.json"


def run_benchmark():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    print("\nREQUIREMENT GENERATION BENCHMARK")
    print("=" * 70)

    for item in dataset:
        query = item["query"]

        print(f"\nID: {item['id']}")
        print("QUESTION:", query)

        start_time = time.perf_counter()

        try:
            analysis = analyze_question(query)

            latency = time.perf_counter() - start_time

            result = {
                "id": item["id"],
                "query": query,
                "expected_type": item["expected_type"],
                "predicted_type": analysis["question_type"],
                "expected_requirements": item["expected_requirements"],
                "generated_requirements": analysis["requirements"],
                "discarded_requirement_count": analysis[
                    "discarded_requirement_count"
                ],
                "latency_seconds": round(latency, 3),
                "status": "SUCCESS"
            }

            print("TYPE:", result["predicted_type"])
            print("REQUIREMENTS:")

            for requirement in result["generated_requirements"]:
                print("-", requirement)

            print("LATENCY:", result["latency_seconds"], "seconds")

        except Exception as error:
            latency = time.perf_counter() - start_time

            result = {
                "id": item["id"],
                "query": query,
                "expected_type": item["expected_type"],
                "expected_requirements": item["expected_requirements"],
                "generated_requirements": [],
                "latency_seconds": round(latency, 3),
                "status": "FAILED",
                "error": str(error)
            }

            print("ERROR:", error)

        results.append(result)

    successful = [
        result for result in results
        if result["status"] == "SUCCESS"
    ]

    type_correct = sum(
        result["predicted_type"] == result["expected_type"]
        for result in successful
    )

    average_latency = (
        sum(result["latency_seconds"] for result in successful)
        / len(successful)
        if successful else 0
    )

    output = {
        "dataset": "requirement_generation_v3",
        "total_questions": len(dataset),
        "successful": len(successful),
        "failed": len(dataset) - len(successful),
        "classification_accuracy": (
            round(type_correct / len(successful) * 100, 2)
            if successful else 0
        ),
        "average_latency_seconds": round(average_latency, 3),
        "results": results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print("Total questions:", len(dataset))
    print("Successful:", len(successful))
    print("Failed:", len(dataset) - len(successful))
    print("Classification accuracy:", output["classification_accuracy"], "%")
    print("Average latency:", output["average_latency_seconds"], "seconds")
    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_benchmark()
