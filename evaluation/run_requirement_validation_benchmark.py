import json
import time
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.question_analyzer import analyze_question
from src.requirement_validator import validate_requirement_coverage

DATASET_PATH = ROOT / "evaluation/datasets/requirement_validation_v1.json"
OUTPUT_PATH = ROOT / "evaluation/requirement_validation_v1_results.json"


def run_benchmark():
    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    results = []

    print("\nREQUIREMENT VALIDATION BENCHMARK")
    print("=" * 75)

    for case in dataset["cases"]:
        case_id = case["id"]
        query = case["query"]
        question_type = case["question_type"]
        concepts = case["ground_truth_concepts"]

        print(f"\n[{case_id}] {query}")
        print("-" * 75)

        # Stage 1: Initial requirement generation
        generation_start = time.perf_counter()

        try:
            analysis = analyze_question(query)
            generation_latency = time.perf_counter() - generation_start

            baseline_requirements = analysis["requirements"]
            predicted_type = analysis["question_type"]

            # Stage 2: Requirement validation and refinement
            validation_start = time.perf_counter()

            validation = validate_requirement_coverage(
                query=query,
                requirements=baseline_requirements,
                question_type=predicted_type
            )

            validation_latency = time.perf_counter() - validation_start

            final_requirements = validation["final_requirements"]

            result = {
                "id": case_id,
                "query": query,
                "expected_question_type": question_type,
                "predicted_question_type": predicted_type,
                "ground_truth_concepts": concepts,
                "baseline_requirements": baseline_requirements,
                "validation_status": validation["status"],
                "coverage_analysis": validation["coverage_analysis"],
                "missing_aspects": validation["missing_aspects"],
                "additional_requirements": validation["additional_requirements"],
                "final_requirements": final_requirements,
                "changed": validation["changed"],
                "generation_latency_seconds": round(
                    generation_latency, 3
                ),
                "validation_latency_seconds": round(
                    validation_latency, 3
                ),
                "total_latency_seconds": round(
                    generation_latency + validation_latency, 3
                ),
                "status": (
                    "SUCCESS"
                    if validation["status"] != "ERROR"
                    else "VALIDATION_ERROR"
                ),
                "reason": validation["reason"]
            }

            print("BASELINE REQUIREMENTS:")
            for item in baseline_requirements:
                print(" -", item)

            print("\nVALIDATION STATUS:", validation["status"])

            print("\nADDITIONAL REQUIREMENTS:")
            for item in validation["additional_requirements"]:
                print(" +", item)

            print("\nFINAL REQUIREMENT COUNT:", len(final_requirements))
            print("GENERATION LATENCY:", result["generation_latency_seconds"])
            print("VALIDATION LATENCY:", result["validation_latency_seconds"])
            print("TOTAL LATENCY:", result["total_latency_seconds"])

        except Exception as error:
            result = {
                "id": case_id,
                "query": query,
                "ground_truth_concepts": concepts,
                "status": "FAILED",
                "error": str(error)
            }

            print("ERROR:", error)

        results.append(result)

    successful = [
        item for item in results
        if item["status"] == "SUCCESS"
    ]

    validation_errors = [
        item for item in results
        if item["status"] == "VALIDATION_ERROR"
    ]

    failed = [
        item for item in results
        if item["status"] == "FAILED"
    ]

    def average(items, key):
        values = [item[key] for item in items if key in item]
        return round(sum(values) / len(values), 3) if values else 0

    summary = {
        "dataset": dataset["dataset"],
        "total_questions": len(dataset["cases"]),
        "successful": len(successful),
        "validation_errors": len(validation_errors),
        "failed": len(failed),
        "average_generation_latency_seconds": average(
            successful, "generation_latency_seconds"
        ),
        "average_validation_latency_seconds": average(
            successful, "validation_latency_seconds"
        ),
        "average_total_latency_seconds": average(
            successful, "total_latency_seconds"
        ),
        "results": results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)
    print("Total questions:", summary["total_questions"])
    print("Successful:", summary["successful"])
    print("Validation errors:", summary["validation_errors"])
    print("Failed:", summary["failed"])
    print(
        "Average generation latency:",
        summary["average_generation_latency_seconds"], "seconds"
    )
    print(
        "Average validation latency:",
        summary["average_validation_latency_seconds"], "seconds"
    )
    print(
        "Average total latency:",
        summary["average_total_latency_seconds"], "seconds"
    )
    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_benchmark()
