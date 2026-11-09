
import json
import time
from pathlib import Path

from src.question_analyzer import analyze_question


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "requirement_quality_dataset.json"
RESULTS_PATH = BASE_DIR / "requirement_quality_results.json"


def evaluate():

    # Load evaluation dataset
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    successful = 0
    failed = 0
    total_latency = 0

    results = []

    print("\nREQUIREMENT QUALITY EVALUATION")
    print("=" * 65)

    for index, item in enumerate(dataset, start=1):

        query = item["query"]
        expected_type = item["expected_type"]
        expected_requirements = item["expected_requirements"]

        print(f"\n[{index}/{len(dataset)}] {query}")
        print("-" * 65)

        start_time = time.perf_counter()

        try:
            # Analyze question
            result = analyze_question(query)

            # Calculate latency
            latency = time.perf_counter() - start_time

            total_latency += latency
            successful += 1

            # Store results
            results.append({
                "id": item["id"],
                "query": query,
                "expected_type": expected_type,
                "predicted_type": result["question_type"],
                "expected_requirements": expected_requirements,
                "generated_requirements": result["requirements"],
                "requirement_count": len(result["requirements"]),
                "type_correct": (
                    result["question_type"] == expected_type
                ),
                "latency_seconds": round(latency, 3),
                "status": "SUCCESS"
            })

            # Display question type
            print(f"Expected type: {expected_type}")
            print(f"Predicted type: {result['question_type']}")

            # Display expected requirements
            print("\nEXPECTED REQUIREMENTS:")

            for i, requirement in enumerate(
                expected_requirements, start=1
            ):
                print(f"{i}. {requirement}")

            # Display generated requirements
            print("\nGENERATED REQUIREMENTS:")

            for i, requirement in enumerate(
                result["requirements"], start=1
            ):
                print(f"{i}. {requirement}")

            print(f"\nExpected count: {len(expected_requirements)}")
            print(f"Generated count: {len(result['requirements'])}")
            print(
                f"Type correct: "
                f"{result['question_type'] == expected_type}"
            )
            print(f"Latency: {latency:.2f} seconds")

        except Exception as error:

            failed += 1

            results.append({
                "id": item["id"],
                "query": query,
                "status": "FAILED",
                "error": str(error)
            })

            print("EVALUATION FAILED:", error)

    # Evaluation summary
    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total questions: {len(dataset)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if successful:
        print(
            f"Average latency: "
            f"{total_latency / successful:.2f} seconds"
        )

        type_correct_count = sum(
            1 for result in results
            if result.get("type_correct") is True
        )

        print(
            f"Question type accuracy: "
            f"{type_correct_count / successful * 100:.2f}%"
        )

    # Save results
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nResults saved to: {RESULTS_PATH}")

    print(
        "\nNote: Requirement quality still requires "
        "manual assessment."
    )


if __name__ == "__main__":
    evaluate()
