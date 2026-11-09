
import json
import time
from pathlib import Path

from src.question_analyzer import analyze_question


PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "evaluation" /
    "evidence_sufficiency_dataset.json"
)

RESULT_PATH = (
    PROJECT_DIR / "evaluation" /
    "question_analyzer_results.json"
)


def evaluate_analyzer():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []
    successful = 0
    failed = 0
    total_requirements = 0
    total_time = 0

    print("\nQUESTION REQUIREMENT ANALYZER EVALUATION")
    print("=" * 65)

    for index, item in enumerate(dataset, start=1):

        query = item["query"]

        print(f"\n[{index}/{len(dataset)}] {query}")

        start_time = time.perf_counter()

        try:
            analysis = analyze_question(query)

            elapsed = time.perf_counter() - start_time

            successful += 1
            total_time += elapsed

            requirements = analysis["requirements"]
            total_requirements += len(requirements)

            result = {
                "query": query,
                "expected_evidence": item["expected"],
                "question_type": analysis["question_type"],
                "requirements": requirements,
                "requirement_count": len(requirements),
                "latency_seconds": round(elapsed, 3),
                "status": "SUCCESS"
            }

            print("TYPE:", analysis["question_type"])
            print("REQUIREMENTS:", len(requirements))

            for number, requirement in enumerate(
                requirements, start=1
            ):
                print(f"  {number}. {requirement}")

            print(f"TIME: {elapsed:.2f} seconds")

        except Exception as error:

            failed += 1

            result = {
                "query": query,
                "expected_evidence": item["expected"],
                "status": "FAILED",
                "error": str(error)
            }

            print("ERROR:", error)

        results.append(result)

    with open(RESULT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    total = len(dataset)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(f"Total questions: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if successful:
        print(
            f"Execution success rate: "
            f"{successful / total * 100:.2f}%"
        )

        print(
            f"Average requirements per question: "
            f"{total_requirements / successful:.2f}"
        )

        print(
            f"Average latency: "
            f"{total_time / successful:.2f} seconds"
        )

    print(f"\nResults saved to: {RESULT_PATH}")


if __name__ == "__main__":
    evaluate_analyzer()
