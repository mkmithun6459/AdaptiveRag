
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

RESULTS_PATH = BASE_DIR / "development_results.json"
JUDGMENTS_PATH = BASE_DIR / "requirement_quality_judgments.json"
SCORES_PATH = BASE_DIR / "development_quality_scores.json"

SCORE_VALUES = {
    "covered": 1.0,
    "relevant": 1.0,
    "partial": 0.5,
    "missing": 0.0,
    "irrelevant": 0.0
}


def calculate_score(judgments):
    """Calculate the average score for manual judgments."""

    if not judgments:
        raise ValueError("Judgment list cannot be empty.")

    values = []

    for judgment in judgments:
        if judgment not in SCORE_VALUES:
            raise ValueError(f"Invalid judgment: {judgment}")

        values.append(SCORE_VALUES[judgment])

    return sum(values) / len(values)


def calculate_f1(precision, coverage):
    """Calculate harmonic mean of precision and coverage."""

    if precision + coverage == 0:
        return 0.0

    return 2 * precision * coverage / (precision + coverage)


def evaluate_quality():

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        results_data = json.load(file)

    results = results_data["results"]

    with open(JUDGMENTS_PATH, "r", encoding="utf-8") as file:
        judgments = json.load(file)

    judgment_map = {
        item["id"]: item for item in judgments
    }

    scored_results = []

    print("\nREQUIREMENT QUALITY SCORING")
    print("=" * 65)

    for result in results:

        if result.get("status") != "SUCCESS":
            print(f"\nSkipping failed question ID: {result['id']}")
            continue

        question_id = result["id"]

        if question_id not in judgment_map:
            raise ValueError(
                f"Missing judgments for question ID {question_id}"
            )

        judgment = judgment_map[question_id]

        coverage_judgments = judgment["coverage"]
        precision_judgments = judgment["precision"]

        expected_count = len(result["expected_requirements"])
        generated_count = len(result["generated_requirements"])

        # Validate judgment counts.
        if len(coverage_judgments) != expected_count:
            raise ValueError(
                f"Coverage judgment count mismatch for ID {question_id}"
            )

        if len(precision_judgments) != generated_count:
            raise ValueError(
                f"Precision judgment count mismatch for ID {question_id}"
            )

        coverage = calculate_score(coverage_judgments)
        precision = calculate_score(precision_judgments)

        f1_score = calculate_f1(precision, coverage)

        type_correct = result["type_correct"]

        scored_item = {
            "id": question_id,
            "query": result["query"],
            "coverage": round(coverage, 4),
            "precision": round(precision, 4),
            "requirement_f1": round(f1_score, 4),
            "type_correct": type_correct,
            "latency_seconds": result["latency_seconds"]
        }

        scored_results.append(scored_item)

        print(f"\nQuestion {question_id}: {result['query']}")
        print(f"Coverage: {coverage * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Requirement F1: {f1_score * 100:.2f}%")
        print(f"Type correct: {type_correct}")

    if not scored_results:
        raise ValueError("No successful evaluation results to score.")

    count = len(scored_results)

    average_coverage = sum(
        item["coverage"] for item in scored_results
    ) / count

    average_precision = sum(
        item["precision"] for item in scored_results
    ) / count

    average_f1 = sum(
        item["requirement_f1"] for item in scored_results
    ) / count

    type_accuracy = sum(
        item["type_correct"] for item in scored_results
    ) / count

    average_latency = sum(
        item["latency_seconds"] for item in scored_results
    ) / count

    summary = {
        "questions_scored": count,
        "average_coverage": round(average_coverage, 4),
        "average_precision": round(average_precision, 4),
        "average_requirement_f1": round(average_f1, 4),
        "question_type_accuracy": round(type_accuracy, 4),
        "average_latency_seconds": round(average_latency, 3)
    }

    output = {
        "summary": summary,
        "question_scores": scored_results
    }

    with open(SCORES_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("FINAL QUALITY SUMMARY")
    print("=" * 65)

    print(f"Questions scored: {count}")
    print(f"Average coverage: {average_coverage * 100:.2f}%")
    print(f"Average precision: {average_precision * 100:.2f}%")
    print(f"Average requirement F1: {average_f1 * 100:.2f}%")
    print(f"Question type accuracy: {type_accuracy * 100:.2f}%")
    print(f"Average latency: {average_latency:.2f} seconds")

    print(f"\nScores saved to: {SCORES_PATH}")


if __name__ == "__main__":
    evaluate_quality()
