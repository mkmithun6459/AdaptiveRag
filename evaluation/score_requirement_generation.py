
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    ROOT / "evaluation/requirement_generation_v1_prompt_v2_results.json"
)

JUDGMENTS_PATH = (
    ROOT / "evaluation/judgments/"
    "requirement_generation_v1_prompt_v2_judgments.json"
)

OUTPUT_PATH = (
    ROOT / "evaluation/requirement_generation_v1_prompt_v2_scores.json"
)


def percentage(numerator, denominator):
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100, 2)


def main():
    with open(RESULTS_PATH, encoding="utf-8") as file:
        results_data = json.load(file)

    with open(JUDGMENTS_PATH, encoding="utf-8") as file:
        judgments_data = json.load(file)

    results = {
        item["id"]: item
        for item in results_data["results"]
    }

    cases = judgments_data["cases"]

    totals = {
        "coverage": {"covered": 0, "total": 0},
        "precision": {"relevant": 0, "total": 0},
        "atomicity": {"atomic": 0, "total": 0},
        "constraint_compliance": {"passed": 0, "total": 0}
    }

    print("\nREQUIREMENT GENERATION QUALITY REPORT")
    print("=" * 65)

    for case in cases:
        case_id = case["id"]

        if case_id not in results:
            print(f"Warning: Missing benchmark result for ID {case_id}")
            continue

        coverage = case["coverage"]
        precision = case["precision"]
        atomicity = case["atomicity"]
        compliance = case["constraint_compliance"]

        totals["coverage"]["covered"] += coverage["covered"]
        totals["coverage"]["total"] += coverage["total"]

        totals["precision"]["relevant"] += precision["relevant"]
        totals["precision"]["total"] += precision["total"]

        totals["atomicity"]["atomic"] += atomicity["atomic"]
        totals["atomicity"]["total"] += atomicity["total"]

        totals["constraint_compliance"]["passed"] += int(
            compliance["passed"]
        )
        totals["constraint_compliance"]["total"] += 1

        print(f"\nQuestion ID: {case_id}")
        print("Question:", results[case_id]["query"])

        print(
            "Coverage:",
            f'{percentage(coverage["covered"], coverage["total"])}%'
        )

        print(
            "Precision:",
            f'{percentage(precision["relevant"], precision["total"])}%'
        )

        print(
            "Atomicity:",
            f'{percentage(atomicity["atomic"], atomicity["total"])}%'
        )

        print(
            "Constraint compliance:",
            "PASS" if compliance["passed"] else "FAIL"
        )

    scores = {
        "dataset": judgments_data["dataset"],
        "prompt_version": judgments_data["prompt_version"],
        "scoring_method": judgments_data["scoring_method"],
        "metrics": {
            "coverage": percentage(
                totals["coverage"]["covered"],
                totals["coverage"]["total"]
            ),
            "precision": percentage(
                totals["precision"]["relevant"],
                totals["precision"]["total"]
            ),
            "atomicity": percentage(
                totals["atomicity"]["atomic"],
                totals["atomicity"]["total"]
            ),
            "constraint_compliance": percentage(
                totals["constraint_compliance"]["passed"],
                totals["constraint_compliance"]["total"]
            )
        },
        "raw_totals": totals
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(scores, file, indent=4)

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    for metric, score in scores["metrics"].items():
        print(f"{metric.replace('_', ' ').title()}: {score}%")

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
