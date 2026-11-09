
import json
from pathlib import Path

from src.classifier import classify_query

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "evaluation" / "classifier_dataset.json"


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    total = len(dataset)
    correct_retrieval = 0
    correct_category = 0
    errors = []

    for item in dataset:
        result = classify_query(item["query"])

        retrieval_correct = (
            result["retrieve"] == item["expected_retrieve"]
        )

        category_correct = (
            result["category"] == item["expected_category"]
        )

        if retrieval_correct:
            correct_retrieval += 1

        if category_correct:
            correct_category += 1

        if not retrieval_correct or not category_correct:
            errors.append({
                "query": item["query"],
                "expected_retrieve": item["expected_retrieve"],
                "actual_retrieve": result["retrieve"],
                "expected_category": item["expected_category"],
                "actual_category": result["category"]
            })

    print("\n" + "=" * 50)
    print("       CLASSIFIER EVALUATION")
    print("=" * 50)

    print(f"Total queries: {total}")
    print(
        f"Retrieval decision accuracy: "
        f"{correct_retrieval / total * 100:.2f}%"
    )
    print(
        f"Category accuracy: "
        f"{correct_category / total * 100:.2f}%"
    )

    print("\nClassification errors:")

    if not errors:
        print("No errors found.")
    else:
        for error in errors:
            print(f"\nQuery: {error['query']}")
            print(
                f"Retrieval expected: {error['expected_retrieve']}, "
                f"actual: {error['actual_retrieve']}"
            )
            print(
                f"Category expected: {error['expected_category']}, "
                f"actual: {error['actual_category']}"
            )


if __name__ == "__main__":
    main()
