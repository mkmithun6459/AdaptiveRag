
import argparse
import json
import time
from pathlib import Path

from src.question_analyzer import analyze_question


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"


DATASETS = {
    "development": {
        "path": DATASET_DIR / "development_dataset.json",
        "output": BASE_DIR / "development_results.json"
    },
    "heldout": {
        "path": DATASET_DIR / "heldout_test_dataset.json",
        "output": BASE_DIR / "heldout_results.json"
    }
}


VALID_TYPES = {
    "definition",
    "explanation",
    "comparison",
    "process",
    "mechanism",
    "advantages_disadvantages",
    "factual",
    "other"
}


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset must be a non-empty JSON list.")

    seen_ids = set()

    for item in dataset:
        required_fields = {
            "id",
            "query",
            "expected_type",
            "expected_requirements"
        }

        if not isinstance(item, dict):
            raise ValueError("Every dataset item must be an object.")

        if not required_fields.issubset(item):
            raise ValueError(
                f"Missing fields in dataset item: {item}"
            )

        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate ID: {item['id']}")

        seen_ids.add(item["id"])

        if item["expected_type"] not in VALID_TYPES:
            raise ValueError(
                f"Invalid expected type for ID {item['id']}"
            )

        if not isinstance(item["expected_requirements"], list):
            raise ValueError(
                f"Expected requirements must be a list for ID {item['id']}"
            )

        if not item["expected_requirements"]:
            raise ValueError(
                f"No expected requirements for ID {item['id']}"
            )

    return dataset


def evaluate(dataset, dataset_name):

    results = []

    successful = 0
    failed = 0
    total_latency = 0.0

    print("\nGENERALIZATION EVALUATION")
    print("=" * 70)
    print(f"Dataset: {dataset_name}")
    print(f"Total questions: {len(dataset)}")

    for index, item in enumerate(dataset, start=1):

        query = item["query"]
        start_time = time.perf_counter()

        print(f"\n[{index}/{len(dataset)}] {query}")

        try:
            result = analyze_question(query)

            latency = time.perf_counter() - start_time

            predicted_type = result["question_type"]
            generated_requirements = result["requirements"]

            if predicted_type not in VALID_TYPES:
                raise ValueError(
                    f"Invalid predicted type: {predicted_type}"
                )

            if not isinstance(generated_requirements, list):
                raise ValueError(
                    "Generated requirements must be a list."
                )

            if not generated_requirements:
                raise ValueError(
                    "No requirements generated."
                )

            type_correct = (
                predicted_type == item["expected_type"]
            )

            successful += 1
            total_latency += latency

            record = {
                "id": item["id"],
                "query": query,
                "expected_type": item["expected_type"],
                "predicted_type": predicted_type,
                "expected_requirements": item["expected_requirements"],
                "generated_requirements": generated_requirements,
                "type_correct": type_correct,
                "latency_seconds": round(latency, 3),
                "status": "SUCCESS"
            }

            print(f"Expected: {item['expected_type']}")
            print(f"Predicted: {predicted_type}")
            print(f"Type correct: {type_correct}")
            print(
                f"Requirements generated: "
                f"{len(generated_requirements)}"
            )
            print(f"Latency: {latency:.2f}s")

        except Exception as error:

            latency = time.perf_counter() - start_time
            failed += 1

            record = {
                "id": item["id"],
                "query": query,
                "expected_type": item["expected_type"],
                "predicted_type": None,
                "expected_requirements": item["expected_requirements"],
                "generated_requirements": [],
                "type_correct": False,
                "latency_seconds": round(latency, 3),
                "status": "FAILED",
                "error": str(error)
            }

            print(f"FAILED: {error}")

        results.append(record)

    # Overall metrics.
    total = len(dataset)

    correct_types = sum(
        1 for item in results
        if item["type_correct"]
    )

    accuracy_all = correct_types / total

    accuracy_successful = (
        correct_types / successful if successful else 0.0
    )

    average_latency = (
        total_latency / successful if successful else 0.0
    )

    summary = {
        "dataset": dataset_name,
        "total_questions": total,
        "successful": successful,
        "failed": failed,
        "classification_accuracy_all": round(accuracy_all, 4),
        "classification_accuracy_successful": round(
            accuracy_successful, 4
        ),
        "average_latency_seconds": round(average_latency, 3)
    }

    output = {
        "summary": summary,
        "results": results
    }

    output_path = DATASETS[dataset_name]["output"]

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(f"Total questions: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(
        f"Classification accuracy (all): "
        f"{accuracy_all * 100:.2f}%"
    )
    print(
        f"Classification accuracy (successful only): "
        f"{accuracy_successful * 100:.2f}%"
    )
    print(f"Average latency: {average_latency:.2f}s")

    print(f"\nResults saved to: {output_path}")

    return summary


def main():

    parser = argparse.ArgumentParser(
        description="AdaptiveRAG generalization evaluator"
    )

    parser.add_argument(
        "--dataset",
        choices=["development", "heldout"],
        required=True,
        help="Select the dataset to evaluate."
    )

    args = parser.parse_args()

    config = DATASETS[args.dataset]

    dataset = load_dataset(config["path"])

    evaluate(dataset, args.dataset)


if __name__ == "__main__":
    main()
