
import sys
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_retriever import hybrid_retrieve
from src.evidence_checker import check_evidence


DATASET_PATH = PROJECT_ROOT / "evaluation" / "evidence_sufficiency_dataset.json"

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)


correct = 0
results = []
confusion = Counter()

for index, item in enumerate(dataset, start=1):
    query = item["query"]
    expected = item["expected"]

    print("\n" + "=" * 80)
    print(f"TEST {index}/{len(dataset)}")
    print("QUERY:", query)

    chunks = hybrid_retrieve(query, top_k=3)

    prediction = check_evidence(query, chunks)

    actual = prediction["label"]

    print("EXPECTED:", expected)
    print("PREDICTED:", actual)
    print("REASON:", prediction["reason"])

    print("SUPPORTED POINTS:")
    for point in prediction["supported_points"]:
        print("-", point["claim"])
        print("  EVIDENCE:", point["quote"])

    print("MISSING POINTS:")
    for point in prediction["missing_points"]:
        print("-", point)

    if actual == expected:
        correct += 1

    confusion[(expected, actual)] += 1

    results.append({
        "query": query,
        "expected": expected,
        "predicted": actual,
        "reason": prediction["reason"]
    })


total = len(dataset)
accuracy = (correct / total) * 100 if total else 0

print("\n" + "=" * 80)
print("EVIDENCE SUFFICIENCY EVALUATION")
print("=" * 80)

print(f"Total queries: {total}")
print(f"Correct predictions: {correct}")
print(f"Accuracy: {accuracy:.2f}%")

print("\nCONFUSION DETAILS:")

for (expected, predicted), count in sorted(confusion.items()):
    print(f"Expected {expected} | Predicted {predicted}: {count}")

output_path = PROJECT_ROOT / "evaluation" / "evidence_results.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nResults saved to:", output_path)
