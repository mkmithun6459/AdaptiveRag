
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "evaluation/judgments/concept_decomposition_v2_judgments.json"
OUTPUT = ROOT / "evaluation/concept_decomposition_v2_scores.json"

with INPUT.open(encoding="utf-8") as f:
    data = json.load(f)

valid_scores = {0, 0.5, 1}
results = []
total_score = 0
total_concepts = 0

for case in data["cases"]:
    concepts = case["reference_concepts"]

    if not concepts:
        raise ValueError(f"Empty reference concepts: {case['id']}")

    scores = [item["score"] for item in concepts]

    if any(score not in valid_scores for score in scores):
        raise ValueError(f"Invalid score in case {case['id']}")

    if any(not item["reason"].strip() for item in concepts):
        raise ValueError(f"Missing judgment reason: {case['id']}")

    case_score = sum(scores)
    case_total = len(scores)

    results.append({
        "case_id": case["id"],
        "query": case["query"],
        "covered_score": case_score,
        "total_concepts": case_total,
        "coverage_percent": round(
            case_score / case_total * 100, 2
        )
    })

    total_score += case_score
    total_concepts += case_total

overall = round(total_score / total_concepts * 100, 2)

report = {
    "experiment": "Concept Decomposition V2",
    "evaluation_method": "Manual concept-level evaluation",
    "scoring_scale": {
        "0": "Not identified",
        "0.5": "Partially or indirectly identified",
        "1": "Explicitly identified"
    },
    "cases": results,
    "overall": {
        "covered_score": total_score,
        "total_concepts": total_concepts,
        "coverage_percent": overall
    }
}

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\nCONCEPT DECOMPOSITION V2 RESULTS")
print("-" * 45)

for item in results:
    print(
        f"Case {item['case_id']}: "
        f"{item['coverage_percent']}% "
        f"({item['covered_score']}/{item['total_concepts']})"
    )

print("-" * 45)
print(f"Overall coverage: {overall}%")
print(f"Total concepts: {total_concepts}")
print(f"Report saved: {OUTPUT}")
