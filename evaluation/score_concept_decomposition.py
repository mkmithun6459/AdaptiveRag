import json
from pathlib import Path

INPUT = Path("evaluation/judgments/concept_decomposition_v1_judgments.json")
OUTPUT = Path("evaluation/concept_decomposition_v1_scores.json")

with INPUT.open(encoding="utf-8") as f:
    data = json.load(f)

valid_scores = {0, 0.5, 1}
results = []
total_score = 0
total_concepts = 0

for case in data["cases"]:
    concepts = case["reference_concepts"]

    if not concepts:
        raise ValueError(f"Case {case['id']} has no reference concepts.")

    scores = [item["score"] for item in concepts]

    if any(score not in valid_scores for score in scores):
        raise ValueError(f"Invalid score found in case {case['id']}.")

    case_score = sum(scores)
    case_total = len(scores)
    coverage = (case_score / case_total) * 100

    results.append({
        "case_id": case["id"],
        "query": case["query"],
        "covered_score": case_score,
        "total_concepts": case_total,
        "coverage_percent": round(coverage, 2)
    })

    total_score += case_score
    total_concepts += case_total

overall_coverage = (total_score / total_concepts) * 100

report = {
    "experiment": "Concept Decomposition V1",
    "scoring_scale": {
        "0": "Not covered",
        "0.5": "Partially covered",
        "1": "Explicitly covered"
    },
    "cases": results,
    "overall": {
        "covered_score": total_score,
        "total_concepts": total_concepts,
        "coverage_percent": round(overall_coverage, 2)
    }
}

with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\nCONCEPT DECOMPOSITION V1 RESULTS")
print("-" * 45)

for result in results:
    print(
        f"Case {result['case_id']}: "
        f"{result['coverage_percent']}% "
        f"({result['covered_score']}/{result['total_concepts']})"
    )

print("-" * 45)
print(f"Overall coverage: {overall_coverage:.2f}%")
print(f"Total concepts: {total_concepts}")
print(f"Report saved: {OUTPUT}")
