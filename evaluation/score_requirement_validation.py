import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "evaluation/judgments/requirement_validation_v1_judgments.json"
OUTPUT = ROOT / "evaluation/requirement_validation_v1_scores.json"

with open(INPUT, encoding="utf-8") as f:
    data = json.load(f)

def calculate(scores):
    return round(sum(scores) / len(scores) * 100, 2) if scores else 0

all_baseline = []
all_final = []
case_results = []

for case in data["cases"]:
    baseline = [x["baseline_score"] for x in case["concept_judgments"]]
    final = [x["final_score"] for x in case["concept_judgments"]]

    if any(x not in (0, 0.5, 1) for x in baseline + final):
        raise ValueError(f"Invalid or missing score in case {case['id']}")

    baseline_coverage = calculate(baseline)
    final_coverage = calculate(final)

    case_results.append({
        "id": case["id"],
        "query": case["query"],
        "concept_count": len(baseline),
        "baseline_coverage_percent": baseline_coverage,
        "final_coverage_percent": final_coverage,
        "improvement_percentage_points": round(
            final_coverage - baseline_coverage, 2
        )
    })

    all_baseline.extend(baseline)
    all_final.extend(final)

baseline_coverage = calculate(all_baseline)
final_coverage = calculate(all_final)

report = {
    "dataset": data["dataset"],
    "evaluation_method": "Manual concept-level scoring",
    "total_concepts": len(all_baseline),
    "baseline_coverage_percent": baseline_coverage,
    "final_coverage_percent": final_coverage,
    "coverage_improvement_percentage_points": round(
        final_coverage - baseline_coverage, 2
    ),
    "baseline_score_sum": sum(all_baseline),
    "final_score_sum": sum(all_final),
    "case_results": case_results
}

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4, ensure_ascii=False)

print("\nREQUIREMENT VALIDATION EVALUATION")
print("=" * 65)

for case in case_results:
    print(f"\nCase {case['id']}: {case['query']}")
    print(f"Baseline: {case['baseline_coverage_percent']}%")
    print(f"Final:    {case['final_coverage_percent']}%")
    print(f"Change:   {case['improvement_percentage_points']} pp")

print("\n" + "=" * 65)
print(f"Total concepts:       {len(all_baseline)}")
print(f"Baseline coverage:    {baseline_coverage}%")
print(f"Validated coverage:   {final_coverage}%")
print(f"Coverage improvement: {report['coverage_improvement_percentage_points']} pp")
print(f"\nReport saved: {OUTPUT}")
