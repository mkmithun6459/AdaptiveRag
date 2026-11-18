import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "evaluation/requirement_validation_v1_results.json"
OUTPUT = ROOT / "evaluation/judgments/requirement_validation_v1_judgments.json"

with open(RESULTS, encoding="utf-8") as f:
    data = json.load(f)

judgments = {
    "dataset": "requirement_validation_v1",
    "scoring_scale": {
        "1": "Explicitly covered",
        "0.5": "Partially or indirectly covered",
        "0": "Not covered"
    },
    "evaluation_note": (
        "Human judgments against manually defined answer-critical concepts. "
        "Do not use the validator's own coverage classifications as ground truth."
    ),
    "cases": []
}

for case in data["results"]:
    entry = {
        "id": case["id"],
        "query": case["query"],
        "concept_judgments": []
    }

    for concept in case["ground_truth_concepts"]:
        entry["concept_judgments"].append({
            "concept": concept,
            "baseline_score": None,
            "final_score": None,
            "reason": ""
        })

    judgments["cases"].append(entry)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(judgments, f, indent=4, ensure_ascii=False)

print(f"Judgment template created: {OUTPUT}")
print(f"Questions: {len(judgments['cases'])}")
print(
    "Concepts:",
    sum(len(case["concept_judgments"]) for case in judgments["cases"])
)
