import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "evaluation/concept_decomposition_v1_results.json"
DATASET = ROOT / "evaluation/datasets/requirement_validation_v1.json"
OUTPUT = ROOT / "evaluation/judgments/concept_decomposition_v1_judgments.json"

with open(RESULTS, encoding="utf-8") as f:
    results = json.load(f)

with open(DATASET, encoding="utf-8") as f:
    dataset = json.load(f)

result_map = {case["id"]: case for case in results}

judgments = {
    "experiment": "concept_decomposition_v1",
    "evaluation_method": "Manual concept-level evaluation",
    "scoring_scale": {
        "1": "Explicitly identified",
        "0.5": "Partially or indirectly identified",
        "0": "Not identified"
    },
    "cases": []
}

for case in dataset["cases"]:
    result = result_map.get(case["id"])

    if result is None:
        raise ValueError(f"Missing decomposition result: {case['id']}")

    entry = {
        "id": case["id"],
        "query": case["query"],
        "generated_concepts": result["concepts"],
        "reference_concepts": []
    }

    for concept in case["ground_truth_concepts"]:
        entry["reference_concepts"].append({
            "concept": concept,
            "score": None,
            "reason": ""
        })

    judgments["cases"].append(entry)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(judgments, f, indent=4, ensure_ascii=False)

print("Concept decomposition judgment template created.")
print("Questions:", len(judgments["cases"]))
print(
    "Reference concepts:",
    sum(len(case["reference_concepts"]) for case in judgments["cases"])
)
print("Output:", OUTPUT)
