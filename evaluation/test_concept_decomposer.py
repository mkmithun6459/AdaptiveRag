import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.concept_decomposer import decompose_answer_critical_concepts

TEST_QUESTIONS = [
    {
        "id": 120,
        "question_type": "mechanism",
        "query": "Explain how a B-tree index supports efficient database lookups."
    },
    {
        "id": 121,
        "question_type": "mechanism",
        "query": "Explain how CPU cache levels reduce average memory access latency."
    },
    {
        "id": 122,
        "question_type": "mechanism",
        "query": "Explain how public-key digital signatures provide authenticity and integrity."
    },
    {
        "id": 128,
        "question_type": "mechanism",
        "query": "Explain how virtual memory address translation works."
    },
    {
        "id": 116,
        "question_type": "process",
        "query": "Describe the steps a compiler follows to translate source code into an executable."
    }
]

results = []

for case in TEST_QUESTIONS:
    print("\n" + "=" * 75)
    print(f"CASE {case['id']}: {case['query']}")

    try:
        result = decompose_answer_critical_concepts(
            query=case["query"],
            question_type=case["question_type"]
        )

        results.append({
            "id": case["id"],
            "query": case["query"],
            **result
        })

        print(json.dumps(result, indent=4, ensure_ascii=False))

    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}")

OUTPUT = ROOT / "evaluation/concept_decomposition_v1_results.json"

with open(OUTPUT, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print(f"\nResults saved to: {OUTPUT}")
