
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.concept_decomposer_v2 import (
    decompose_answer_critical_concepts_v2
)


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
errors = []

for case in TEST_QUESTIONS:
    print("\n" + "=" * 75)
    print(f"CASE {case['id']}: {case['query']}")

    try:
        result = decompose_answer_critical_concepts_v2(
            query=case["query"],
            question_type=case["question_type"]
        )

        record = {
            "id": case["id"],
            "query": case["query"],
            "question_type": case["question_type"],
            **result
        }

        results.append(record)

        print("\nINITIAL CONCEPTS:")
        for item in result["initial_concepts"]:
            print(f"- {item['concept']}")

        print("\nAUDIT FINDINGS:")
        for item in result["audit"]:
            print(f"- {item['concept']}")

        print("\nADDED CONCEPTS:")
        for item in result["added_concepts"]:
            print(f"- {item['concept']}")

        print("\nFINAL CONCEPT COUNT:", result["final_count"])
        print("LATENCY:", result["latency"])

    except Exception as error:
        error_record = {
            "id": case["id"],
            "error": f"{type(error).__name__}: {error}"
        }
        errors.append(error_record)
        print("ERROR:", error_record["error"])


OUTPUT = ROOT / "evaluation/concept_decomposition_v2_results.json"

report = {
    "experiment": "Concept Decomposition V2",
    "model": "llama3:latest",
    "total_questions": len(TEST_QUESTIONS),
    "successful": len(results),
    "failed": len(errors),
    "results": results,
    "errors": errors
}

with OUTPUT.open("w", encoding="utf-8") as file:
    json.dump(report, file, indent=4, ensure_ascii=False)

print("\n" + "=" * 75)
print("V2 EVALUATION SUMMARY")
print("Successful:", len(results))
print("Failed:", len(errors))
print("Results saved:", OUTPUT)
