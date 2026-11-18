import json
from pathlib import Path

path = Path(
    "evaluation/judgments/concept_decomposition_v1_judgments.json"
)

scores = {
    120: [
        (1, "Key-value pairs explicitly identify key organization."),
        (0, "No concept identifies key comparisons within a node."),
        (0.5, "Search and retrieval algorithms are broad references to traversal."),
        (0.5, "Balancing is identified, but its effect on lookup complexity is not explicit.")
    ],
    121: [
        (0.5, "Cache hierarchy implies storage across CPU cache levels but not frequently accessed data."),
        (0.5, "Cache hits are identified, but their faster access behavior is not explained."),
        (0.5, "Cache misses are identified, but fallback to lower-level caches or memory is not described."),
        (1, "The L1, L2 and L3 hierarchy and latency reduction are identified.")
    ],
    122: [
        (1, "Hash function is explicitly identified as creating a message fingerprint."),
        (0.5, "Signature generation and key-pair generation are identified, but private-key signing is not explicit."),
        (0.5, "Verification and key-pair generation are identified, but public-key verification is not explicit."),
        (0, "Comparison of expected and recovered hashes is not identified."),
        (0.5, "Verification is identified as supporting authenticity and integrity, but modification detection is not explained.")
    ],
    128: [
        (0, "Virtual page number and offset decomposition are not identified."),
        (1, "Page tables and physical page frames are explicitly identified as mapping components."),
        (1, "TLB is explicitly identified as caching recent translations."),
        (0, "The TLB-miss-triggered page-table lookup is not identified."),
        (0.5, "Page faults are identified, but the operating-system handling process is not accurately decomposed."),
        (0.5, "Page frames and address translation are identified, but offset combination is not explicit.")
    ],
    116: [
        (1, "Lexical analysis is explicitly identified."),
        (1, "Syntax analysis is explicitly identified."),
        (1, "Semantic analysis is explicitly identified."),
        (1, "Intermediate code generation is explicitly identified."),
        (1, "Intermediate code generation and optimization are both identified."),
        (0, "Linking object files and libraries is not identified.")
    ]
}

with open(path, encoding="utf-8") as f:
    data = json.load(f)

for case in data["cases"]:
    case_scores = scores[case["id"]]

    if len(case["reference_concepts"]) != len(case_scores):
        raise ValueError(f"Concept count mismatch: {case['id']}")

    for item, (score, reason) in zip(
        case["reference_concepts"], case_scores
    ):
        item["score"] = score
        item["reason"] = reason

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("Proposed decomposition judgments saved.")
print("Review the scores and reasons before finalizing.")
