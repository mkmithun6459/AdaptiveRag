import json
from pathlib import Path

path = Path(
    "evaluation/judgments/requirement_validation_v1_judgments.json"
)

# Scores are ordered by concept within each case.
scores = {
    120: [
        (1, 1, "Key-value storage and organization explicitly address key organization."),
        (0, 0, "No requirement explicitly describes key comparisons within a node."),
        (0.5, 0.5, "Efficient lookup organization implies traversal, but child pointers and root-to-leaf traversal are not explicit."),
        (1, 1, "Self-balancing is explicitly connected to maintaining lookup efficiency.")
    ],
    121: [
        (0.5, 0.5, "Cache levels are discussed, but frequently accessed data is not explicit."),
        (0.5, 0.5, "Reduced latency is discussed, but cache-hit behavior is not explicit."),
        (0, 0, "No requirement describes cache misses and fallback to lower levels or memory."),
        (1, 1, "L1, L2 and L3 levels and their latency impact are explicitly addressed.")
    ],
    122: [
        (0, 0, "No requirement explicitly describes message hashing."),
        (0, 0, "Asymmetric cryptography is mentioned, but private-key signing is not specified."),
        (1, 1, "Public-key verification is explicitly required."),
        (0, 0, "Hash comparison during verification is not described."),
        (0.5, 0.5, "Integrity and authenticity are mentioned, but the detection mechanism is not explained.")
    ],
    128: [
        (0, 0, "Virtual page number and offset are not mentioned."),
        (1, 1, "Page-table mapping between virtual and physical addresses is explicit."),
        (0, 0, "TLB caching is not mentioned."),
        (0.5, 0.5, "Page-table walk is mentioned, but the TLB-miss condition is not."),
        (0, 0, "Operating-system page-fault handling is not mentioned."),
        (0, 0, "Physical frame number and offset combination is not explained.")
    ],
    116: [
        (0, 0, "Preprocessing and compilation are mentioned, but tokenization is not."),
        (0, 0, "Parsing and grammar analysis are not explicit."),
        (0, 0, "Semantic analysis is not explicit."),
        (0.5, 0.5, "Compilation is mentioned broadly, but intermediate representation and optimization are not explicit."),
        (0.5, 0.5, "Assembly and code generation are mentioned broadly, but the actual code-generation process is unclear."),
        (0.5, 0.5, "Linking is explicit, but combining both object files and libraries is not fully specified.")
    ]
}

with open(path, encoding="utf-8") as f:
    data = json.load(f)

for case in data["cases"]:
    case_scores = scores[case["id"]]

    if len(case["concept_judgments"]) != len(case_scores):
        raise ValueError(f"Concept count mismatch in case {case['id']}")

    for item, (baseline, final, reason) in zip(
        case["concept_judgments"], case_scores
    ):
        item["baseline_score"] = baseline
        item["final_score"] = final
        item["reason"] = reason

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("Proposed judgments written successfully.")
print("Review every score and reason before treating them as final.")
