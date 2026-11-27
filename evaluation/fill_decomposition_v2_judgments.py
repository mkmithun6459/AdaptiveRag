
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "evaluation/judgments/concept_decomposition_v2_judgments.json"

scores = {
    120: [
        (0.5, "B-tree data structure and key-value pairs partially identify key organization."),
        (0, "No concept identifies key comparisons within a node."),
        (0.5, "Search algorithm is broad and does not explicitly identify child-pointer traversal."),
        (0.5, "Node splitting is related to balancing, but lookup complexity is not identified.")
    ],
    121: [
        (0.5, "CPU cache and memory hierarchy partially imply storage of frequently accessed data."),
        (0.5, "Cache Hit is identified, but faster access behavior is not explained."),
        (0.5, "Cache Miss is identified, but fallback to lower-level caches or main memory is not explained."),
        (0.5, "L1, L2, L3 and average latency are identified, but their relationship is not explicitly explained.")
    ],
    122: [
        (0.5, "Hash function is identified, but hashing the original message is not explicit."),
        (0.5, "Digital signature and public-key cryptography are identified, but private-key signing is not explicit."),
        (0.5, "Verification and public-key cryptography are identified, but public-key verification is not explicit."),
        (0, "No concept identifies comparison of the expected and recovered hashes."),
        (0.5, "Signature verification and hashing are present, but modification detection and authenticity are not explained.")
    ],
    128: [
        (0, "Virtual address decomposition into page number and offset is not identified."),
        (0.5, "Page Table is identified, but its mapping to physical frames is not explicit."),
        (0.5, "TLB is identified, but caching recent address translations is not explained."),
        (0, "No concept identifies page-table lookup after a TLB miss."),
        (0.5, "Page Fault is identified, but operating-system handling is not explained."),
        (0, "Physical address formation using frame number and offset is not identified.")
    ],
    116: [
        (0.5, "Lexical Analysis is identified, but token generation is not explained."),
        (0.5, "Syntax Analysis is identified, but grammar parsing is not explained."),
        (0.5, "Semantic Analysis is identified, but semantic checking is not explained."),
        (1, "Intermediate Code Generation and Optimization are both explicitly identified."),
        (0.5, "Code Generation is identified, but producing lower-level or machine code is not explained."),
        (0.5, "Linking is identified, but combining object files and libraries is not explained.")
    ]
}

with INPUT.open(encoding="utf-8") as f:
    data = json.load(f)

for case in data["cases"]:
    case_scores = scores[case["id"]]
    references = case["reference_concepts"]

    if len(case_scores) != len(references):
        raise ValueError(f"Score count mismatch in case {case['id']}")

    for item, (score, reason) in zip(references, case_scores):
        item["score"] = score
        item["reason"] = reason

with INPUT.open("w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print("Proposed V2 judgments saved.")
print("Review every score and reason before finalizing.")
