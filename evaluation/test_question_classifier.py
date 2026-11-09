
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.question_analyzer import classify_question


tests = [
    # Original classification cases
    ("What is Python?", "definition"),
    ("Explain the difference between stack and heap memory in C++.", "comparison"),
    ("What are the advantages and disadvantages of cloud computing?", "advantages_disadvantages"),
    ("Explain the steps involved in database normalization.", "process"),
    ("How does garbage collection work internally in Java?", "mechanism"),
    ("Why do indexes improve database performance?", None),
    ("Explain the TCP three-way handshake step by step.", "process"),
    ("How does DNS resolve a domain name?", "process"),
    ("Explain the working of the OSI model.", "explanation"),

    # Previously misclassified held-out questions
    ("Describe the sequence of events that occurs when a browser loads a webpage.", "process"),
    ("Describe the steps a compiler follows to translate source code into an executable.", "process"),
    ("Explain how a B-tree index supports efficient database lookups.", "mechanism"),
    ("Explain how CPU cache levels reduce average memory access latency.", "mechanism"),
    ("Explain how public-key digital signatures provide authenticity and integrity.", "mechanism"),

    # Negative cases: general explanations
    ("Explain how exercise improves health.", "explanation"),
    ("Describe how cloud computing benefits businesses.", "explanation"),
    ("Explain how a website provides information to users.", "explanation"),
    ("Explain why database indexes are useful.", "explanation"),

    # Positive cases: technical mechanisms
    ("Explain how virtual memory translates logical addresses into physical addresses.", "mechanism"),
    ("Explain how garbage collection identifies unreachable objects.", "mechanism"),
    ("Explain how load balancing distributes incoming network traffic.", "mechanism"),
    ("Explain how encryption protects data using cryptographic keys.", "mechanism"),
    ("Explain how a database index locates records using a B-tree.", "mechanism"),
    ("Explain how CPU cache hits reduce memory access time.", "mechanism"),

    # Existing mechanism and process cases
    ("Explain how a database transaction works internally.", "mechanism"),
    ("Explain the process of database normalization.", "process"),

    # Distinguish mechanism from explanation and process
    ("Why does virtual memory improve multitasking?", "explanation"),
    ("How does virtual memory translate a virtual address?", "mechanism"),
    ("Describe what happens during computer startup.", "process"),
    ("Explain why CPU caches improve performance.", "explanation"),
]


passed = 0

print("\nQUESTION CLASSIFIER TEST")
print("=" * 70)

for query, expected in tests:
    predicted = classify_question(query)
    correct = predicted == expected

    if correct:
        passed += 1

    status = "PASS" if correct else "FAIL"

    print(f"\n[{status}] {query}")
    print(f"Expected: {expected} | Predicted: {predicted}")

print("\n" + "=" * 70)
print(f"RESULT: {passed}/{len(tests)} passed")
print(f"ACCURACY: {passed / len(tests) * 100:.2f}%")
