
from src.question_analyzer import analyze_question

test_queries = [
    "Describe the sequence of events that occurs when a browser loads a webpage.",
    "Describe the steps a compiler follows to translate source code into an executable.",
    "Explain how a B-tree index supports efficient database lookups.",
    "Explain how CPU cache levels reduce average memory access latency.",
    "Explain how public-key digital signatures provide authenticity and integrity.",
    "Why does virtual memory improve multitasking?",
    "Explain why CPU caches improve performance.",
]

for index, query in enumerate(test_queries, start=1):
    print("\n" + "=" * 70)
    print(f"TEST {index}: {query}")

    try:
        result = analyze_question(query)

        print("TYPE:", result["question_type"])
        print("REQUIREMENTS:")

        for requirement in result["requirements"]:
            print("-", requirement)

        print("DISCARDED:", result["discarded_requirement_count"])

    except Exception as error:
        print("ERROR:", error)
