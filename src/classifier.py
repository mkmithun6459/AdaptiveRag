
import re

SIMPLE_PATTERNS = [
    r"^hi$",
    r"^hello$",
    r"^hey$",
    r"^thanks$",
    r"^thank you$",
    r"^good morning$",
    r"^good night$",
    r"^how are you\??$",
    r"^how are you doing\??$",
    r"^tell me something interesting$",
    r"^could you tell me a little about your day\??$",
    r"^i hope you are having a wonderful day today$",
]

COMPLEX_KEYWORDS = [
    "compare",
    "difference",
    "differ",
    "different",
    "analyze",
    "analyse",
    "explain in detail",
    "evaluate",
    "advantages and disadvantages",
    "architecture",
    "trade-offs",
    "tradeoffs",
    "internal working",
    "how does it work internally",
    "in what ways",
]


def classify_query(query):
    query = re.sub(r"\s+", " ", query.strip().lower())
    query = re.sub(r"[.!?]+$", "", query)

    # Exact conversational patterns
    for pattern in SIMPLE_PATTERNS:
        if re.fullmatch(pattern, query):
            return {
                "category": "simple",
                "retrieve": False,
                "top_k": 0,
                "reason": "Conversational query"
            }

    # Complex analytical questions
    if any(keyword in query for keyword in COMPLEX_KEYWORDS):
        return {
            "category": "complex",
            "retrieve": True,
            "top_k": 5,
            "reason": "Complex analytical query"
        }

    word_count = len(query.split())

    if word_count >= 12:
        return {
            "category": "complex",
            "retrieve": True,
            "top_k": 5,
            "reason": "Long information request"
        }

    return {
        "category": "moderate",
        "retrieve": True,
        "top_k": 2,
        "reason": "Factual retrieval query"
    }


if __name__ == "__main__":
    test_queries = [
        "Hello",
        "What is Python?",
        "How are Python and Java different?",
        "In what ways does TCP differ from UDP?",
        "Explain the internal working of the Java virtual machine",
        "Could you tell me a little about your day?"
    ]

    for query in test_queries:
        result = classify_query(query)
        print(f"\nQuery: {query}")
        print("Decision:", result)
