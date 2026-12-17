
import time

from src.classifier import classify_query
from src.question_analyzer import classify_question
from src.concept_decomposer_v2 import (
    decompose_answer_critical_concepts_v2
)
from src.hybrid_retriever import hybrid_retrieve
from src.evidence_checker import check_evidence
from src.generator import generate_answer


def merge_chunks(*chunk_groups):
    """Merge retrieved chunks without duplicating documents."""
    merged = []
    seen = set()

    for group in chunk_groups:
        for chunk in group:
            key = (chunk["source"], chunk["content"])

            if key not in seen:
                seen.add(key)
                merged.append(chunk)

    return merged


def adaptive_rag(query, verbose=True):
    start_time = time.perf_counter()

    # 1. Question classification
    decision = classify_query(query)

    result = {
        "query": query,
        "category": decision["category"],
        "retrieved_chunks": [],
        "concepts": [],
        "evidence": None,
        "retry_performed": False
    }

    # Handle conversational queries
    if not decision["retrieve"]:
        answer = generate_answer(
            query=query,
            retrieved_chunks=[],
            retrieval_attempted=False
        )

        result["answer"] = answer
        result["total_latency_ms"] = (
            time.perf_counter() - start_time
        ) * 1000

        if verbose:
            print("\nAnswer:", answer)

        return result

    # 2. Identify question type
    question_type = classify_question(query) or "other"

    # 3. Concept decomposition
    decomposition = decompose_answer_critical_concepts_v2(
        query,
        question_type=question_type
    )

    concepts = decomposition["final_concepts"]

    result["question_type"] = question_type
    result["concepts"] = concepts

    # 4. Initial hybrid retrieval
    retrieval_queries = [query] + [
        item["concept"] for item in concepts
    ]

    initial_groups = []

    for search_query in retrieval_queries:
        chunks = hybrid_retrieve(
            search_query,
            top_k=2
        )
        initial_groups.append(chunks)

    retrieved_chunks = merge_chunks(*initial_groups)
    # 5. Evidence checking
    evidence = check_evidence(
        query,
        retrieved_chunks,
        required_concepts=concepts
    )

    # 6. One additional retrieval attempt if evidence is incomplete
    retry_performed = False

    if evidence["label"] in {"PARTIAL", "INSUFFICIENT"}:

        missing_points = evidence.get("missing_points", [])

        retry_queries = [
            point for point in missing_points
            if isinstance(point, str) and point.strip()
        ]

        # Fallback to original concepts if no missing points returned
        if not retry_queries:
            retry_queries = [
                item["concept"] for item in concepts
            ]

        retry_groups = []

        for search_query in retry_queries:
            chunks = hybrid_retrieve(
                search_query,
                top_k=3
            )
            retry_groups.append(chunks)

        additional_chunks = merge_chunks(*retry_groups)

        retrieved_chunks = merge_chunks(
            retrieved_chunks,
            additional_chunks
        )

        retry_performed = True

        # Recheck combined evidence
        evidence = check_evidence(
            query,
            retrieved_chunks,
            required_concepts=concepts
        )

    # 7. Generate answer only when evidence is sufficient
    if evidence["label"] == "SUFFICIENT":
        answer = generate_answer(
            query=query,
            retrieved_chunks=retrieved_chunks,
            retrieval_attempted=True
        )
    else:
        answer = (
            "I could not retrieve sufficient evidence to "
            "answer this question reliably. "
            "Missing information: "
            + "; ".join(evidence.get("missing_points", []))
        )

    # Results
    result.update({
        "retrieved_chunks": retrieved_chunks,
        "retrieved_sources": list(dict.fromkeys(
            chunk["source"] for chunk in retrieved_chunks
        )),
        "evidence": evidence,
        "retry_performed": retry_performed,
        "answer": answer,
        "total_latency_ms": (
            time.perf_counter() - start_time
        ) * 1000
    })

    if verbose:
        print("\n" + "=" * 55)
        print("ADAPTIVERAG V0.2")
        print("=" * 55)

        print("Question type:", question_type)

        print("\nIdentified concepts:")
        for item in concepts:
            print(
                f"- {item['concept']} "
                f"({item['importance']})"
            )

        print("\nRetrieved chunks:", len(retrieved_chunks))
        print("Evidence status:", evidence["label"])
        print("Retry performed:", retry_performed)

        print("\nEvidence reason:", evidence.get("reason", ""))
        print("\nSupported points:")
        for point in evidence.get("supported_points", []):
            print("-", point.get("concept"))
            print("  Claim:", point.get("claim"))
            print("  Quote:", point.get("quote"))
        if evidence.get("missing_points"):
            print("\nMissing points:")
            for point in evidence["missing_points"]:
                print("-", point)

        print("\nAnswer:")
        print(answer)

        print("\nSources:")
        for source in result["retrieved_sources"]:
            print("-", source)

        print(
            f"\nTotal latency: "
            f"{result['total_latency_ms']:.2f} ms"
        )

        print("=" * 55)

    return result


if __name__ == "__main__":

    print("=" * 45)
    print("       ADAPTIVERAG V0.2")
    print("=" * 45)

    while True:
        query = input("\nAsk a question (exit to quit): ")

        if query.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not query.strip():
            continue

        try:
            adaptive_rag(query)
        except Exception as error:
            print("\nError:", error)
            print("Please check the application configuration.")
