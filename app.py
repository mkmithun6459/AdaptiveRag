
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


def adaptive_rag(query, verbose=True, progress_callback=None):
    """
    Execute the AdaptiveRAG pipeline.

    progress_callback(stage, message) reports completed
    or started pipeline stages to an external interface.
    """

    start_time = time.perf_counter()

    def report_stage(stage, message):
        if progress_callback:
            progress_callback(stage, message)

    # --------------------------------------------------
    # 1. QUERY CLASSIFICATION
    # --------------------------------------------------

    decision = classify_query(query)

    report_stage(
        "classification",
        f"Query classified as: {decision['category']}"
    )

    result = {
        "query": query,
        "category": decision["category"],
        "retrieved_chunks": [],
        "retrieved_sources": [],
        "concepts": [],
        "evidence": None,
        "retry_performed": False
    }

    # --------------------------------------------------
    # 2. HANDLE CONVERSATIONAL QUERIES
    # --------------------------------------------------

    if not decision["retrieve"]:

        report_stage(
            "generation",
            "Generating conversational response"
        )

        answer = generate_answer(
            query=query,
            retrieved_chunks=[],
            retrieval_attempted=False
        )

        result["answer"] = answer
        result["total_latency_ms"] = (
            time.perf_counter() - start_time
        ) * 1000

        report_stage(
            "complete",
            "Conversational response generated"
        )

        if verbose:
            print("\nAnswer:", answer)

        return result

    # --------------------------------------------------
    # 3. QUESTION CLASSIFICATION
    # --------------------------------------------------

    question_type = classify_question(query) or "other"

    result["question_type"] = question_type

    report_stage(
        "question_type",
        f"Question type identified: {question_type}"
    )

    # --------------------------------------------------
    # 4. CONCEPT DECOMPOSITION
    # --------------------------------------------------

    decomposition = decompose_answer_critical_concepts_v2(
        query,
        question_type=question_type
    )

    concepts = decomposition["final_concepts"]

    result["concepts"] = concepts

    report_stage(
        "decomposition",
        f"Identified {len(concepts)} answer-critical concepts"
    )

    # --------------------------------------------------
    # 5. INITIAL HYBRID RETRIEVAL
    # --------------------------------------------------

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

    report_stage(
        "retrieval",
        f"Initial retrieval completed: "
        f"{len(retrieved_chunks)} unique chunks"
    )

    # --------------------------------------------------
    # 6. INITIAL EVIDENCE CHECKING
    # --------------------------------------------------

    evidence = check_evidence(
        query,
        retrieved_chunks,
        required_concepts=concepts
    )

    report_stage(
        "evidence",
        f"Initial evidence assessment: {evidence['label']}"
    )

    # --------------------------------------------------
    # 7. ONE ADDITIONAL RETRIEVAL ATTEMPT
    # --------------------------------------------------

    retry_performed = False

    if evidence["label"] in {"PARTIAL", "INSUFFICIENT"}:

        report_stage(
            "retry_started",
            "Initial evidence incomplete. Starting additional retrieval."
        )

        missing_points = evidence.get("missing_points", [])

        retry_queries = [
            point for point in missing_points
            if isinstance(point, str) and point.strip()
        ]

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

        report_stage(
            "retry",
            f"Additional retrieval completed. "
            f"{len(retrieved_chunks)} unique chunks available."
        )

        # Recheck combined evidence

        evidence = check_evidence(
            query,
            retrieved_chunks,
            required_concepts=concepts
        )

        report_stage(
            "evidence",
            f"Evidence reassessment: {evidence['label']}"
        )

    # --------------------------------------------------
    # 8. ANSWER GENERATION OR ABSTENTION
    # --------------------------------------------------

    report_stage(
        "generation",
        "Preparing final response"
    )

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

    # --------------------------------------------------
    # 9. FINAL RESULTS
    # --------------------------------------------------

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

    report_stage(
        "complete",
        "AdaptiveRAG processing completed"
    )

    # --------------------------------------------------
    # 10. TERMINAL OUTPUT
    # --------------------------------------------------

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


# ==================================================
# COMMAND LINE INTERFACE
# ==================================================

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
