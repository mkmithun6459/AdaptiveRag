
import time

from src.classifier import classify_query
from src.retriever import retrieve
from src.generator import generate_answer


def adaptive_rag(query, verbose=True):
    start_time = time.perf_counter()

    decision = classify_query(query)

    retrieved_chunks = []

    retrieval_start = time.perf_counter()

    if decision["retrieve"]:
        retrieved_chunks = retrieve(
            query,
            top_k=decision["top_k"]
        )

    retrieval_latency = time.perf_counter() - retrieval_start

    answer_start = time.perf_counter()

    answer = generate_answer(
        query=query,
        retrieved_chunks=retrieved_chunks,
        retrieval_attempted=decision["retrieve"]
    )

    generation_latency = time.perf_counter() - answer_start
    total_latency = time.perf_counter() - start_time

    result = {
        "query": query,
        "category": decision["category"],
        "retrieval_attempted": decision["retrieve"],
        "top_k": decision["top_k"],
        "retrieved_chunks": retrieved_chunks,
        "retrieved_sources": list(dict.fromkeys(
            chunk["source"] for chunk in retrieved_chunks
        )),
        "answer": answer,
        "retrieval_latency_ms": retrieval_latency * 1000,
        "generation_latency_ms": generation_latency * 1000,
        "total_latency_ms": total_latency * 1000
    }

    if verbose:
        print("\n" + "=" * 50)
        print("ADAPTIVERAG v0.1")
        print("=" * 50)

        print("Category:", result["category"])
        print("Retrieval attempted:", result["retrieval_attempted"])
        print("Top-K:", result["top_k"])

        print("\nAnswer:")
        print(result["answer"])

        if result["retrieved_chunks"]:
            print("\nSources:")

            for chunk in result["retrieved_chunks"]:
                print(
                    chunk["source"],
                    "| Similarity:",
                    round(chunk["similarity"], 4)
                )

        print("\nPerformance:")
        print(f"Retrieval: {result['retrieval_latency_ms']:.2f} ms")
        print(f"Generation: {result['generation_latency_ms']:.2f} ms")
        print(f"Total: {result['total_latency_ms']:.2f} ms")

    return result


if __name__ == "__main__":
    print("=" * 40)
    print("       ADAPTIVERAG v0.1")
    print("=" * 40)

    while True:
        query = input("\nAsk a question (exit to quit): ")

        if query.lower().strip() == "exit":
            print("Goodbye!")
            break

        if not query.strip():
            continue

        adaptive_rag(query)
