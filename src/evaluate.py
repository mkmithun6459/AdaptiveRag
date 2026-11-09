
import time
import statistics

from src.classifier import classify_query
from src.retriever import retrieve


TEST_QUERIES = [
    "Hello",
    "What is Python?",
    "How does Java execute programs?",
    "Compare Python and Java architecture",
    "Explain garbage collection",
    "What is quantum computing?",
    "What is dynamic typing?",
    "Explain Java bytecode"
]


def benchmark_always_rag(queries):
    results = []

    for query in queries:
        start = time.perf_counter()

        chunks = retrieve(query, top_k=2)

        latency = time.perf_counter() - start

        results.append({
            "query": query,
            "attempted": True,
            "chunks": len(chunks),
            "latency": latency
        })

    return results


def benchmark_adaptive_rag(queries):
    results = []

    for query in queries:
        start = time.perf_counter()

        decision = classify_query(query)
        attempted = decision["retrieve"]

        chunks = (
            retrieve(query, top_k=decision["top_k"])
            if attempted else []
        )

        latency = time.perf_counter() - start

        results.append({
            "query": query,
            "attempted": attempted,
            "chunks": len(chunks),
            "latency": latency
        })

    return results


def summarize(name, results):
    total = len(results)

    attempts = sum(r["attempted"] for r in results)
    successful = sum(r["chunks"] > 0 for r in results)

    return {
        "system": name,
        "attempts": attempts,
        "retrieval_rate": attempts / total * 100,
        "successful": successful,
        "success_rate": successful / total * 100,
        "average_chunks": statistics.mean(
            r["chunks"] for r in results
        ),
        "average_latency_ms": statistics.mean(
            r["latency"] for r in results
        ) * 1000
    }


def print_results(result):
    print(f"\nSystem: {result['system']}")
    print(f"Retrieval attempts: {result['attempts']}")
    print(f"Retrieval rate: {result['retrieval_rate']:.2f}%")
    print(f"Successful retrievals: {result['successful']}")
    print(f"Successful retrieval rate: {result['success_rate']:.2f}%")
    print(f"Average chunks: {result['average_chunks']:.2f}")
    print(f"Average latency: {result['average_latency_ms']:.2f} ms")


if __name__ == "__main__":

    print("Starting AdaptiveRAG evaluation...")

    print("\nWarming up embedding model...")
    retrieve("warmup query", top_k=1)

    print("\nBenchmarking Always-RAG...")
    always_results = benchmark_always_rag(TEST_QUERIES)

    print("\nBenchmarking AdaptiveRAG...")
    adaptive_results = benchmark_adaptive_rag(TEST_QUERIES)

    always = summarize("Always-RAG", always_results)
    adaptive = summarize("AdaptiveRAG", adaptive_results)

    print("\n" + "=" * 55)
    print("             BENCHMARK RESULTS")
    print("=" * 55)

    print_results(always)
    print_results(adaptive)

    print("\nEvaluation completed.")
    print("Latency excludes LLM generation.")
