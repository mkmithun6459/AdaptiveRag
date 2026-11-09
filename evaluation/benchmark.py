
import json
import time
import statistics
from pathlib import Path

import ollama

from src.classifier import classify_query
from src.retriever import retrieve
from src.generator import generate_answer, MODEL_NAME

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "evaluation" / "retrieval_dataset.json"

TOP_K = 2
WARMUP_QUERY = "What is Python?"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def warmup():
    print("Warming up embedding model...")
    retrieve(WARMUP_QUERY, top_k=TOP_K)

    print("Warming up Ollama...")
    ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": "Reply with OK."}
        ],
        options={"temperature": 0}
    )


def run_always_rag(query):
    start = time.perf_counter()

    chunks = retrieve(query, top_k=TOP_K)

    answer = generate_answer(
        query=query,
        retrieved_chunks=chunks,
        retrieval_attempted=True
    )

    latency = time.perf_counter() - start

    return {
        "query": query,
        "answer": answer,
        "retrieval_attempted": True,
        "chunk_count": len(chunks),
        "sources": list(dict.fromkeys(
            chunk["source"] for chunk in chunks
        )),
        "latency_ms": latency * 1000
    }


def run_adaptive_rag(query):
    start = time.perf_counter()

    decision = classify_query(query)

    chunks = []

    if decision["retrieve"]:
        chunks = retrieve(
            query,
            top_k=decision["top_k"]
        )

    answer = generate_answer(
        query=query,
        retrieved_chunks=chunks,
        retrieval_attempted=decision["retrieve"]
    )

    latency = time.perf_counter() - start

    return {
        "query": query,
        "answer": answer,
        "retrieval_attempted": decision["retrieve"],
        "chunk_count": len(chunks),
        "sources": list(dict.fromkeys(
            chunk["source"] for chunk in chunks
        )),
        "latency_ms": latency * 1000
    }


def percentile(values, percentile_value):
    ordered = sorted(values)

    if not ordered:
        return 0

    index = round(
        (len(ordered) - 1) * percentile_value / 100
    )

    return ordered[index]


def summarize(name, results):
    latencies = [
        result["latency_ms"] for result in results
    ]

    attempts = sum(
        result["retrieval_attempted"] for result in results
    )

    total = len(results)

    return {
        "system": name,
        "queries": total,
        "retrieval_attempts": attempts,
        "retrieval_rate": attempts / total * 100,
        "average_latency_ms": statistics.mean(latencies),
        "median_latency_ms": statistics.median(latencies),
        "p95_latency_ms": percentile(latencies, 95),
        "average_chunks": statistics.mean(
            result["chunk_count"] for result in results
        )
    }


def print_summary(summary):
    print(f"\nSystem: {summary['system']}")
    print(f"Queries: {summary['queries']}")
    print(f"Retrieval attempts: {summary['retrieval_attempts']}")
    print(f"Retrieval rate: {summary['retrieval_rate']:.2f}%")
    print(f"Average chunks: {summary['average_chunks']:.2f}")
    print(f"Average latency: {summary['average_latency_ms']:.2f} ms")
    print(f"Median latency: {summary['median_latency_ms']:.2f} ms")
    print(f"P95 latency: {summary['p95_latency_ms']:.2f} ms")


def main():
    dataset = load_dataset()

    # All query types are included in this benchmark.
    queries = [item["query"] for item in dataset]

    print("=" * 55)
    print("       ADAPTIVERAG vs ALWAYS-RAG")
    print("=" * 55)

    warmup()

    always_results = []
    adaptive_results = []

    print("\nRunning Always-RAG...")

    for index, query in enumerate(queries, 1):
        print(f"Always-RAG: {index}/{len(queries)}")
        always_results.append(run_always_rag(query))

    print("\nRunning AdaptiveRAG...")

    for index, query in enumerate(queries, 1):
        print(f"AdaptiveRAG: {index}/{len(queries)}")
        adaptive_results.append(run_adaptive_rag(query))

    always_summary = summarize(
        "Always-RAG", always_results
    )

    adaptive_summary = summarize(
        "AdaptiveRAG", adaptive_results
    )

    print("\n" + "=" * 55)
    print("             BENCHMARK RESULTS")
    print("=" * 55)

    print_summary(always_summary)
    print_summary(adaptive_summary)

    print("\n" + "=" * 55)
    print("Benchmark completed.")
    print("Latency includes retrieval and LLM generation.")
    print("=" * 55)

    output = {
        "always_rag": always_results,
        "adaptive_rag": adaptive_results,
        "summaries": {
            "always_rag": always_summary,
            "adaptive_rag": adaptive_summary
        }
    }

    output_path = (
        PROJECT_DIR / "evaluation" / "benchmark_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
