
import json
from pathlib import Path

DATASET = [
    # Python
    {"query": "What is Python?", "expected_sources": ["python.txt"], "type": "answerable"},
    {"query": "What are Python's main features?", "expected_sources": ["python.txt"], "type": "answerable"},
    {"query": "How does Python handle variables?", "expected_sources": ["python.txt"], "type": "answerable"},
    {"query": "What is dynamic typing in Python?", "expected_sources": ["python.txt", "python_advanced.txt"], "type": "answerable"},

    # Advanced Python
    {"query": "Explain Python decorators.", "expected_sources": ["python_advanced.txt"], "type": "answerable"},
    {"query": "What are generators in Python?", "expected_sources": ["python_advanced.txt"], "type": "answerable"},
    {"query": "How does Python memory management work?", "expected_sources": ["python_advanced.txt"], "type": "answerable"},
    {"query": "What is the Global Interpreter Lock?", "expected_sources": ["python_advanced.txt"], "type": "answerable"},

    # Java
    {"query": "How does Java execute programs?", "expected_sources": ["java.txt"], "type": "answerable"},
    {"query": "What is Java bytecode?", "expected_sources": ["java.txt"], "type": "answerable"},
    {"query": "What is the role of the JVM?", "expected_sources": ["java.txt"], "type": "answerable"},
    {"query": "How is Java platform independent?", "expected_sources": ["java.txt"], "type": "answerable"},

    # C++
    {"query": "What is C++?", "expected_sources": ["cpp.txt"], "type": "answerable"},
    {"query": "Explain pointers in C++.", "expected_sources": ["cpp.txt"], "type": "answerable"},
    {"query": "What is object oriented programming in C++?", "expected_sources": ["cpp.txt"], "type": "answerable"},
    {"query": "What is the difference between stack and heap memory in C++?", "expected_sources": ["cpp.txt"], "type": "answerable"},

    # Operating systems
    {"query": "What is an operating system?", "expected_sources": ["operating_systems.txt"], "type": "answerable"},
    {"query": "Explain process scheduling.", "expected_sources": ["operating_systems.txt"], "type": "answerable"},
    {"query": "What is virtual memory?", "expected_sources": ["operating_systems.txt"], "type": "answerable"},
    {"query": "What is the difference between a process and a thread?", "expected_sources": ["operating_systems.txt"], "type": "answerable"},

    # Databases
    {"query": "What is a database?", "expected_sources": ["databases.txt"], "type": "answerable"},
    {"query": "Explain SQL joins.", "expected_sources": ["databases.txt"], "type": "answerable"},
    {"query": "What are database transactions?", "expected_sources": ["databases.txt"], "type": "answerable"},
    {"query": "Explain ACID properties.", "expected_sources": ["databases.txt"], "type": "answerable"},

    # Computer networks
    {"query": "What is a computer network?", "expected_sources": ["computer_networks.txt"], "type": "answerable"},
    {"query": "Explain the TCP handshake.", "expected_sources": ["computer_networks.txt"], "type": "answerable"},
    {"query": "What is the difference between TCP and UDP?", "expected_sources": ["computer_networks.txt"], "type": "answerable"},
    {"query": "What is an IP address?", "expected_sources": ["computer_networks.txt"], "type": "answerable"},

    # Machine learning
    {"query": "What is machine learning?", "expected_sources": ["machine_learning.txt"], "type": "answerable"},
    {"query": "Explain supervised learning.", "expected_sources": ["machine_learning.txt"], "type": "answerable"},
    {"query": "What is overfitting?", "expected_sources": ["machine_learning.txt"], "type": "answerable"},
    {"query": "What is the difference between classification and regression?", "expected_sources": ["machine_learning.txt"], "type": "answerable"},

    # Linux
    {"query": "What is Linux?", "expected_sources": ["linux.txt"], "type": "answerable"},
    {"query": "Explain Linux file permissions.", "expected_sources": ["linux.txt"], "type": "answerable"},
    {"query": "What does the chmod command do?", "expected_sources": ["linux.txt"], "type": "answerable"},
    {"query": "What is a Linux process?", "expected_sources": ["linux.txt"], "type": "answerable"},

    # RAG
    {"query": "What is retrieval augmented generation?", "expected_sources": ["rag_systems.txt"], "type": "answerable"},
    {"query": "Explain vector databases in RAG.", "expected_sources": ["rag_systems.txt"], "type": "answerable"},
    {"query": "What is semantic search?", "expected_sources": ["rag_systems.txt"], "type": "answerable"},
    {"query": "Why does RAG reduce hallucinations?", "expected_sources": ["rag_systems.txt"], "type": "answerable"},

    # Unanswerable / conversational
    {"query": "What is quantum computing?", "expected_sources": [], "type": "unanswerable"},
    {"query": "Who won the FIFA World Cup in 2022?", "expected_sources": [], "type": "unanswerable"},
    {"query": "What is the capital of Japan?", "expected_sources": [], "type": "unanswerable"},
    {"query": "Tell me about the history of ancient Rome.", "expected_sources": [], "type": "unanswerable"},
    {"query": "Hello", "expected_sources": [], "type": "conversational"},
    {"query": "Thank you", "expected_sources": [], "type": "conversational"},
]


def generate_dataset():
    project_dir = Path(__file__).resolve().parent.parent
    output_path = project_dir / "evaluation" / "retrieval_dataset.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(DATASET, file, indent=4, ensure_ascii=False)

    print(f"Created: {output_path}")
    print(f"Total test queries: {len(DATASET)}")


if __name__ == "__main__":
    generate_dataset()
