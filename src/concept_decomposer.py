import json
import ollama


MODEL_NAME = "llama3:latest"

MAX_CONCEPTS = 10


SYSTEM_PROMPT = """
You are an answer-critical concept decomposition engine for a
Retrieval-Augmented Generation (RAG) system.

Your task is to identify the distinct information concepts required
to produce a complete and accurate answer to the original question.

Do not answer the question.
Do not generate information requirements.
Do not evaluate existing requirements.

CONCEPT DECOMPOSITION RULES:

1. Identify the central subject and the information explicitly
   requested by the question.

2. Decompose the subject into distinct, independently explainable
   concepts.

3. Consider the question type:

   DEFINITION:
   - Meaning and identity.
   - Essential characteristics.
   - Purpose or role when requested.

   EXPLANATION:
   - Central concept.
   - Important properties.
   - Requested relationships and consequences.

   COMPARISON:
   - Entities being compared.
   - Relevant comparison dimensions.
   - Similarities and differences.

   PROCESS:
   - Essential stages.
   - Operations within stages.
   - Important intermediate transformations.
   - Final outcome.

   MECHANISM:
   - Main components.
   - Internal operations.
   - Interactions between components.
   - Data or state transformations.
   - Important causal relationships.

4. Avoid broad concepts that hide multiple distinct operations.

5. Do not create multiple concepts that express the same information.

6. Do not introduce unrelated advanced details.

7. Distinguish:
   - ESSENTIAL: Necessary to answer the question adequately.
   - SUPPORTING: Useful for a fuller explanation but not strictly
     necessary for a minimally adequate answer.

8. Concepts must be specific enough to be mapped to information
   requirements independently.

OUTPUT FORMAT:

Return only valid JSON:

{
    "concepts": [
        {
            "id": 1,
            "concept": "Specific answer-critical concept",
            "importance": "ESSENTIAL",
            "reason": "Why this concept matters to the question"
        }
    ],
    "reason": "Brief explanation of the decomposition"
}

Return between 1 and 10 concepts.
"""


def decompose_answer_critical_concepts(
    query,
    question_type="other",
    max_concepts=MAX_CONCEPTS,
):
    """Identify answer-critical concepts from an original question."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(question_type, str):
        raise TypeError("Question type must be a string.")

    if not isinstance(max_concepts, int) or not 1 <= max_concepts <= 10:
        raise ValueError("max_concepts must be between 1 and 10.")

    user_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

Identify the answer-critical concepts needed to answer this question.

Return the required JSON structure.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={"temperature": 0},
    )

    raw_response = response["message"]["content"]
    result = json.loads(raw_response)

    concepts = result.get("concepts")
    reason = result.get("reason", "")

    if not isinstance(concepts, list):
        raise ValueError("Invalid concepts format.")

    if not isinstance(reason, str):
        raise ValueError("Invalid decomposition reason.")

    if not concepts:
        raise ValueError("No concepts were generated.")

    normalized = []
    seen = set()

    for item in concepts:
        if not isinstance(item, dict):
            raise ValueError("Concept entries must be objects.")

        concept = item.get("concept")
        importance = item.get("importance")
        concept_reason = item.get("reason")

        if not isinstance(concept, str) or not concept.strip():
            raise ValueError("Invalid concept text.")

        if importance not in {"ESSENTIAL", "SUPPORTING"}:
            raise ValueError("Invalid concept importance.")

        if not isinstance(concept_reason, str):
            raise ValueError("Invalid concept reason.")

        concept = " ".join(concept.split())
        key = concept.casefold()

        if key in seen:
            continue

        normalized.append({
            "id": len(normalized) + 1,
            "concept": concept,
            "importance": importance,
            "reason": concept_reason.strip(),
        })

        seen.add(key)

        if len(normalized) >= max_concepts:
            break

    if not normalized:
        raise ValueError("No valid concepts remain after normalization.")

    return {
        "concepts": normalized,
        "reason": reason.strip(),
        "concept_count": len(normalized),
    }
