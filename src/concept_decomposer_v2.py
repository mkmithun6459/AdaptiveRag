
import json
import time
import ollama


MODEL_NAME = "llama3:latest"

MAX_CONCEPTS = 10
MAX_ADDITIONAL_CONCEPTS = 3


DECOMPOSITION_PROMPT = """
You are an answer-critical concept decomposition engine for a RAG system.

Identify the distinct concepts required to produce a complete answer
to the original question.

Do not answer the question.
Do not generate information requirements.

Consider:
- Central subject and explicitly requested information.
- Components and their roles.
- Internal operations and mechanisms.
- Processes and their stages.
- Intermediate transformations.
- Causal relationships and outcomes.

Avoid unrelated details and duplicate concepts.

Classify each concept:
ESSENTIAL: Necessary for an adequate answer.
SUPPORTING: Useful but not strictly necessary.

Return only valid JSON:

{
    "concepts": [
        {
            "id": 1,
            "concept": "Specific concept",
            "importance": "ESSENTIAL",
            "reason": "Why it matters"
        }
    ],
    "reason": "Brief explanation"
}

Return between 1 and 10 concepts.
"""


AUDIT_PROMPT = """
You are an independent completeness auditor for a RAG system.

Your task is to examine whether an initial concept inventory covers
the information needed to answer the ORIGINAL QUESTION.

Do not answer the question.

Inspect the original question independently rather than assuming
the initial inventory is complete.

Check for missing:
1. Answer-critical components.
2. Important operations and mechanisms.
3. Essential process stages and their sequence.
4. Intermediate transformations.
5. Important relationships and causal steps.
6. Explicitly requested outcomes or constraints.

Do not repeat concepts already adequately represented.

Only identify genuinely missing answer-critical concepts.
Do not introduce unrelated advanced details.

Return only valid JSON:

{
    "audit": [
        {
            "concept": "Missing concept",
            "importance": "ESSENTIAL",
            "reason": "Why it is missing and necessary"
        }
    ],
    "audit_reason": "Brief explanation"
}

If no important concepts are missing, return an empty audit list.
Return no more than 3 additional concepts.
"""


def _normalize_concepts(items, limit):
    """Validate, normalize and deduplicate concept entries."""

    if not isinstance(items, list):
        raise ValueError("Concepts must be a list.")

    normalized = []
    seen = set()

    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Concept entries must be objects.")

        concept = item.get("concept")
        importance = item.get("importance")
        reason = item.get("reason")

        if not isinstance(concept, str) or not concept.strip():
            raise ValueError("Invalid concept text.")

        if importance not in {"ESSENTIAL", "SUPPORTING"}:
            raise ValueError("Invalid concept importance.")

        if not isinstance(reason, str):
            raise ValueError("Invalid concept reason.")

        concept = " ".join(concept.split())
        key = concept.casefold()

        if key in seen:
            continue

        normalized.append({
            "id": len(normalized) + 1,
            "concept": concept,
            "importance": importance,
            "reason": reason.strip()
        })

        seen.add(key)

        if len(normalized) >= limit:
            break

    return normalized


def _call_llm(system_prompt, user_prompt):
    """Call Ollama and measure generation latency."""

    start = time.perf_counter()

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        format="json",
        options={"temperature": 0}
    )

    latency = time.perf_counter() - start
    content = response["message"]["content"]

    return json.loads(content), latency


def decompose_answer_critical_concepts_v2(
    query,
    question_type="other",
    max_concepts=MAX_CONCEPTS
):
    """Decompose, audit and selectively refine answer-critical concepts."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(question_type, str):
        raise TypeError("Question type must be a string.")

    if (
        not isinstance(max_concepts, int)
        or isinstance(max_concepts, bool)
        or not 1 <= max_concepts <= MAX_CONCEPTS
    ):
        raise ValueError("max_concepts must be between 1 and 10.")

    # STAGE 1: Initial decomposition

    decomposition_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

Identify the answer-critical concepts.
"""

    initial_result, decomposition_latency = _call_llm(
        DECOMPOSITION_PROMPT,
        decomposition_prompt
    )

    initial_concepts = _normalize_concepts(
        initial_result.get("concepts"),
        max_concepts
    )

    if not initial_concepts:
        raise ValueError("Initial decomposition produced no concepts.")

    # STAGE 2: Completeness audit

    audit_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

INITIAL CONCEPT INVENTORY:
{json.dumps(initial_concepts, indent=2)}

Identify only important concepts missing from this inventory.
"""

    audit_result, audit_latency = _call_llm(
        AUDIT_PROMPT,
        audit_prompt
    )

    additional_concepts = _normalize_concepts(
        audit_result.get("audit"),
        MAX_ADDITIONAL_CONCEPTS
    )

    # STAGE 3: Selective refinement

    final_concepts = list(initial_concepts)
    existing = {
        item["concept"].casefold()
        for item in final_concepts
    }

    added_concepts = []

    for item in additional_concepts:
        key = item["concept"].casefold()

        if key in existing:
            continue

        if len(final_concepts) >= max_concepts:
            break

        new_item = {
            "id": len(final_concepts) + 1,
            "concept": item["concept"],
            "importance": item["importance"],
            "reason": item["reason"]
        }

        final_concepts.append(new_item)
        added_concepts.append(new_item)
        existing.add(key)

    return {
        "initial_concepts": initial_concepts,
        "audit": additional_concepts,
        "added_concepts": added_concepts,
        "final_concepts": final_concepts,
        "initial_count": len(initial_concepts),
        "audit_count": len(additional_concepts),
        "added_count": len(added_concepts),
        "final_count": len(final_concepts),
        "changed": len(added_concepts) > 0,
        "latency": {
            "decomposition_seconds": round(decomposition_latency, 3),
            "audit_seconds": round(audit_latency, 3),
            "total_seconds": round(
                decomposition_latency + audit_latency, 3
            )
        },
        "audit_reason": audit_result.get("audit_reason", "")
    }
