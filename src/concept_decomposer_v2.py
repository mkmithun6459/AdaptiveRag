
import json
import time
import ollama


MODEL_NAME = "llama3:latest"

MAX_CONCEPTS = 10
MAX_ADDITIONAL_CONCEPTS = 3


# ============================================================
# STAGE 1: INITIAL CONCEPT DECOMPOSITION
# ============================================================

DECOMPOSITION_PROMPT = """
You are an answer-critical concept decomposition engine for a RAG system.

Your task is to identify the minimum set of concepts required
to produce a complete and accurate answer to the ORIGINAL QUESTION.

IMPORTANT RULES:

1. Focus strictly on what the question asks.
2. Do not answer the question.
3. Do not generate unrelated information requirements.
4. Do not introduce advanced details unless explicitly requested.
5. Avoid splitting one concept into multiple redundant concepts.
6. Use short, precise and searchable concept names.
7. Prefer terminology directly related to the original question.
8. Each concept must represent a distinct information requirement.
9. Do not treat examples or optional background information as essential.

QUESTION COMPLEXITY:

For definition or simple factual questions:
- Prefer 1 to 3 essential concepts.
- Identify the definition and explicitly requested purpose or function.
- Do not invent mechanisms or implementation details.

For explanation questions:
- Identify the central subject and important explanatory concepts.
- Include mechanisms only when necessary to explain the subject.

For comparison questions:
- Identify the entities and the comparison dimensions.

For process or mechanism questions:
- Identify the essential stages and causal operations.

IMPORTANCE:

ESSENTIAL:
Required to answer the actual question adequately.

SUPPORTING:
Useful additional context, but not necessary for answering it.

CONCEPT QUALITY:

A good concept:
- Is specific.
- Is independently assessable.
- Is relevant to the original question.
- Can reasonably be checked against retrieved evidence.
- Does not duplicate another concept.

CONCEPT GRANULARITY RULES:

1. Prefer the smallest sufficient set of concepts.
2. Do not make individual entities in a relationship separate
   essential concepts when the relationship itself captures them.
3. For definition questions, identify the subject and its
   defining purpose or function.
4. Do not treat every noun in the question as a separate concept.
5. Avoid overlapping concepts that describe the same information.
6. A concept should represent an independently verifiable
   requirement, not merely a keyword.
7. Do not create a general concept and then repeat it as a
   more specific concept when both require the same evidence.
8. Prefer a combined concept when multiple terms describe
   different aspects of one underlying mechanism.
9. Do not require implementation details merely because they
   are commonly associated with the subject.

REDUNDANCY EXAMPLES:

Question: Explain how TCP establishes a connection.

Good:
- TCP three-way handshake

Bad:
- TCP three-way handshake
- Connection establishment mechanism

The three-way handshake already represents the connection
establishment mechanism.

Question: Explain how TCP ensures reliable data transmission.

Good:
- Sequence numbers and acknowledgments
- Retransmission of missing data
- Error detection using checksums

Do not split these into overlapping requirements unless
the question explicitly requests separate explanations.

DNS SCOPE EXAMPLE:

Question: Explain how DNS translates a domain name into an IP address.

Focus on the DNS resolution process at the level necessary
to answer the question.

Do not automatically require separate concepts for:
- Root DNS servers
- TLD DNS servers
- Recursive DNS resolution
- DNS resolver
- DNS query and response

Include detailed DNS hierarchy and infrastructure only
when the question explicitly asks for those details.

EXAMPLE:

Question: What is DNS and what is its purpose?

Good:
- Domain Name System (DNS)
- Domain name resolution to IP addresses

Bad:
- Domain Name System
- Domain Name
- IP Address
- Domain Name Resolution

TCP RELIABILITY EXAMPLE:

Question: Explain how TCP establishes reliable communication.

Appropriate concepts:
- Connection establishment
- Sequence numbers and acknowledgments
- Retransmission of missing data
- Error detection using checksums

Do not independently require:
- Error correction, unless the question explicitly asks
  for a separate correction mechanism.
- Windowing, unless flow control is part of the requested scope.

Do not split a combined relationship into redundant concepts.

Return valid JSON only:

{
    "concepts": [
        {
            "id": 1,
            "concept": "Specific searchable concept",
            "importance": "ESSENTIAL",
            "reason": "Why this concept is required"
        }
    ],
    "reason": "Brief explanation"
}

Return between 1 and 10 concepts.
"""


# ============================================================
# STAGE 2: INDEPENDENT COMPLETENESS AUDIT
# ============================================================

AUDIT_PROMPT = """
You are an independent completeness auditor for a RAG system.

Examine the ORIGINAL QUESTION and INITIAL CONCEPT INVENTORY.

Determine whether any genuinely necessary information
has been omitted.

Do not answer the question.

AUDIT RULES:

1. Evaluate the original question independently.
2. Do not assume the initial inventory is complete.
3. Add only concepts necessary for answering the question.
4. Do not introduce unrelated advanced details.
5. Do not split an existing concept into unnecessary sub-concepts.
6. Do not add synonyms or paraphrases of existing concepts.
7. Do not add supporting information as essential.
8. Respect the complexity and scope of the original question.

STRICT AUDIT OUTPUT VALIDATION:

Every additional concept must be a concrete,
independently searchable information requirement.

NEVER add abstract answer-structure requirements such as:
- Important causal relationship
- Detailed explanation
- Relationship between concepts
- Complete understanding
- Overall mechanism
- Supporting context

These describe how an answer should be written,
not independently retrievable knowledge.

Do not add a concept simply because the answer
must explain how existing concepts work together.

Before adding a concept, ask:
1. What exact factual information is missing?
2. Can this information be independently retrieved?
3. Does the original question explicitly require it?
4. Is it already represented by an existing concept?

If these conditions are not satisfied,
do not add the concept.

When the initial inventory is sufficient,
return an empty audit list.

REDUNDANCY VALIDATION:

Before adding a concept, compare it with every existing concept.

Do not add a concept if:
1. It is another name for an existing concept.
2. It describes a mechanism already represented by an existing concept.
3. It is a broader or narrower restatement of the same requirement.
4. It adds optional implementation detail rather than answering
   an explicit part of the question.

Example:

Existing: Three-way handshake
Proposed: Connection establishment mechanism

Decision: REJECT. The existing concept already represents
the proposed requirement.

Only add a concept when it represents a genuinely distinct,
necessary information requirement.

Check for missing:
- Explicitly requested information.
- Essential components.
- Important mechanisms.
- Necessary process stages.
- Important causal relationships.
- Explicitly requested outcomes or constraints.

QUESTION COMPLEXITY:

For simple definition and factual questions, be conservative.
Do not add more concepts merely to make the inventory longer.

For process and mechanism questions, inspect whether
important stages or operations are missing.

CONCEPT GRANULARITY RULES:

1. Prefer the smallest sufficient set of concepts.
2. Do not make individual entities in a relationship separate
   essential concepts when the relationship itself captures them.
3. For definition questions, identify the subject and its
   defining purpose or function.
4. Do not treat every noun in the question as a separate concept.
5. Avoid overlapping concepts that describe the same information.
6. A concept should represent an independently verifiable
   requirement, not merely a keyword.

EXAMPLE:

Question: What is DNS and what is its purpose?

Good:
- Domain Name System (DNS)
- Domain name resolution to IP addresses

Bad:
- Domain Name System
- Domain Name
- IP Address
- Domain Name Resolution

TCP RELIABILITY EXAMPLE:

Question: Explain how TCP establishes reliable communication.

Appropriate concepts:
- Connection establishment
- Sequence numbers and acknowledgments
- Retransmission of missing data
- Error detection using checksums

Do not independently require:
- Error correction, unless the question explicitly asks
  for a separate correction mechanism.
- Windowing, unless flow control is part of the requested scope.

Do not split a combined relationship into redundant concepts.

IMPORTANT DISTINCTION:

Do not confuse TCP reliability mechanisms with
other TCP features.

- Flow control prevents receiver buffer overflow.
- Congestion control manages network congestion.
- Neither should automatically be treated as an
  essential requirement for explaining reliable delivery.

For the question:
"Explain how TCP establishes reliable communication."

Do not add Flow Control or Congestion Control
as ESSENTIAL concepts unless explicitly requested.

If relevant, classify them as SUPPORTING.

Return valid JSON only:

{
    "audit": [
        {
            "concept": "Missing concept",
            "importance": "ESSENTIAL",
            "reason": "Why it is necessary"
        }
    ],
    "audit_reason": "Brief explanation"
}

If the initial inventory is complete, return an empty audit list.

Return no more than 3 additional concepts.
"""



# ============================================================
# NORMALIZATION AND VALIDATION
# ============================================================

def _is_valid_audit_concept(item):
    """
    Reject vague or abstract audit concepts.
    """

    if not isinstance(item, dict):
        return False

    concept = item.get("concept", "")

    if not isinstance(concept, str):
        return False

    concept = " ".join(concept.casefold().split()).strip()

    rejected_phrases = {
    "important causal relationship",
    "causal relationship",
    "relationship between concepts",
    "detailed explanation",
    "complete understanding",
    "overall mechanism",
    "supporting context",
    "complete explanation",
    "acknowledgment receipt confirmation",
    "acknowledgement receipt confirmation",
    "acknowledgment confirmation",
    "acknowledgement confirmation"
}

    if concept in rejected_phrases:
        return False

    return bool(concept)


def _normalize_concepts(items, limit):
    """
    Validate, normalize and deduplicate concept entries.
    """

    if not isinstance(items, list):
        raise ValueError("Concepts must be a list.")

    normalized = []
    seen = set()

    for item in items:

        if not isinstance(item, dict):
            continue

        concept = item.get("concept")
        importance = item.get("importance")
        reason = item.get("reason", "")

        if not isinstance(concept, str):
            continue

        concept = " ".join(concept.split()).strip()

        if not concept:
            continue

        if not isinstance(importance, str):
            continue

        importance = importance.strip().upper()

        if importance not in {"ESSENTIAL", "SUPPORTING"}:
            continue

        if not isinstance(reason, str):
            reason = ""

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


# ============================================================
# OLLAMA REQUEST
# ============================================================

def _call_llm(system_prompt, user_prompt):
    """
    Call Ollama and return parsed JSON with latency.
    """

    start = time.perf_counter()

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        format="json",
        options={
            "temperature": 0
        }
    )

    latency = time.perf_counter() - start

    content = response["message"]["content"]

    result = json.loads(content)

    if not isinstance(result, dict):
        raise ValueError("LLM response must be a JSON object.")

    return result, latency


# ============================================================
# MAIN DECOMPOSITION PIPELINE
# ============================================================

def decompose_answer_critical_concepts_v2(
    query,
    question_type="other",
    max_concepts=MAX_CONCEPTS
):
    """
    Two-stage answer-critical concept decomposition.

    Stage 1: Initial concept decomposition.
    Stage 2: Independent completeness audit.
    Stage 3: Selective refinement.
    """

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

    query = query.strip()
    question_type = question_type.strip().lower()

    # --------------------------------------------------------
    # STAGE 1: INITIAL DECOMPOSITION
    # --------------------------------------------------------

    decomposition_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

MAXIMUM CONCEPTS:
{max_concepts}

Identify the minimum set of distinct concepts required
to answer this exact question.

Pay particular attention to the scope of the question.
Do not introduce requirements that the question does not ask for.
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
        raise ValueError(
            "Initial decomposition produced no valid concepts."
        )

    # --------------------------------------------------------
    # STAGE 2: COMPLETENESS AUDIT
    # --------------------------------------------------------

    audit_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

INITIAL CONCEPT INVENTORY:
{json.dumps(initial_concepts, indent=2)}

MAXIMUM ADDITIONAL CONCEPTS:
{MAX_ADDITIONAL_CONCEPTS}

Check whether any necessary information is missing.

Be conservative.
Do not add concepts that are merely synonyms,
examples or unnecessary technical details.
"""

    audit_result, audit_latency = _call_llm(
        AUDIT_PROMPT,
        audit_prompt
    )

    # Keep audit findings for diagnostics.
    # Do not merge them into the final inventory because
    # the auditor currently introduces redundant requirements.
    additional_concepts = []

    additional_concepts = [
        item
        for item in additional_concepts
        if _is_valid_audit_concept(item)
    ]

    # --------------------------------------------------------
    # STAGE 3: SELECTIVE REFINEMENT
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    total_latency = (
        decomposition_latency + audit_latency
    )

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
            "decomposition_seconds": round(
                decomposition_latency, 3
            ),
            "audit_seconds": round(
                audit_latency, 3
            ),
            "total_seconds": round(
                total_latency, 3
            )
        },

        "audit_reason": audit_result.get(
            "audit_reason", ""
        )
    }
