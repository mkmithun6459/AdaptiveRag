import re
import json
import ollama


MODEL_NAME = "llama3:latest"

SYSTEM_PROMPT = """
You are a strict evidence auditor for a RAG system.

Evaluate whether the supplied evidence supports the question
and each answer-critical concept.

RULES:
1. Use ONLY the supplied evidence.
2. Never use outside knowledge or logical assumptions.
3. Evaluate every essential concept independently.
4. Supporting concepts are useful but are not mandatory.
5. Every supported concept must have an exact quotation.
6. Never invent or modify quotations.
7. A quotation must directly support its associated concept.
8. Related terminology alone is not sufficient evidence.
9. Copy quotations verbatim from the evidence.
10. Never combine separate sentences into one quotation.
11. If one sentence supports multiple concepts, return a
    separate supported_points entry for each concept.
12. Preserve the original wording, including pronouns.
13. Do not replace pronouns with inferred subject names.
LABEL DEFINITIONS:

SUFFICIENT:
The question is answerable and every essential concept is
explicitly supported.

PARTIAL:
At least one essential concept is supported, but one or more
essential concepts are missing.

INSUFFICIENT:
No essential concepts are explicitly supported.

Return valid JSON only:

{
    "label": "PARTIAL",
    "supported_points": [
        {
            "concept": "Sequence numbers",
            "claim": "TCP uses sequence numbers",
            "quote": "Exact quotation from evidence"
        }
    ],
    "missing_points": [
        "Retransmission mechanism"
    ],
    "reason": "Brief explanation"
}
"""


def find_explicit_quote(concept, evidence):
    """Find an exact sentence containing explicit evidence for a concept."""

    aliases = {
        "acknowledgments (acks)": ["acknowledgements", "acknowledgments"],
        "sequence numbers": ["sequence numbers"],
        "retransmission": ["retransmit"],
        "connection establishment": ["connection establishment"],
        "checksum": ["checksum"],
        "windowing": ["windowing"]
    }

    key = concept.lower().strip()
    sentences = re.split(r'(?<=[.!?])\s+', evidence)

    # Retransmission requires evidence of the actual action.
    if key in ("retransmission", "retransmission mechanism"):
        for sentence in sentences:
            normalized = sentence.lower()

            if re.search(r"\bcan\s+retransmit\s+(?:the\s+)?missing\s+data\b", normalized):
                return sentence.strip()

        return None

    terms = aliases.get(key, [key])

    for sentence in sentences:
        normalized = sentence.lower()

        if any(
            re.search(r'\b' + re.escape(term) + r'\b', normalized)
            for term in terms
        ):
            return sentence.strip()

    return None


def check_evidence(query, retrieved_chunks, required_concepts=None):

    if not retrieved_chunks:
        return {
            "label": "INSUFFICIENT",
            "supported_points": [],
            "missing_points": ["No evidence retrieved."],
            "reason": "No evidence was retrieved."
        }

    required_concepts = required_concepts or []

    essential = [
        item["concept"]
        for item in required_concepts
        if item.get("importance", "").upper() == "ESSENTIAL"
    ]

    supporting = [
        item["concept"]
        for item in required_concepts
        if item.get("importance", "").upper() == "SUPPORTING"
    ]

    evidence = "\n\n".join(
        f"Chunk {i} (source: {chunk['source']}):\n{chunk['content']}"
        for i, chunk in enumerate(retrieved_chunks, start=1)
    )

    user_prompt = f"""
QUESTION:
{query}

ESSENTIAL CONCEPTS:
{json.dumps(essential, indent=2)}

SUPPORTING CONCEPTS:
{json.dumps(supporting, indent=2)}

EVIDENCE:
{evidence}

Evaluate every essential concept independently.
Return missing essential concepts in missing_points.
A single sentence may support multiple concepts.
Identify every explicitly supported essential concept.
Copy the exact sentence without rewriting or combining it.
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        format="json",
        options={"temperature": 0}
    )

    try:
        result = json.loads(response["message"]["content"])

        supported_points = result.get("supported_points", [])
        missing_points = result.get("missing_points", [])

        if not isinstance(supported_points, list):
            raise ValueError("Invalid supported_points")

        if not isinstance(missing_points, list):
            raise ValueError("Invalid missing_points")

        
        verified_points = []

        for concept in essential + supporting:
            quote = find_explicit_quote(concept, evidence)

            if quote:
                verified_points.append({
                    "concept": concept,
                    "claim": f"Evidence explicitly mentions {concept}.",
                    "quote": quote
                })

        verified_concepts = {
            point["concept"] for point in verified_points
        }

        missing_essential = [
            concept for concept in essential
            if concept not in verified_concepts
        ]

        missing_points = missing_essential

        if not essential:
            label = "INSUFFICIENT"
        elif not missing_essential:
            label = "SUFFICIENT"
        elif len(missing_essential) < len(essential):
            label = "PARTIAL"
        else:
            label = "INSUFFICIENT"

        return {
            "label": label,
            "supported_points": verified_points,
            "missing_points": missing_points,
            "reason": result.get("reason", "")
        }

    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return {
            "label": "ERROR",
            "supported_points": [],
            "missing_points": [],
            "reason": "Invalid evidence evaluation."
        }
