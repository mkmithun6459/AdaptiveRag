
import json
import ollama


MODEL_NAME = "llama3:latest"

SYSTEM_PROMPT = """
You are a strict evidence auditor for a RAG system.

Your task is to judge ONLY what the supplied text explicitly states.

CRITICAL RULES:

1. Never use your own knowledge to fill missing information.
2. Never treat related terminology as proof of an explanation.
3. Never treat an implication as explicit evidence.
4. Every supported claim must have an exact quotation from the
   supplied evidence.
5. Do not invent or modify quotations.
6. Repeated information does not count as additional evidence.

LABEL DEFINITIONS:

SUFFICIENT:
All important information requested by the question is explicitly
supported by the retrieved evidence.

PARTIAL:
The evidence explicitly supports at least one important part of
the question, but other important parts are missing.

INSUFFICIENT:
The evidence does not explicitly support any important part of
the question.

EXAMPLES:

Question: Explain the TCP handshake.
Evidence: TCP provides reliable, connection-oriented communication.
Correct label: INSUFFICIENT.
Reason: No handshake steps are described.

Question: What is the difference between TCP and UDP?
Evidence: TCP is connection-oriented. UDP is connectionless.
Correct label: SUFFICIENT.
Reason: Both sides of the requested comparison are explicitly
supported.

Question: Explain ACID properties.
Evidence: Transactions follow ACID properties: atomicity,
consistency, isolation and durability.
Correct label: PARTIAL.
Reason: The four properties are named but not explained.

Return valid JSON only, using this structure:

{
    "label": "PARTIAL",
    "supported_points": [
        {
            "claim": "A supported point",
            "quote": "Exact quotation copied from evidence"
        }
    ],
    "missing_points": [
        "An important missing detail"
    ],
    "reason": "Brief explanation"
}
"""


def check_evidence(query, retrieved_chunks):

    if not retrieved_chunks:
        return {
            "label": "INSUFFICIENT",
            "supported_points": [],
            "missing_points": ["No evidence retrieved."],
            "reason": "No evidence was retrieved."
        }

    evidence = "\n\n".join(
        f"Chunk {i} (source: {chunk['source']}):\n{chunk['content']}"
        for i, chunk in enumerate(retrieved_chunks, start=1)
    )

    user_prompt = f"""
QUESTION:
{query}

EVIDENCE:
{evidence}

Audit the evidence strictly.
Remember: related information and logical implications are
not explicit evidence.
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

        label = result.get("label", "").upper()

        if label not in {"SUFFICIENT", "PARTIAL", "INSUFFICIENT"}:
            raise ValueError("Invalid label")

        supported_points = result.get("supported_points", [])

        # Verify that every supporting quotation actually exists
        # in the retrieved evidence.
        verified_points = []

        for point in supported_points:
            quote = point.get("quote", "")

            if quote and quote in evidence:
                verified_points.append(point)

        # The model cannot claim support without an exact quotation.
        if not verified_points:
            label = "INSUFFICIENT"

        # If some quotations were fabricated or modified,
        # do not trust the original classification.
        if len(verified_points) != len(supported_points):
            label = "INSUFFICIENT"

        return {
            "label": label,
            "supported_points": verified_points,
            "missing_points": result.get("missing_points", []),
            "reason": result.get("reason", "")
        }

    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return {
            "label": "ERROR",
            "supported_points": [],
            "missing_points": [],
            "reason": "Invalid evidence evaluation."
        }
