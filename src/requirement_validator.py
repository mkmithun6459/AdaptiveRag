
import json
import re
import ollama


MODEL_NAME = "llama3:latest"

MAX_ADDITIONAL_REQUIREMENTS = 3
MAX_TOTAL_REQUIREMENTS = 8


SYSTEM_PROMPT = """

You are an answer-critical coverage auditor for a RAG system.

Your task is to determine whether a set of generated information
requirements adequately covers the user's original question.

Do not answer the question.
Do not use retrieved documents.
Do not assume that a topic is covered merely because related
terminology appears in a requirement.

VALIDATION PROCEDURE:

STEP 1: IDENTIFY ANSWER-CRITICAL CONCEPTS

Identify the distinct pieces of information necessary to answer
the user's question accurately.

Consider the question type:

- Definition: essential meaning and identity.
- Explanation: central concept and requested relationship.
- Comparison: concepts and requested comparison dimensions.
- Process: essential ordered stages and intermediate operations.
- Mechanism: components, internal operations, interactions,
  transformations and causal relationships.

Do not introduce unrelated or unnecessary advanced details.

STEP 2: MAP EXISTING REQUIREMENTS

For each answer-critical concept, determine whether at least one
existing requirement explicitly requests that information.

A concept is COVERED only if an existing requirement specifically
requests the information needed to explain that concept.

A requirement that mentions a related topic does not automatically
cover its underlying operation.

For example:
"Describe how a B-tree index is organized to support efficient lookup"
does not automatically cover:
- Searching from the root.
- Comparing keys to select child pointers.
- Traversing internal nodes to reach a target key.

STEP 3: IDENTIFY COVERAGE GAPS

Classify each concept as:
- COVERED
- PARTIALLY_COVERED
- MISSING

Do not mark a concept COVERED based only on broad or vague wording.

STEP 4: SELECTIVE REFINEMENT

Generate additional requirements only for important concepts
classified as MISSING or PARTIALLY_COVERED.

Each additional requirement must:
- Be specific and independently answerable.
- Address an identified coverage gap.
- Avoid duplicating existing requirements.
- Be directly relevant to the original question.

If no important gaps exist, return ADEQUATE.

Otherwise return INCOMPLETE.

LIMITS:
- Maximum 3 additional requirements.
- Maximum 8 final requirements.
- Never exceed these limits.

OUTPUT:

Return ONLY valid JSON:

{
    "status": "INCOMPLETE",
    "coverage_analysis": [
        {
            "concept": "An answer-critical concept",
            "coverage": "COVERED",
            "supporting_requirement": "An existing requirement"
        }
    ],
    "missing_aspects": [],
    "additional_requirements": [],
    "reason": "Brief explanation"
}
"""


def _normalize_requirements(requirements):
    """Normalize requirement strings and remove duplicates."""
    normalized = []
    seen = set()

    for requirement in requirements:
        if not isinstance(requirement, str):
            continue

        requirement = re.sub(r"\s+", " ", requirement).strip()

        if not requirement:
            continue

        key = requirement.casefold()

        if key not in seen:
            normalized.append(requirement)
            seen.add(key)

    return normalized



def validate_requirement_coverage(
    query,
    requirements,
    question_type="other",
    max_additional=MAX_ADDITIONAL_REQUIREMENTS,
    max_total=MAX_TOTAL_REQUIREMENTS,
):
    """Validate initial requirements and selectively add missing ones."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(requirements, list):
        raise TypeError("Requirements must be a list.")

    original_requirements = _normalize_requirements(requirements)

    if not original_requirements:
        return {
            "status": "ERROR",
            "coverage_analysis": [],
            "missing_aspects": [],
            "additional_requirements": [],
            "final_requirements": [],
            "changed": False,
            "reason": "No valid initial requirements were supplied.",
        }

    if max_additional < 0 or max_total < 1:
        raise ValueError("Requirement limits must be positive.")

    user_prompt = f"""
ORIGINAL QUESTION:
{query}

QUESTION TYPE:
{question_type}

EXISTING REQUIREMENTS:
{json.dumps(original_requirements, ensure_ascii=False, indent=2)}

Validate whether these requirements cover the essential information
needed to answer the original question.

Return the required JSON structure.
"""

    try:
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

        status = result.get("status", "").upper()

        if status not in {"ADEQUATE", "INCOMPLETE"}:
            raise ValueError(f"Invalid validation status: {status}")

        coverage_analysis = result.get("coverage_analysis", [])
        missing_aspects = result.get("missing_aspects", [])
        additional = result.get("additional_requirements", [])
        reason = result.get("reason", "")

        if not isinstance(coverage_analysis, list):
            raise ValueError("Invalid coverage_analysis format.")

        if not isinstance(missing_aspects, list):
            raise ValueError("Invalid missing_aspects format.")

        if not isinstance(additional, list):
            raise ValueError("Invalid additional_requirements format.")

        if not all(isinstance(item, dict) for item in coverage_analysis):
            raise ValueError("Coverage analysis entries must be objects.")

        allowed_coverage = {
            "COVERED",
            "PARTIALLY_COVERED",
            "MISSING",
        }

        for item in coverage_analysis:
            if not isinstance(item.get("concept"), str):
                raise ValueError("Invalid coverage concept.")

            if item.get("coverage") not in allowed_coverage:
                raise ValueError("Invalid coverage classification.")

            if not isinstance(item.get("supporting_requirement", ""), str):
                raise ValueError("Invalid supporting requirement.")

       # Normalize missing aspects returned as strings or objects.
        normalized_missing = []

        for item in missing_aspects:
            if isinstance(item, str):
                normalized_missing.append(item)

            elif isinstance(item, dict):
                concept = item.get("concept")
                if isinstance(concept, str) and concept.strip():
                    normalized_missing.append(concept)

            else:
                raise ValueError("Invalid missing aspect format.")

        # Normalize additional requirements returned as strings or objects.
        normalized_additional = []

        for item in additional:
            if isinstance(item, str):
                normalized_additional.append(item)

            elif isinstance(item, dict):
                requirement = item.get("requirement")
                if isinstance(requirement, str) and requirement.strip():
                    normalized_additional.append(requirement)

            else:
                raise ValueError("Invalid additional requirement format.")

        missing_aspects = _normalize_requirements(normalized_missing)
        additional = _normalize_requirements(normalized_additional)
        
        if not isinstance(reason, str):
            raise ValueError("Reason must be a string.")

        missing_aspects = _normalize_requirements(missing_aspects)
        additional = _normalize_requirements(additional)

        # Treat coverage analysis as an additional consistency signal.
        uncovered = [
            item["concept"]
            for item in coverage_analysis
            if item["coverage"] in {"MISSING", "PARTIALLY_COVERED"}
        ]

        if uncovered:
            status = "INCOMPLETE"
            missing_aspects = _normalize_requirements(
                missing_aspects + uncovered
            )

        if status == "ADEQUATE" and missing_aspects:
            status = "INCOMPLETE"
            
        # An INCOMPLETE decision without refinements is not useful.
        if status == "ADEQUATE":
            additional = []

        existing_keys = {
            item.casefold() for item in original_requirements
        }

        additional = [
            item for item in additional
            if item.casefold() not in existing_keys
        ]

        allowed_count = min(
            max_additional,
            max(0, max_total - len(original_requirements)),
        )

        additional = additional[:allowed_count]

        final_requirements = _normalize_requirements(
            original_requirements + additional
        )

        return {
            "status": status,
            "coverage_analysis": coverage_analysis,
            "missing_aspects": missing_aspects,
            "additional_requirements": additional,
            "final_requirements": final_requirements,
            "changed": len(final_requirements) > len(original_requirements),
            "reason": reason,
        }

    except Exception as error:
        print(f"Requirement validator error: {type(error).__name__}: {error}")

        return {
            "status": "ERROR",
            "coverage_analysis": [],
            "missing_aspects": [],
            "additional_requirements": [],
            "final_requirements": original_requirements,
            "changed": False,
            "reason": str(error),
        }