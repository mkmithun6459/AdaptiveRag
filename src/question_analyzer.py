
import json
import ollama

MODEL_NAME = "llama3:latest"




SYSTEM_PROMPT = """
You are a question requirement analyzer for a RAG system.

Your task is to convert a user's question into
specific, atomic information requirements.

Do not answer the question.
Do not assume retrieved documents contain the information.

QUESTION TYPES:
- definition
- explanation
- comparison
- process
- mechanism
- advantages_disadvantages
- factual
- other

REQUIREMENT RULES:

1. Each requirement must describe one specific
   piece of information that can be checked in evidence.

2. Never simply repeat the user's question.

3. Avoid vague requirements such as:
   "Explain the process"
   "Describe how it works"
   "Discuss the topic"

4. For comparisons:

   a. Identify every concept being compared.

   b. Generate one requirement for each concept
      when understanding its individual characteristics
      is necessary for the comparison.

   c. Identify the specific comparison dimensions
      implied by the question.

   d. Each comparison requirement MUST explicitly name
      the concepts and the dimension being compared.

   e. Never use vague phrases such as:
      "Compare the concepts using relevant characteristics."

   f. Do not invent comparison dimensions unrelated
      to the question.

   g. For ordinary two-concept comparisons, aim for:
      - One requirement describing the first concept.
      - One requirement describing the second concept.
      - One or more requirements comparing them
        using specific dimensions.

   h. Do not combine multiple independent dimensions
      into one requirement when they can be checked separately.
   
   i. For every comparison question, generate
      comparison requirements using explicit dimensions.

   j. A comparison requirement must follow this structure:
      "Compare [Concept A] and [Concept B]
       in terms of [Specific Dimension]."

   k. Never generate a comparison requirement that
      only says "Compare A and B" without a dimension.

   l. If the question does not specify dimensions,
      infer only the most fundamental dimensions
      needed to explain the concepts accurately.

5. For processes:
   Identify the important steps in their correct order.

6. For mechanisms:
   Identify the important internal operations.

7. For definitions:
   Identify the concept and its essential meaning.

8. For advantages and disadvantages:
   Identify benefits and drawbacks separately.

9. Generate only the requirements necessary to cover
   the essential information requested by the question.

10. Prioritize complete answer-critical coverage while
    avoiding redundant or unrelated requirements.

11. Do not introduce advanced concepts unless explicitly
    requested by the question.

12. For introductory questions, prioritize fundamental
    concepts over advanced variations.

ANSWER-CRITICAL COVERAGE:

13. Before generating requirements, identify:
    - The central subject of the question.
    - What the user specifically wants to understand.
    - The essential information needed to answer it accurately.

14. Requirements must cover the answer-critical information,
    not merely related subtopics.

15. PROCESS QUESTIONS:
- Identify the starting input or initial state.
- Identify the essential stages in their correct order.
- Include important intermediate operations and transformations.
- Explain decisions or interactions between stages when necessary.
- Identify the final output or outcome.
- Do not skip essential intermediate stages merely to minimize the number of requirements.
- Do not generate one requirement for every minor action. Focus on independently meaningful stages.

16. MECHANISM QUESTIONS:
- Focus on how the system or concept works internally, not merely what it does or why it is useful.
- Identify the relevant components and their responsibilities.
- Identify the essential operations performed by those components.
- Explain how components interact and how information or data flows between them.
- Include important transformations and causal relationships.
- Include verification, failure handling, or recovery operations only when they are central to understanding the mechanism.
- Preserve the operational sequence when order matters.
- Do not substitute benefits, applications, or definitions for internal operation.
- Do not introduce unrelated implementation details or comparisons.

STRUCTURED DECOMPOSITION SELF-CHECK:
Before finalizing process or mechanism requirements:
1. Have all essential operations or stages been covered?
2. Are important intermediate transformations represented?
3. Are component interactions and causal relationships covered where relevant?
4. Is the final outcome explained where relevant?
5. Can each requirement be independently answered and evaluated?
6. Are any requirements redundant or unrelated?

These are reasoning dimensions, not mandatory output requirements. Select only dimensions relevant to the question.


17. For explanation questions:
    - Identify the main concept and the specific reason,
      relationship, or behavior being asked about.
    - Include the essential supporting concepts needed
      to explain that relationship.

18. PRECISION AND SCOPE:
    - Every requirement must directly contribute to answering
      the user's question.
    - Do not add comparisons unless comparison is requested.
    - Do not add optional features, variations, or unrelated
      subtopics merely because they are associated with
      the subject.
    - Avoid repeating the same information in different words.

19. Before returning the requirements, check:
    - Are all essential parts of the question covered?
    - Are important intermediate steps or operations missing?
    - Does every requirement directly support the answer?
    - Can each requirement be independently checked against
      retrieved evidence?

EXAMPLES:

Question:
Explain the TCP three-way handshake step by step.

Requirements:
- Explain the initial SYN message from the client.
- Explain the SYN-ACK response from the server.
- Explain the final ACK from the client.
- Explain how the exchange establishes a connection.

Question:
How does DNS resolve a domain name?

Requirements:
- Explain the role of the DNS resolver.
- Explain how DNS servers are queried.
- Explain how the IP address is obtained and returned.

Question:
What happens during a database transaction?

Requirements:
- Explain how a transaction begins.
- Explain how database operations are executed.
- Explain how a transaction is committed or rolled back.

Question:
What is Python?

Requirements:
- Identify Python as a programming language.
- Explain its basic purpose.

Keep requirements focused on essential answer-critical information.
Do not omit essential operations, stages, or components merely
to reduce the number of requirements.
Do not add advanced details unless necessary to answer the question.

REQUIREMENT LIMITS:

Generate between 1 and 5 requirements for ordinary questions.

Explicitly enumerated questions may require more than 5
requirements, up to a maximum of 8.

Never omit explicitly requested components merely to
satisfy the ordinary requirement limit.

For example, when asked about all seven OSI layers,
generate requirements covering all seven layers.
Return ONLY valid JSON:

{
    "question_type": "process",
    "requirements": [
        "Explain the first essential step"
    ]
}
"""

import re


def classify_question(query):
    """Classify questions using explicit linguistic intent patterns."""

    text = query.lower().strip()

    # 1. Comparison
    if re.search(
        r"\b(difference between|differences between|"
        r"compare|comparison|contrast|similarities between)\b",
        text
    ):
        return "comparison"

    # 2. Advantages and disadvantages
    if re.search(
        r"\b(advantages and disadvantages|pros and cons|"
        r"benefits and drawbacks)\b",
        text
    ):
        return "advantages_disadvantages"

    # 3. Process: explicit sequences, steps and lifecycle descriptions
    if re.search(
        r"\b(step by step|steps involved|steps to|"
        r"steps? .{1,60} follows?|"
        r"stages involved|stages? .{1,60} follows?|"
        r"sequence of events|sequence of steps|"
        r"order of events|lifecycle of|life cycle of|"
        r"procedure|process of|"
        r"what happens during|"
        r"how .* resolve|how .* happen)\b",
        text
    ):
        return "process"

    # 4. Internal mechanisms and technical operations
    mechanism_patterns = [
        r"\b(internally|internal working|working mechanism)\b",
        r"\bhow does .+ work(?: internally)?\b",
        r"\bhow .+ works(?: internally)?\b",
        r"\bhow .+ manages? .+ internally\b",
        r"\bhow .+ (translates?|identifies?|distributes?|locates?|verifies?|encrypts?|decrypts?|allocates?|routes?|schedules?|supports?|reduces?)\b",
        r"\bhow .+ protects? .+ using\b",
        r"\bhow .+ provides? .+(authenticity|integrity|confidentiality|verification)\b",
    ]

    if any(re.search(pattern, text) for pattern in mechanism_patterns):
        return "mechanism"

    # 5. Explicit factual questions
    if re.search(
        r"\b(default port|port number|which layer|"
        r"which protocol|which data structure|"
        r"what status code|what year|how many)\b",
        text
    ):
        return "factual"

    # 6. Explicit definitions
    if re.match(r"^(define|what is|what are)\b", text):
        return "definition"
    
    # Explicit why-questions about benefits or improvements
    if re.match(
        r"^why does .+ (improve|benefit|help)\b",
        text
    ):
        return "explanation"
    
    # 7. Explanations
    if re.match(r"^(explain|describe|discuss)\b", text):
        return "explanation"

    return None



def generate_comparison_requirements(query):
    """Generate and validate comparison requirements."""

    comparison_prompt = """
    Identify the two actual concepts being compared.

    Generate at most FIVE fundamental, non-redundant
    comparison dimensions.

    Return JSON using this structure:

    {
        "concept1": "First concept",
        "concept2": "Second concept",
        "dimensions": [
            {"dimension": "Specific dimension"}
        ]
    }

    Concepts must represent the actual subjects
    of the comparison. Do not replace them with
    broad category names.

    Do not answer the question.
    """

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": comparison_prompt},
            {"role": "user", "content": query}
        ],
        format="json",
        options={"temperature": 0}
    )

    result = json.loads(response["message"]["content"])

    raw_requirements = result.get("requirements")
    normalized = []
    seen = set()

    # Support top-level concepts + dimensions.
    if isinstance(result.get("dimensions"), list):
        concept1 = result.get("concept1")
        concept2 = result.get("concept2")

        for item in result["dimensions"]:
            if isinstance(item, dict):
                raw_requirements = raw_requirements or []
                raw_requirements.append({
                    "concept1": concept1,
                    "concept2": concept2,
                    "dimension": item.get("dimension")
                })

    # Support a list of comparison objects.
    if isinstance(raw_requirements, list):
        for item in raw_requirements:

            if not isinstance(item, dict):
                continue

            c1 = item.get("concept1")
            c2 = item.get("concept2")
            dimension = item.get("dimension")

            if not all(
                isinstance(v, str) and v.strip()
                for v in [c1, c2, dimension]
            ):
                continue

            c1 = c1.strip()
            c2 = c2.strip()
            dimension = dimension.strip()

            # Reject identical concepts.
            if c1.lower() == c2.lower():
                continue

            # Basic concept validation:
            # allow the model's concept name when it appears
            # as a meaningful word/phrase in the question.
            import re

            query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
            concept1_words = set(re.findall(r"[a-z0-9]+", c1.lower()))
            concept2_words = set(re.findall(r"[a-z0-9]+", c2.lower()))

            if not concept1_words.intersection(query_words):
                continue

            if not concept2_words.intersection(query_words):
                continue

            requirement = (
                f"Compare {c1} and {c2} "
                f"in terms of {dimension}."
            )

            key = requirement.lower()

            if key not in seen:
                seen.add(key)
                normalized.append(requirement)

    if len(normalized) < 2:
        raise ValueError(
            "Insufficient valid comparison dimensions generated."
        )

    return normalized[:5]


def normalize_requirements(requirements):
    """Normalize supported requirement formats and remove duplicates."""

    if not isinstance(requirements, list):
        raise ValueError("Requirements must be a list.")

    normalized = []
    seen = set()
    discarded = 0

    for item in requirements:
        requirement = None

        if isinstance(item, str):
            requirement = item.strip()

        elif isinstance(item, dict):
            # Direct requirement formats
            for key in ("requirement", "description", "text"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    requirement = value.strip()
                    break

            # Concept with supporting information
            if requirement is None:
                concept = item.get("concept")
                information = item.get("information")

                if isinstance(information, str) and information.strip():
                    requirement = information.strip()
                elif isinstance(concept, str) and concept.strip():
                    requirement = f"Explain {concept.strip()}."

            # Explicit comparison format
            if requirement is None:
                concepts = item.get("concepts")
                dimensions = item.get("dimensions")

                if (
                    isinstance(concepts, list)
                    and concepts
                    and all(isinstance(c, str) and c.strip() for c in concepts)
                ):
                    requirement = "Compare " + " and ".join(
                        c.strip() for c in concepts
                    )

                    if isinstance(dimensions, list) and dimensions:
                        valid_dimensions = [
                            d.strip()
                            for d in dimensions
                            if isinstance(d, str) and d.strip()
                        ]

                        if valid_dimensions:
                            requirement += (
                                " in terms of " + ", ".join(valid_dimensions)
                            )

                    requirement += "."

        if not requirement:
            discarded += 1
            continue

        key = requirement.casefold()

        if key in seen:
            discarded += 1
            continue

        seen.add(key)
        normalized.append(requirement)

    return normalized, discarded



def get_explicit_requirement_limit(query):
    """Return the explicitly requested item count, capped at 8."""

    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10
    }

    pattern = (
        r"\b(?:all\s+)?"
        r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
        r"\s+(?:osi\s+)?"
        r"(?:layers|steps|stages|phases|components|items)\b"
    )

    match = re.search(pattern, query.lower())

    if not match:
        return 5

    requested = match.group(1)

    if requested.isdigit():
        count = int(requested)
    else:
        count = number_words[requested]

    return min(max(count, 1), 8)


def analyze_question(query):
    """Analyze a question and identify its essential information requirements."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query}
        ],
        format="json",
        options={"temperature": 0}
    )

    try:
        result = json.loads(response["message"]["content"])

        question_type = result.get("question_type")
        requirements = result.get("requirements")

        # Apply the rule-based classification override.
        rule_based_type = classify_question(query)

        if rule_based_type:
            question_type = rule_based_type

        allowed_types = {
            "definition",
            "explanation",
            "comparison",
            "process",
            "mechanism",
            "advantages_disadvantages",
            "factual",
            "other"
        }

        if question_type not in allowed_types:
            raise ValueError("Invalid question type returned by model.")

        # Comparison questions retain their specialized generation.
        if question_type == "comparison":
            requirements = generate_comparison_requirements(query)
        valid_requirements, discarded_count = normalize_requirements(
            requirements
        )

        if question_type == "comparison":
            filtered_requirements = [
                item for item in valid_requirements
                if item.strip().lower()
                != "compare the concepts using their relevant characteristics."
            ]

            discarded_count += (
                len(valid_requirements) - len(filtered_requirements)
            )

            valid_requirements = filtered_requirements

            if not any(
                item.lower().startswith("compare ")
                for item in valid_requirements
            ):
                raise ValueError(
                    "Comparison analysis did not produce a specific comparison requirement."
                )

        if not valid_requirements:
            raise ValueError("No valid requirements returned.")

        # Enforce the requirement limit.
        maximum = get_explicit_requirement_limit(query)

        if len(valid_requirements) > maximum:
            discarded_count += len(valid_requirements) - maximum
            valid_requirements = valid_requirements[:maximum]

        return {
            "question_type": question_type,
            "requirements": valid_requirements,
            "discarded_requirement_count": discarded_count
        }

    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"Could not parse question analysis: {error}"
        ) from error

if __name__ == "__main__":

    test_queries = [
        "What is Python?",
        "Explain the difference between stack and heap memory in C++.",
        "What are the advantages and disadvantages of cloud computing?",
        "Explain the steps involved in database normalization.",
        "How does garbage collection work internally in Java?",
        "Why do indexes improve database performance?",
        "Explain the TCP three-way handshake step by step.",
        "How does DNS resolve a domain name?",
        "Explain the working of the OSI model.",
        "What happens during a database transaction?"
    ]

    for query in test_queries:

        print("\n" + "=" * 60)
        print("QUESTION:", query)

        try:
            result = analyze_question(query)

            print("QUESTION TYPE:", result["question_type"])
            print("REQUIREMENTS:")

            for index, requirement in enumerate(
                result["requirements"], start=1
            ):
                print(f"{index}. {requirement}")

        except Exception as error:
            print("ERROR:", error)
