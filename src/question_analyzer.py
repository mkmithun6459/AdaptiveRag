
import json
from matplotlib import text
from oauthlib.uri_validate import query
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

9. Generate between 1 and 5 requirements.

10. Prefer the minimum number of requirements needed
    to answer the question completely.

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

15. For process questions:
    - Identify the essential stages of the process.
    - Preserve their logical or chronological order.
    - Include important intermediate stages.
    - Do not replace a detailed process with broad phase names
      when the intermediate stages are essential.
    - Include the final outcome when it is necessary to
      understand the process.

16. For mechanism questions:
    - Identify the actual internal operations.
    - Capture how the operations work together.
    - Include important inputs, transformations,
      verification steps, and outcomes when relevant.
    - Explain important cause-and-effect relationships.
    - Do not substitute general benefits for the mechanism
      that produces those benefits.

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

Keep requirements minimal and relevant.
Do not add advanced details unless the question asks for them.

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

def analyze_question(query):
    """
    Analyze a question and identify the essential
    information required for a complete answer.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": query
            }
        ],
        format="json",
        options={"temperature": 0}
    )

    try:
        result = json.loads(response["message"]["content"])
        # Initialize both variables for every question.
        question_type = result.get("question_type")
        requirements = result.get("requirements")

        # Override the LLM classification when a clear rule matches.
        rule_based_type = classify_question(query)

        if rule_based_type:
            question_type = rule_based_type
        
        # Use specialized generation for comparison questions.
        if question_type == "comparison":
            requirements = generate_comparison_requirements(query)
        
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
        
        # Validate the requirements container.
        if not isinstance(requirements, list):
            raise ValueError("Requirements must be a list.")

        # Remove empty and invalid requirements.
        
        
                # Validate and normalize requirements.
                # Validate and normalize requirements.
        valid_requirements = []

        for item in requirements:

            # Format 1: Plain string
            if isinstance(item, str) and item.strip():
                valid_requirements.append(item.strip())

            elif isinstance(item, dict):

                # Format 2: Direct requirement or description
                
        # Format 2: Direct requirement, description, or text
                requirement_text = item.get("requirement")
                description = item.get("description")
                text = item.get("text")

                if isinstance(requirement_text, str) and requirement_text.strip():
                    valid_requirements.append(requirement_text.strip())
                    continue

                if isinstance(description, str) and description.strip():
                    valid_requirements.append(description.strip())
                    continue

                if isinstance(text, str) and text.strip():
                    valid_requirements.append(text.strip())
                    continue


                if isinstance(requirement_text, str) and requirement_text.strip():
                    valid_requirements.append(requirement_text.strip())
                    continue

                if isinstance(description, str) and description.strip():
                    valid_requirements.append(description.strip())
                    continue

                # Format 3: Concept with supporting information
                concept = item.get("concept")
                information = item.get("information")

                if isinstance(concept, str) and concept.strip():

                    if isinstance(information, str) and information.strip():
                        valid_requirements.append(
                            information.strip()
                        )
                    else:
                        valid_requirements.append(
                            f"Explain {concept.strip()}."
                        )

                    continue

                # Format 4: Explicit comparison object
                concepts = item.get("concepts")
                dimensions = item.get("dimensions")

                if isinstance(concepts, list) and concepts:

                    comparison_text = (
                        "Compare " + " and ".join(
                            str(c) for c in concepts
                            if isinstance(c, str) and c.strip()
                        )
                    )

                    if isinstance(dimensions, list) and dimensions:
                        comparison_text += (
                            " in terms of "
                            + ", ".join(
                                str(d) for d in dimensions
                                if isinstance(d, str) and d.strip()
                            )
                        )

                    valid_requirements.append(comparison_text + ".")
        # Remove duplicate requirements while preserving order.
        unique_requirements = []
        seen_requirements = set()

        for requirement in valid_requirements:
            normalized = requirement.lower().strip()

            if normalized not in seen_requirements:
                seen_requirements.add(normalized)
                unique_requirements.append(requirement)

        valid_requirements = unique_requirements

        # Add a comparison requirement if the model omitted one.
        # Add a comparison requirement if the model omitted one.
        # Reject vague comparison fallbacks.
        if rule_based_type == "comparison":

            valid_requirements = [
                requirement
                for requirement in valid_requirements
                if requirement.strip().lower()
                != "compare the concepts using their relevant characteristics."
            ]

            if not any(
                requirement.lower().startswith("compare ")
                for requirement in valid_requirements
            ):
                raise ValueError(
                    "Comparison analysis did not produce a specific comparison requirement."
                )

        original_requirement_count = len(requirements)

        discarded_requirement_count = max(
            0,
            original_requirement_count - len(valid_requirements)
        )

        if not valid_requirements:
            raise ValueError("No valid requirements returned.")

        MAX_REQUIREMENTS = 8
        requirements = valid_requirements[:MAX_REQUIREMENTS]
        
        return {
            "question_type": question_type,
            "requirements": requirements,
            "discarded_requirement_count": discarded_requirement_count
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
