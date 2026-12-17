
import re


# ============================================================
# CONCEPT EVIDENCE RULES
# ============================================================

# Each rule contains one or more evidence requirements.
# Every requirement must match for the concept to be supported.
#
# A requirement can contain alternative regex patterns.
# This prevents a single keyword from validating a compound concept.

CONCEPT_RULES = {
    "domain name system": [
        [
            r"\bDNS\b",
            r"\bDomain Name System\b"
        ]
    ],

    "domain name resolution": [
        [
            r"\bDNS\b",
            r"\bdomain names?\b"
        ],
        [
            r"\btranslat\w*\b",
            r"\bresolv\w*\b",
            r"\bmap\w*\b"
        ],
        [
            r"\bIP addresses?\b"
        ]
    ],

    "domain name resolution to ip addresses": [
        [
            r"\bDNS\b",
            r"\bdomain names?\b"
        ],
        [
            r"\btranslat\w*\b",
            r"\bresolv\w*\b",
            r"\bmap\w*\b"
        ],
        [
            r"\bIP addresses?\b"
        ]
    ],

    "ip address": [
        [
            r"\bIP addresses?\b",
            r"\bInternet Protocol addresses?\b"
        ]
    ],

"sequence numbers and acknowledgments": [
    [
        r"\bsequence numbers?\b"
    ],
    [
        r"\backnowledg\w*\b",
        r"\bACKs?\b"
    ]
],

    "acknowledgments": [
        [
            r"\backnowledg\w*\b",
            r"\bACKs?\b"
        ]
    ],

    "acknowledgments (acks)": [
        [
            r"\backnowledg\w*\b",
            r"\bACKs?\b"
        ]
    ],

    "sequence numbers": [
        [
            r"\bsequence numbers?\b"
        ]
    ],

    "retransmission": [
        [
            r"\bretransmit\w*\b"
        ]
    ],

    "retransmission mechanism": [
        [
            r"\bretransmit\w*\b"
        ]
    ],

    "connection establishment": [
        [
            r"\bconnection establishment\b",
            r"\bthree-way handshake\b"
        ]
    ],

    "checksum": [
        [
            r"\bchecksum\b"
        ]
    ],

    "error detection": [
        [
            r"\bchecksum\b"
        ],
        [
            r"\bdetect\w*\b",
            r"\bverif\w*\b"
        ],
        [
            r"\berrors?\b",
            r"\bcorrupt\w*\b"
        ]
    ],

    "error detection and correction": [
        [
            r"\bchecksum\b"
        ],
        [
            r"\bdetect\w*\b",
            r"\bverif\w*\b"
        ],
        [
            r"\berrors?\b",
            r"\bcorrupt\w*\b"
        ],
        [
            r"\bretransmit\w*\b",
            r"\brecover\w*\b"
        ]
    ],

    "windowing": [
        [
            r"\bwindowing\b",
            r"\bsliding window\b"
        ]
    ]
}


# ============================================================
# TEXT UTILITIES
# ============================================================

def _normalize(text):
    """Normalize whitespace and case for concept lookup."""
    return " ".join(str(text).casefold().split()).strip()


def _extract_sentences(evidence):
    """
    Split evidence into sentences while preserving
    the original sentence text.
    """

    if not evidence:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        evidence
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def _matches_any(patterns, text):
    """Check whether at least one alternative pattern matches."""

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )

def normalize_concept(concept):
    """
    Normalize concept names so that equivalent
    technical concepts use the same lookup key.
    """

    key = " ".join(concept.casefold().split())

    # Remove parenthetical abbreviations.
    key = re.sub(r"\s*\([^)]*\)", "", key)

    key = " ".join(key.split()).strip()

    aliases = {
        "sequence numbers and acknowledgments":
            "sequence numbers and acknowledgments",

        "retransmission of missing data":
            "retransmission",

        "error detection using checksums":
            "error detection",

        "domain name system":
            "domain name system",

        "domain name resolution":
            "domain name resolution",

        "dns resolution process":
            "domain name resolution",

        "tcp three-way handshake":
            "connection establishment",

        "level 1 l1 cache":
            "level 1 cache",

        "level 2 l2 cache":
            "level 2 cache",

        "level 3 l3 cache":
            "level 3 cache"
    }

    return aliases.get(key, key)


# ============================================================
# EXPLICIT EVIDENCE MATCHING
# ============================================================

def find_explicit_quote(concept, evidence):
    """
    Find original evidence sentences supporting a concept.

    For compound concepts, all evidence requirements must
    be satisfied. Matching sentences are returned unchanged.

    Returns:
        str: Matching original evidence sentences.
        None: If evidence is insufficient.
    """

    if not isinstance(concept, str):
        return None

    if not isinstance(evidence, str):
        return None

    key = normalize_concept(concept)

    if not key or not evidence.strip():
        return None

    sentences = _extract_sentences(evidence)

    rules = CONCEPT_RULES.get(key)

    # Generic exact-phrase fallback.
    if rules is None:
        phrase = re.escape(concept.strip())

        for sentence in sentences:
            if re.search(
                phrase,
                sentence,
                re.IGNORECASE
            ):
                return sentence

        return None

    matched_sentences = []

    # Each group represents one required evidence condition.
    for requirement in rules:

        matching_sentence = next(
            (
                sentence
                for sentence in sentences
                if _matches_any(requirement, sentence)
            ),
            None
        )

        if matching_sentence is None:
            return None

        if matching_sentence not in matched_sentences:
            matched_sentences.append(matching_sentence)

    return " ".join(matched_sentences)


# ============================================================
# EVIDENCE CHECKER
# ============================================================

def check_evidence(query, retrieved_chunks, required_concepts=None):
    """
    Deterministic evidence validation.

    Essential concepts determine the final evidence label.
    Supporting concepts are reported when matching evidence exists.

    Labels:
        SUFFICIENT:
            All essential concepts have matching evidence.

        PARTIAL:
            Some essential concepts have matching evidence.

        INSUFFICIENT:
            No essential concepts have matching evidence.
    """

    if not retrieved_chunks:

        return {
            "label": "INSUFFICIENT",
            "supported_points": [],
            "missing_points": ["No evidence retrieved."],
            "reason": "No evidence was retrieved."
        }

    required_concepts = required_concepts or []

    # --------------------------------------------------------
    # SEPARATE ESSENTIAL AND SUPPORTING CONCEPTS
    # --------------------------------------------------------

    essential = []
    supporting = []

    for item in required_concepts:

        if not isinstance(item, dict):
            continue

        concept = item.get("concept")

        if not isinstance(concept, str) or not concept.strip():
            continue

        importance = str(
            item.get("importance", "")
        ).upper()

        if importance == "ESSENTIAL":
            essential.append(concept)

        elif importance == "SUPPORTING":
            supporting.append(concept)

    # --------------------------------------------------------
    # COLLECT RETRIEVED EVIDENCE
    # --------------------------------------------------------

    evidence_parts = []

    for chunk in retrieved_chunks:

        if isinstance(chunk, dict):

            content = chunk.get("content", "")

            if content:
                evidence_parts.append(str(content))

    evidence = "\n\n".join(evidence_parts)

    if not evidence.strip():

        return {
            "label": "INSUFFICIENT",
            "supported_points": [],
            "missing_points": essential or [
                "No usable evidence content."
            ],
            "reason": "Retrieved chunks contain no usable text."
        }

    # --------------------------------------------------------
    # VERIFY CONCEPTS
    # --------------------------------------------------------

    verified_points = []

    for concept in essential + supporting:

        quote = find_explicit_quote(
            concept,
            evidence
        )

        if quote:

            verified_points.append({
                "concept": concept,
                "claim": (
                    "Retrieved evidence contains matching "
                    f"evidence for {concept}."
                ),
                "quote": quote
            })

    # --------------------------------------------------------
    # IDENTIFY MISSING ESSENTIAL CONCEPTS
    # --------------------------------------------------------

    verified_concepts = {
        _normalize(point["concept"])
        for point in verified_points
    }

    missing_essential = [
        concept
        for concept in essential
        if _normalize(concept) not in verified_concepts
    ]

    # --------------------------------------------------------
    # DETERMINE EVIDENCE STATUS
    # --------------------------------------------------------

    if not essential:

        label = "INSUFFICIENT"

        reason = (
            "No essential concepts were provided "
            "for evidence validation."
        )

    elif not missing_essential:

        label = "SUFFICIENT"

        reason = (
            f"All {len(essential)} essential concepts "
            "have matching evidence in the retrieved text."
        )

    elif len(missing_essential) < len(essential):

        label = "PARTIAL"

        supported_count = (
            len(essential) - len(missing_essential)
        )

        reason = (
            f"{supported_count} of {len(essential)} essential "
            "concepts have matching evidence. "
            f"Missing: {', '.join(missing_essential)}."
        )

    else:

        label = "INSUFFICIENT"

        reason = (
            f"None of the {len(essential)} essential concepts "
            "have matching evidence in the retrieved text."
        )

    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    return {
        "label": label,
        "supported_points": verified_points,
        "missing_points": missing_essential,
        "reason": reason
    }
