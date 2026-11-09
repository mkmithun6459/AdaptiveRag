
from src.question_analyzer import (
    normalize_requirements,
    get_explicit_requirement_limit,
)


def test_string_normalization():
    result, discarded = normalize_requirements([
        " Explain Python. ",
        "Explain Python.",
        "Describe Java."
    ])

    assert result == ["Explain Python.", "Describe Java."]
    assert discarded == 1


def test_dictionary_normalization():
    result, discarded = normalize_requirements([
        {"requirement": "Explain indexing."},
        {"description": "Describe database lookup."},
        {"concept": "B-tree"}
    ])

    assert result == [
        "Explain indexing.",
        "Describe database lookup.",
        "Explain B-tree."
    ]
    assert discarded == 0


def test_invalid_requirements():
    result, discarded = normalize_requirements([
        "",
        None,
        123,
        {"unknown": "value"},
        "Valid requirement."
    ])

    assert result == ["Valid requirement."]
    assert discarded == 4


def test_invalid_input():
    try:
        normalize_requirements("not a list")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")


def test_requirement_limits():
    cases = {
        "Explain how Python works.": 5,
        "Explain all seven OSI layers.": 7,
        "Describe the 6 stages of software development.": 6,
        "Explain the steps involved in indexing.": 5,
        "Describe all 10 components.": 8,
    }

    for query, expected in cases.items():
        actual = get_explicit_requirement_limit(query)
        assert actual == expected, (
            f"Expected {expected}, got {actual}: {query}"
        )


if __name__ == "__main__":
    test_string_normalization()
    test_dictionary_normalization()
    test_invalid_requirements()
    test_invalid_input()
    test_requirement_limits()

    print("All requirement normalization tests passed.")
