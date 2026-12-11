"""Tests for conversation-wide paper citation numbering and reference resolution."""

import pytest

from abstracts_explorer.rag.citations import PaperCitationRegistry


@pytest.fixture
def registry():
    """Registry with two registered papers."""
    registry = PaperCitationRegistry()
    registry.register(
        "search_papers",
        {
            "papers": [
                {"uid": "uid-a", "original_id": "2080041", "title": "Paper A"},
                {"uid": "uid-b", "original_id": "2094175", "title": "Paper B"},
            ]
        },
    )
    return registry


@pytest.mark.parametrize(
    "reference",
    ["Paper-1", "paper-1", "PAPER-1", "#paper-1", "Paper_1", "Paper 1", "1"],
)
def test_resolve_reference_accepts_citation_labels(registry, reference):
    """Every accepted citation-label spelling resolves to the first paper."""
    paper = registry.resolve_reference(reference)

    assert paper is not None
    assert paper["uid"] == "uid-a"
    assert paper["title"] == "Paper A"


def test_resolve_reference_accepts_uid(registry):
    """A raw uid resolves to the matching paper."""
    paper = registry.resolve_reference("uid-b")

    assert paper is not None
    assert paper["title"] == "Paper B"


def test_resolve_reference_accepts_original_id(registry):
    """A raw conference/OpenReview original_id resolves to the matching paper."""
    paper = registry.resolve_reference("2094175")

    assert paper is not None
    assert paper["uid"] == "uid-b"


def test_resolve_reference_unknown_label_returns_none(registry):
    """An out-of-range citation label does not resolve."""
    assert registry.resolve_reference("Paper-99") is None


def test_resolve_reference_unknown_value_returns_none(registry):
    """An arbitrary string does not resolve."""
    assert registry.resolve_reference("not-a-paper") is None


@pytest.mark.parametrize("reference", ["", "   ", "#", None])
def test_resolve_reference_empty_returns_none(registry, reference):
    """Empty or missing references do not resolve."""
    assert registry.resolve_reference(reference) is None


def test_resolve_reference_returns_copy(registry):
    """Mutating the resolved record does not change the registry."""
    paper = registry.resolve_reference("Paper-1")
    assert paper is not None

    paper["title"] = "Mutated"

    assert registry.papers[0]["title"] == "Paper A"


def test_resolve_reference_empty_registry_returns_none():
    """Nothing resolves before any papers are registered."""
    assert PaperCitationRegistry().resolve_reference("Paper-1") is None
