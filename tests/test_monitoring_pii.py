"""Tests for monitoring PII anonymization."""

from abstracts_explorer.monitoring.pii import (
    PIIAnonymizer,
    PIISpan,
    RegexPIIDetector,
    build_pii_anonymizer,
)
from abstracts_explorer.monitoring.constants import REDACTION_STRATEGY_TAG


class _FakeDetector:
    """Detector returning a fixed span used to test surrogate replacement."""

    def __init__(self, label: str, value: str) -> None:
        self.label = label
        self.value = value

    def detect(self, text: str):
        start = text.index(self.value)
        return [PIISpan(start, start + len(self.value), self.label, self.value)]


def test_regex_detector_finds_structured_identifiers():
    text = "Mail a@b.com or visit https://example.org from 192.168.0.1"
    labels = {span.label for span in RegexPIIDetector().detect(text)}
    assert {"EMAIL_ADDRESS", "URL", "IP_ADDRESS"} <= labels


def test_email_is_replaced_with_surrogate():
    result = PIIAnonymizer(detector=None, model_name=None).anonymize(
        "Contact jane.doe@example.com please", seed="conv-1"
    )

    assert result.applied is True
    assert "jane.doe@example.com" not in result.text
    assert "@example.com" in result.text
    assert result.entity_counts["EMAIL_ADDRESS"] == 1


def test_surrogate_is_stable_for_same_seed_and_value():
    anonymizer = PIIAnonymizer(detector=None, model_name=None)
    first = anonymizer.anonymize("email me at jane.doe@example.com", seed="same")
    second = anonymizer.anonymize("email me at jane.doe@example.com", seed="same")
    assert first.text == second.text


def test_name_surrogate_replaces_person_name():
    detector = _FakeDetector("PERSON_NAME", "Alice Smith")
    result = PIIAnonymizer(detector=detector, model_name="fake").anonymize("Alice Smith wrote this", seed="conv")
    assert "Alice Smith" not in result.text
    assert result.entity_counts["PERSON_NAME"] == 1
    assert result.applied is True


def test_tag_strategy_uses_entity_tags():
    detector = _FakeDetector("PERSON_NAME", "Alice Smith")
    result = PIIAnonymizer(
        detector=detector,
        model_name="fake",
        strategy=REDACTION_STRATEGY_TAG,
    ).anonymize("Alice Smith wrote this", seed="conv")
    assert result.text == "[PERSON_NAME] wrote this"


def test_special_category_label_is_tagged_not_surrogated():
    detector = _FakeDetector("HEALTH_DATA", "diabetes")
    result = PIIAnonymizer(detector=detector, model_name="fake").anonymize("The patient has diabetes", seed="conv")
    assert "[HEALTH_DATA]" in result.text
    assert "diabetes" not in result.text


def test_no_pii_returns_unchanged_text():
    result = PIIAnonymizer(detector=None, model_name=None).anonymize("How do transformers work?")
    assert result.applied is False
    assert result.text == "How do transformers work?"


def test_build_without_model_falls_back_to_regex():
    anonymizer = build_pii_anonymizer(model_name=None)
    result = anonymizer.anonymize("reach me at a@b.com")
    assert result.applied is True
    assert result.model is None
    assert "a@b.com" not in result.text
