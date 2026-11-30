"""
PII detection and surrogate anonymization for monitoring data.

User chat text is never stored verbatim.  The :class:`PIIAnonymizer` detects
personally identifiable information (PII) and replaces each span with a
type-consistent synthetic surrogate (for example a real-looking fake name or
email address) so the monitoring text stays natural while the original value is
discarded.

Detection uses a multilingual transformer token-classifier when the optional
``transformers``/``torch`` dependencies are installed (default model:
``bardsai/eu-pii-anonimization-multilang-v3``, Apache-2.0, covers the 24 EU
official languages and Article 9 special categories).  A deterministic regex
detector always runs as well, so email addresses, URLs, IP addresses and
similar structured identifiers are caught even without the model.

The mapping between original and surrogate values is derived deterministically
from a caller-supplied seed and then discarded; it is never persisted, so the
result is irreversible.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from abstracts_explorer.monitoring.constants import (
    DEFAULT_REDACTION_MODEL,
    DEFAULT_REDACTION_STRATEGY,
    REDACTION_STRATEGY_TAG,
)

logger = logging.getLogger(__name__)

_SURROGATE_POOLS: Dict[str, Tuple[str, ...]] = {
    "PERSON_NAME": (
        "Alex Morgan",
        "Maria Keller",
        "Lukas Weber",
        "Sofia Rossi",
        "Daniel Novak",
        "Emma Laurent",
        "Jonas Peters",
        "Nina Horvat",
    ),
    "ORGANIZATION": (
        "Northwind Research",
        "Blue Harbor Institute",
        "Cedar Analytics",
        "Orion Labs",
        "Meridian Group",
    ),
    "ADDRESS": (
        "12 Example Street, 10115 Berlin",
        "48 Sample Road, 75001 Paris",
        "7 Placeholder Lane, 1012 Amsterdam",
        "23 Test Avenue, 00100 Rome",
    ),
}

_PERSON_LABEL_MARKERS = ("PERSON", "NAME", "PER_")
_EMAIL_LABEL_MARKERS = ("EMAIL",)
_PHONE_LABEL_MARKERS = ("PHONE", "TELEPHONE", "MOBILE")
_URL_LABEL_MARKERS = ("URL", "LINK", "WEBSITE")
_ADDRESS_LABEL_MARKERS = ("ADDRESS", "LOCATION", "GEO", "CITY", "STREET", "POSTAL")
_DATE_LABEL_MARKERS = ("DATE", "TIME", "BIRTH")
_ORG_LABEL_MARKERS = ("ORGANIZATION", "ORG_", "COMPANY")
_CARD_LABEL_MARKERS = ("CARD", "IBAN", "BANK", "PAYMENT", "FINANCIAL")
_ID_LABEL_MARKERS = (
    "IDENTIFIER",
    "ACCOUNT",
    "DOCUMENT",
    "VEHICLE",
    "DEVICE",
    "AUTH",
    "SECRET",
    "PASSWORD",
    "USERNAME",
)
_TAG_ONLY_LABEL_MARKERS = (
    "HEALTH",
    "BIOMETRIC",
    "ETHNIC",
    "POLITICAL",
    "RELIGION",
    "BELIEF",
    "SEXUAL",
    "TRADE_UNION",
    "CRIMINAL",
)


@dataclass(frozen=True)
class PIISpan:
    """
    A detected span of personal data.

    Parameters
    ----------
    start : int
        Start character offset in the original text (inclusive).
    end : int
        End character offset in the original text (exclusive).
    label : str
        Raw detector label (for example ``"PERSON_NAME"``).
    text : str
        Original span text.
    """

    start: int
    end: int
    label: str
    text: str


@dataclass(frozen=True)
class RedactionResult:
    """
    Outcome of anonymizing one piece of text.

    Parameters
    ----------
    text : str
        The anonymized text (equal to the input when nothing was detected).
    applied : bool
        Whether at least one span was replaced.
    model : str, optional
        Detector model name, or ``None`` when only regex detection ran.
    strategy : str
        Redaction strategy (``"surrogate"`` or ``"tag"``).
    entity_counts : dict
        Number of replaced spans per raw detector label.
    """

    text: str
    applied: bool
    model: Optional[str]
    strategy: str
    entity_counts: Dict[str, int] = field(default_factory=dict)


class PIIDetector(Protocol):
    """Protocol implemented by PII detection backends."""

    def detect(self, text: str) -> List[PIISpan]:
        """Return the PII spans found in *text*."""
        ...


_REGEX_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"https?://[^\s<>\"']+")),
    ("IP_ADDRESS", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("PHONE_NUMBER", re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{5,}\d)(?!\w)")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")),
)


class RegexPIIDetector:
    """Deterministic detector for structured identifiers (no model needed)."""

    def detect(self, text: str) -> List[PIISpan]:
        """
        Detect structured identifiers in *text*.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list of PIISpan
            Detected spans.
        """
        spans: List[PIISpan] = []
        for label, pattern in _REGEX_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(0)
                if label == "PHONE_NUMBER" and sum(c.isdigit() for c in value) < 7:
                    continue
                if label == "IP_ADDRESS" and any(int(part) > 255 for part in value.split(".")):
                    continue
                spans.append(PIISpan(match.start(), match.end(), label, value))
        return spans


class TransformerPIIDetector:
    """
    Transformer token-classification detector.

    Parameters
    ----------
    model_name : str
        Hugging Face model identifier.
    device : int or str, optional
        Device passed to ``transformers.pipeline``.
    """

    def __init__(self, model_name: str = DEFAULT_REDACTION_MODEL, device: Optional[Any] = None) -> None:
        from transformers import pipeline  # type: ignore[import-not-found]

        kwargs: Dict[str, Any] = {}
        if device is not None:
            kwargs["device"] = device
        self._pipeline = pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
            **kwargs,
        )

    def detect(self, text: str) -> List[PIISpan]:
        """
        Detect PII spans with the transformer model.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list of PIISpan
            Detected spans.
        """
        spans: List[PIISpan] = []
        for item in self._pipeline(text):
            start = int(item["start"])
            end = int(item["end"])
            label = str(item.get("entity_group") or item.get("entity") or "PII")
            spans.append(PIISpan(start, end, label, text[start:end]))
        return spans


def _canonical_label(label: str) -> Optional[str]:
    """Map a raw detector label to a surrogate pool key, or ``None`` for a tag."""
    upper = label.upper()
    if any(marker in upper for marker in _TAG_ONLY_LABEL_MARKERS):
        return None
    if "IP" in upper:
        return "IP_ADDRESS"
    if any(marker in upper for marker in _EMAIL_LABEL_MARKERS):
        return "EMAIL_ADDRESS"
    if any(marker in upper for marker in _URL_LABEL_MARKERS):
        return "URL"
    if any(marker in upper for marker in _PHONE_LABEL_MARKERS):
        return "PHONE_NUMBER"
    if any(marker in upper for marker in _ADDRESS_LABEL_MARKERS):
        return "ADDRESS"
    if any(marker in upper for marker in _DATE_LABEL_MARKERS):
        return "DATE"
    if any(marker in upper for marker in _ORG_LABEL_MARKERS):
        return "ORGANIZATION"
    if any(marker in upper for marker in _CARD_LABEL_MARKERS):
        return "CREDIT_CARD"
    if any(marker in upper for marker in _PERSON_LABEL_MARKERS):
        return "PERSON_NAME"
    if any(marker in upper for marker in _ID_LABEL_MARKERS):
        return "ID"
    return None


def _digest(*parts: str) -> int:
    """Return a stable integer hash for the given parts."""
    joined = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:8], "big")


def _surrogate_for(canonical: Optional[str], label: str, original: str, seed: str) -> str:
    """
    Build a deterministic, type-consistent surrogate for one span.

    Parameters
    ----------
    canonical : str or None
        Surrogate pool key, or ``None`` to emit a tag.
    label : str
        Raw detector label (used in tags).
    original : str
        Original span text (only used to derive the surrogate).
    seed : str
        Conversation seed so the same value maps to the same surrogate.

    Returns
    -------
    str
        Replacement text.
    """
    if canonical is None:
        return f"[{label.upper()}]"

    number = _digest(seed, canonical, original)
    if canonical in _SURROGATE_POOLS:
        pool = _SURROGATE_POOLS[canonical]
        return pool[number % len(pool)]
    if canonical == "EMAIL_ADDRESS":
        return f"user{number % 100000}@example.com"
    if canonical == "PHONE_NUMBER":
        return f"+49 30 {number % 100000000:08d}"
    if canonical == "URL":
        return f"https://example.com/item/{number % 100000}"
    if canonical == "IP_ADDRESS":
        return f"192.0.2.{number % 254 + 1}"
    if canonical == "DATE":
        year = 2000 + number % 25
        month = number % 12 + 1
        day = number % 28 + 1
        return f"{year:04d}-{month:02d}-{day:02d}"
    if canonical == "CREDIT_CARD":
        return f"4111 1111 1111 {number % 10000:04d}"
    return f"ID-{number % 100000000:08d}"


def _dedupe_spans(spans: Sequence[PIISpan]) -> List[PIISpan]:
    """
    Drop overlapping spans, preferring the longest span at each offset.

    Parameters
    ----------
    spans : sequence of PIISpan
        Candidate spans.

    Returns
    -------
    list of PIISpan
        Non-overlapping spans sorted by start offset.
    """
    ordered = sorted(spans, key=lambda span: (span.start, -(span.end - span.start)))
    result: List[PIISpan] = []
    last_end = -1
    for span in ordered:
        if span.start < last_end or span.end <= span.start:
            continue
        result.append(span)
        last_end = span.end
    return result


class PIIAnonymizer:
    """
    Detect and irreversibly replace personal data in text.

    Parameters
    ----------
    detector : PIIDetector, optional
        Primary detector.  The regex detector always runs in addition.
    model_name : str, optional
        Name recorded in :class:`RedactionResult` (the detector model).
    strategy : str, optional
        ``"surrogate"`` (default) or ``"tag"``.
    """

    def __init__(
        self,
        detector: Optional[PIIDetector] = None,
        model_name: Optional[str] = DEFAULT_REDACTION_MODEL,
        strategy: str = DEFAULT_REDACTION_STRATEGY,
    ) -> None:
        self._detector = detector
        self.model_name = model_name
        self.strategy = strategy
        self._regex = RegexPIIDetector()

    def anonymize(self, text: str, seed: str = "") -> RedactionResult:
        """
        Anonymize *text*.

        Parameters
        ----------
        text : str
            Input text.
        seed : str, optional
            Conversation seed, used so identical values map to the same
            surrogate within a conversation.

        Returns
        -------
        RedactionResult
            Anonymized text and metadata.
        """
        if not text:
            return RedactionResult(text=text, applied=False, model=self.model_name, strategy=self.strategy)

        spans: List[PIISpan] = list(self._regex.detect(text))
        if self._detector is not None:
            try:
                spans.extend(self._detector.detect(text))
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("PII detector failed; falling back to regex only: %s", exc)

        spans = _dedupe_spans(spans)
        if not spans:
            return RedactionResult(text=text, applied=False, model=self.model_name, strategy=self.strategy)

        parts: List[str] = []
        cursor = 0
        counts: Dict[str, int] = {}
        for span in spans:
            parts.append(text[cursor : span.start])
            if self.strategy == REDACTION_STRATEGY_TAG:
                replacement = f"[{span.label.upper()}]"
            else:
                replacement = _surrogate_for(_canonical_label(span.label), span.label, span.text, seed)
            parts.append(replacement)
            cursor = span.end
            counts[span.label] = counts.get(span.label, 0) + 1
        parts.append(text[cursor:])

        return RedactionResult(
            text="".join(parts),
            applied=True,
            model=self.model_name,
            strategy=self.strategy,
            entity_counts=counts,
        )


_ANONYMIZER_CACHE: Dict[Tuple[Optional[str], str, str], PIIAnonymizer] = {}


def build_pii_anonymizer(
    model_name: Optional[str] = DEFAULT_REDACTION_MODEL,
    strategy: str = DEFAULT_REDACTION_STRATEGY,
    device: Optional[Any] = None,
) -> PIIAnonymizer:
    """
    Build an anonymizer, loading the transformer detector when available.

    Falls back to regex-only detection (with a warning) when the optional
    transformer dependencies or model weights are unavailable.

    Parameters
    ----------
    model_name : str, optional
        Detector model name.
    strategy : str, optional
        Redaction strategy.
    device : int or str, optional
        Inference device for the transformer pipeline.

    Returns
    -------
    PIIAnonymizer
        Configured anonymizer.
    """
    detector: Optional[PIIDetector] = None
    if model_name:
        try:
            detector = TransformerPIIDetector(model_name=model_name, device=device)
        except Exception as exc:
            logger.warning(
                "PII transformer model %s unavailable; using regex-only redaction: %s",
                model_name,
                exc,
            )
            model_name = None
    return PIIAnonymizer(detector=detector, model_name=model_name, strategy=strategy)


def get_pii_anonymizer(config: Any = None) -> PIIAnonymizer:
    """
    Return a process-cached anonymizer for the active configuration.

    Parameters
    ----------
    config : Any, optional
        Configuration object.  Defaults to :func:`get_config`.

    Returns
    -------
    PIIAnonymizer
        Anonymizer for the configured model and strategy.
    """
    if config is None:
        from abstracts_explorer.config import get_config

        config = get_config()

    model_name = getattr(config, "pii_redaction_model", DEFAULT_REDACTION_MODEL) or None
    strategy = getattr(config, "pii_redaction_strategy", DEFAULT_REDACTION_STRATEGY)
    device = getattr(config, "pii_redaction_device", None) or None
    key = (model_name, strategy, str(device))
    cached = _ANONYMIZER_CACHE.get(key)
    if cached is None:
        cached = build_pii_anonymizer(model_name=model_name, strategy=strategy, device=device)
        _ANONYMIZER_CACHE[key] = cached
    return cached


def reset_pii_anonymizer_cache() -> None:
    """Clear the process-level anonymizer cache (used by tests)."""
    _ANONYMIZER_CACHE.clear()
