"""
Conference name and year parsing helpers shared across the package.
"""

import re
from typing import List, Optional, Tuple


def resolve_conference_years(
    conference: str,
    years: Optional[List[int]] = None,
) -> Tuple[str, Optional[List[int]]]:
    """
    Split a trailing year from a conference name and merge it into the years.

    Handles the combined ``"conference year"`` forms LLMs and users
    typically produce (e.g. ``"NeurIPS 2025"`` or ``"ICLR'26"``) so the
    conference name matches database and cache entries, which store name
    and year separately.  Any trailing year is also merged into *years*.

    Parameters
    ----------
    conference : str
        Conference name, possibly with a trailing 4- or 2-digit year.
    years : list of int or None
        Explicit year filter supplied by the caller.

    Returns
    -------
    tuple of (str, list of int or None)
        Conference name without the trailing year and the merged year filter.
        *years* is ``None`` when neither an explicit filter nor a trailing
        year is present.

    Examples
    --------
    >>> resolve_conference_years("NeurIPS 2025", None)
    ('NeurIPS', [2025])
    >>> resolve_conference_years("ICLR'26", [2025])
    ('ICLR', [2025, 2026])
    >>> resolve_conference_years("ICLR", None)
    ('ICLR', None)
    """
    match = re.match(r"^(.+?)[\s']+(\d{4}|\d{2})$", conference.strip())
    if not match:
        return conference.strip(), list(years) if years is not None else None

    parsed_conference = match.group(1).strip()
    extracted_year = int(match.group(2))
    if extracted_year < 100:
        extracted_year += 2000

    if years is None:
        return parsed_conference, [extracted_year]
    if extracted_year in years:
        return parsed_conference, list(years)
    return parsed_conference, sorted(list(years) + [extracted_year])
