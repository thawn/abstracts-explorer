"""
IGARSS Conference Downloader Plugin
=====================================

Plugin for downloading papers from the IEEE International Geoscience and
Remote Sensing Symposium (IGARSS) via the IEEE Xplore search API.

Data source: ``ieeexplore.ieee.org``

The plugin queries the IEEE Xplore REST search API for papers published
under the IGARSS conference proceedings for a given year and converts
the results into :class:`~abstracts_explorer.plugin.LightweightPaper` objects.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from abstracts_explorer.plugin import (
    DownloadOptions,
    HTTPDownloaderPlugin,
    LightweightPaper,
    sanitize_author_names,
)
from abstracts_explorer.plugin.persistence import FailureSidecar
from abstracts_explorer.utils.text_utils import html_to_text
from abstracts_explorer.utils.url_utils import normalize_doi_url

logger = logging.getLogger(__name__)


class IGARSSDownloaderPlugin(HTTPDownloaderPlugin):
    """
    Plugin for downloading papers from the IGARSS conference via IEEE Xplore.

    IGARSS (IEEE International Geoscience and Remote Sensing Symposium) is
    the premier conference in geoscience and remote sensing, organized by the
    IEEE Geoscience and Remote Sensing Society.

    This plugin uses the IEEE Xplore REST search API to retrieve paper
    metadata including titles, abstracts, authors, keywords, and DOIs.
    Results are paginated and converted to
    :class:`~abstracts_explorer.plugin.LightweightPaper` objects.

    Notes
    -----
    The IEEE Xplore REST API returns up to 100 records per page. The plugin
    automatically paginates through all results and includes a configurable
    delay between pages to be respectful of the API.

    Year 2005 is excluded from the supported years because the IEEE Xplore
    records for IGARSS 2005 do not include abstracts.  Entries without
    abstracts match too well against arbitrary short queries and would
    produce misleading search results.
    """

    plugin_name = "igarss"
    plugin_description = (
        "IGARSS (IEEE International Geoscience and Remote Sensing Symposium) "
        "conference data downloader via IEEE Xplore"
    )
    _start_year = 1994
    conference_name = "IGARSS"

    #: Years that are excluded from the supported years because their records
    #: do not include abstracts.
    _excluded_years: List[int] = [2005]

    @property
    def supported_years(self) -> List[int]:
        """
        Dynamically computed supported years, excluding years without abstracts.

        Returns
        -------
        list of int
            Supported conference years (excludes years listed in ``_excluded_years``).
        """
        all_years = super().supported_years
        return [y for y in all_years if y not in self._excluded_years]

    @supported_years.setter
    def supported_years(self, value: List[int]) -> None:
        self._supported_years_cache = value

    #: IEEE Xplore REST search API endpoint.
    _API_URL = "https://ieeexplore.ieee.org/rest/search"

    #: Maximum records per page allowed by the IEEE Xplore API.
    _ROWS_PER_PAGE = 25

    #: Default delay between paginated requests (seconds).
    _PAGE_DELAY = 1.0
    _DEFAULT_PAGE_DELAY = _PAGE_DELAY

    _USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    _ACCEPT = "application/json, text/plain, */*"
    _EXTRA_HEADERS = {
        "Content-Type": "application/json",
        "Origin": "https://ieeexplore.ieee.org",
        "Referer": "https://ieeexplore.ieee.org/search/searchresult.jsp",
    }
    _SOURCE_LABEL = "IGARSS data"

    #: IEEE Xplore search uses POST for read-only queries, so retries are safe.
    _RETRY_NON_IDEMPOTENT = True

    def __init__(self, timeout: float = 30, verify_ssl: bool = True) -> None:
        """
        Initialize the IGARSS downloader plugin.

        Parameters
        ----------
        timeout : int, optional
            HTTP request timeout in seconds (default: 30).
        verify_ssl : bool, optional
            Whether to verify SSL certificates (default: True).
        """
        super().__init__(timeout=timeout, verify_ssl=verify_ssl)
        self.configure_pool(1)

    def get_url(self, year: int) -> str:
        """
        Get the IEEE Xplore search URL for IGARSS papers of a given year.

        Parameters
        ----------
        year : int
            Conference year.

        Returns
        -------
        str
            URL to the IEEE Xplore search results page for IGARSS papers.
        """
        return (
            "https://ieeexplore.ieee.org/search/searchresult.jsp"
            f"?action=search&newsearch=true&matchBoolean=true"
            f"&queryText=(%22Publication%20Title%22:igarss%20{year})"
        )

    def _build_search_payload(self, year: int, page_number: int = 1) -> Dict[str, Any]:
        """
        Build the JSON payload for an IEEE Xplore search API request.

        Parameters
        ----------
        year : int
            Conference year to search for.
        page_number : int, optional
            Page number for pagination (default: 1).

        Returns
        -------
        dict
            JSON payload for the POST request.
        """
        return {
            "newsearch": True,
            "queryText": f'("Publication Title":igarss {year})',
            "highlight": True,
            "returnFacets": ["ALL"],
            "returnType": "SEARCH",
            "matchPubs": True,
            "rowsPerPage": self._ROWS_PER_PAGE,
            "pageNumber": page_number,
        }

    def _check_current_year_available(self, current_year: int) -> bool:
        """
        Check whether IEEE Xplore already has records for *current_year*.

        Queries the IEEE Xplore REST search API directly because the generic
        HEAD probe in the base class is rejected by IEEE Xplore and the HTML
        search page exists even for years without published proceedings.

        Parameters
        ----------
        current_year : int
            Year to probe.

        Returns
        -------
        bool
            ``True`` when the search API reports at least one record.
        """
        payload = self._build_search_payload(current_year, 1)
        try:
            response = self._request(
                self._API_URL,
                3,
                self.verify_ssl,
                method="POST",
                json_body=payload,
                max_attempts=1,
            )
            total_records = response.json().get("totalRecords", 0)
            return int(total_records) > 0
        except (RuntimeError, ValueError, TypeError, AttributeError):
            logger.debug(
                "%s: current-year availability check failed for year %d",
                self.plugin_name,
                current_year,
            )
            return False

    def _fetch_page(
        self,
        year: int,
        page_number: int,
        timeout: float,
        verify_ssl: bool,
    ) -> Dict[str, Any]:
        """
        Fetch a single page of search results from IEEE Xplore.

        Parameters
        ----------
        year : int
            Conference year.
        page_number : int
            Page number to fetch.
        timeout : int
            HTTP request timeout in seconds.
        verify_ssl : bool
            Whether to verify SSL certificates.

        Returns
        -------
        dict
            Parsed JSON response from the API.

        Raises
        ------
        RuntimeError
            If the HTTP request fails or the response is not valid JSON.
        """
        payload = self._build_search_payload(year, page_number)

        try:
            response = self._request(
                self._API_URL,
                timeout,
                verify_ssl,
                method="POST",
                json_body=payload,
            )
        except RuntimeError as e:
            raise RuntimeError(f"Failed to fetch IGARSS {year} page {page_number} from IEEE Xplore: {e}") from e

        try:
            return response.json()
        except (json.JSONDecodeError, ValueError) as e:
            raise RuntimeError(f"Invalid JSON response from IEEE Xplore (page {page_number}): {e}") from e

    def _convert_paper(self, record: Dict[str, Any], year: int) -> Optional[LightweightPaper]:
        """
        Convert a single IEEE Xplore record to a :class:`LightweightPaper`.

        Parameters
        ----------
        record : dict
            A single record from the IEEE Xplore search results.
        year : int
            Conference year.

        Returns
        -------
        LightweightPaper or None
            Converted paper, or ``None`` if essential fields are missing.
        """
        title = (record.get("articleTitle") or "").strip()
        # Remove highlight tags that IEEE Xplore may add
        title = _strip_highlight_tags(title)
        if not title:
            return None

        # Authors
        raw_authors = record.get("authors", [])
        authors: List[str] = []
        for author in raw_authors:
            if isinstance(author, dict):
                # Try preferredName first, then authorName, then full name parts
                name = (
                    author.get("preferredName") or author.get("authorName") or author.get("normalizedName") or ""
                ).strip()
                name = _strip_highlight_tags(name)
                if name:
                    authors.append(name)
            elif isinstance(author, str):
                name = _strip_highlight_tags(author.strip())
                if name:
                    authors.append(name)
        authors = sanitize_author_names(authors)

        if not authors:
            return None

        # Abstract
        abstract = _strip_highlight_tags((record.get("abstract") or "").strip())

        # Session / publication title
        session = _strip_highlight_tags((record.get("publicationTitle") or "IGARSS").strip())

        paper_dict: Dict[str, Any] = {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "session": session,
            "poster_position": str(record.get("articleNumber") or ""),
            "year": year,
            "conference": self.conference_name,
        }

        # DOI → URL
        doi = record.get("doi")
        if doi:
            paper_dict["url"] = normalize_doi_url(doi)

        # PDF URL
        pdf_link = record.get("pdfUrl") or record.get("pdfLink")
        if pdf_link:
            if pdf_link.startswith("/"):
                pdf_link = f"https://ieeexplore.ieee.org{pdf_link}"
            paper_dict["paper_pdf_url"] = pdf_link

        # Article number as original_id
        article_number = record.get("articleNumber")
        if article_number:
            try:
                paper_dict["original_id"] = int(article_number)
            except (ValueError, TypeError):
                pass

        # Keywords from index terms
        keywords = self._extract_keywords(record)
        if keywords:
            paper_dict["keywords"] = keywords

        # Start/end page info
        start_page = record.get("startPage")
        end_page = record.get("endPage")
        if start_page and end_page:
            paper_dict["poster_position"] = f"pp. {start_page}-{end_page}"

        try:
            return LightweightPaper(**paper_dict)
        except ValidationError as exc:
            logger.warning("Skipping paper '%s': validation failed: %s", title, exc)
            return None

    def _extract_keywords(self, record: Dict[str, Any]) -> Optional[List[str]]:
        """
        Extract keywords from an IEEE Xplore record's index terms.

        Parameters
        ----------
        record : dict
            IEEE Xplore record.

        Returns
        -------
        list of str or None
            Combined keywords from author and IEEE index terms, or ``None``
            if no keywords are found.
        """
        keywords: List[str] = []
        index_terms = record.get("indexTerms") or {}

        for term_group_key in ("author_terms", "ieee_terms", "mesh_terms", "controlledTerms"):
            term_group = index_terms.get(term_group_key)
            if isinstance(term_group, dict):
                terms = term_group.get("terms", [])
                if isinstance(terms, list):
                    for term in terms:
                        cleaned = _strip_highlight_tags(str(term).strip())
                        if cleaned and cleaned not in keywords:
                            keywords.append(cleaned)

        return keywords if keywords else None

    def _download_uncached(
        self,
        year: int,
        output_path: Optional[str],
        options: DownloadOptions,
    ) -> List[LightweightPaper]:
        """
        Download IGARSS papers from IEEE Xplore for a given year.

        Parameters
        ----------
        year : int
            Conference year to download.
        output_path : str, optional
            Cache path (unused here; the template persists the result).
        options : DownloadOptions
            Resolved download options. ``page_delay`` controls pagination.

        Returns
        -------
        list of LightweightPaper
            List of validated paper objects ready for database insertion.

        Raises
        ------
        RuntimeError
            If the download or JSON parsing fails.
        """
        timeout = options.timeout
        verify_ssl = options.verify_ssl
        page_delay = options.page_delay

        logger.info("Downloading IGARSS %d data from IEEE Xplore...", year)

        first_page_data = self._fetch_page(year, 1, timeout, verify_ssl)
        total_records = first_page_data.get("totalRecords", 0)
        records = first_page_data.get("records", [])
        failures: List[Dict[str, Any]] = []

        logger.info(
            "IGARSS %d: found %d total records on IEEE Xplore",
            year,
            total_records,
        )

        if total_records > 0 and not records:
            failures.append(
                {
                    "url": f"{self._API_URL}#page=1",
                    "type": "page",
                    "page": 1,
                    "expected": total_records,
                    "collected": 0,
                }
            )

        if total_records > self._ROWS_PER_PAGE:
            total_pages = (total_records + self._ROWS_PER_PAGE - 1) // self._ROWS_PER_PAGE
            for page_num in range(2, total_pages + 1):
                if page_delay > 0:
                    time.sleep(page_delay)
                logger.info(
                    "Fetching page %d/%d...",
                    page_num,
                    total_pages,
                )
                page_data = self._fetch_page(year, page_num, timeout, verify_ssl)
                page_records = page_data.get("records", [])
                if not page_records:
                    failures.append(
                        {
                            "url": f"{self._API_URL}#page={page_num}",
                            "type": "page",
                            "page": page_num,
                            "expected": total_records,
                            "collected": len(records),
                        }
                    )
                    break
                records.extend(page_records)

        papers: List[LightweightPaper] = []
        for record in records:
            paper = self._convert_paper(record, year)
            if paper is not None:
                papers.append(paper)

        FailureSidecar(output_path, self.conference_name, year).save(failures)

        logger.info(
            "Successfully downloaded %d papers from IGARSS %d",
            len(papers),
            year,
        )

        return papers

    def _handle_cached(
        self,
        cached: List[LightweightPaper],
        year: int,
        output_path: str,
        options: DownloadOptions,
    ) -> List[LightweightPaper]:
        """
        Refresh a cached result when a previous download lost pages.

        Parameters
        ----------
        cached : list of LightweightPaper
            Papers loaded from *output_path*.
        year : int
            Requested year.
        output_path : str
            Cache file that was loaded.
        options : DownloadOptions
            Resolved download options.

        Returns
        -------
        list of LightweightPaper
            Refreshed papers, or the cached papers when no sidecar exists.
        """
        failures = FailureSidecar(output_path, self.conference_name, year).load()
        if not failures:
            return cached

        logger.info(
            "Retrying IGARSS %d download after %d previously failed page(s).",
            year,
            len(failures),
        )
        papers = self._download_uncached(year, output_path, options)
        self._save_papers_json(papers, output_path, self._save_label)
        return papers

    def get_metadata(self) -> Dict[str, Any]:
        """
        Return metadata describing this plugin.

        Returns
        -------
        dict
            Plugin name, description, supported years, and accepted parameters.
        """
        return {
            "name": self.plugin_name,
            "description": self.plugin_description,
            "conference_name": self.conference_name,
            "supported_years": self.supported_years,
            "parameters": {
                "year": "int – Conference year",
                "output_path": "str – Path to save downloaded JSON",
                "force_download": "bool – Force re-download even when output_path exists",
                "timeout": "int – HTTP request timeout in seconds",
                "verify_ssl": "bool – Whether to verify SSL certificates",
                "page_delay": "float – Delay between paginated requests (seconds)",
            },
        }


def _strip_highlight_tags(text: str) -> str:
    """
    Remove markup tags from text, including IEEE Xplore highlight tags.

    The IEEE Xplore API wraps matched search terms in ``<highlight>`` tags,
    and other record fields may contain additional HTML markup.

    Parameters
    ----------
    text : str
        Text that may contain markup tags.

    Returns
    -------
    str
        Plain text with tags removed and entities decoded.
    """
    return html_to_text(text)


# ---------------------------------------------------------------------------
# Auto-registration
# ---------------------------------------------------------------------------


def _register() -> None:
    """Auto-register the IGARSS plugin when this module is imported."""
    from abstracts_explorer.plugins import register_plugin

    plugin = IGARSSDownloaderPlugin()
    register_plugin(plugin)
    logger.debug("IGARSSDownloaderPlugin registered")


_register()
