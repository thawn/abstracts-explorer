"""
ML4PS Workshop Downloader Plugin
=================================

Plugin for downloading papers from the Machine Learning for Physical Sciences workshop.
Uses the lightweight plugin API for simplified implementation.
"""

from typing import Any, Dict, List, Optional
import logging
import threading
import time
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed

from abstracts_explorer.plugin import (
    DownloadOptions,
    HTTPDownloaderPlugin,
    LightweightPaper,
    sanitize_author_names,
    validate_lightweight_papers,
)

logger = logging.getLogger(__name__)


class ML4PSDownloaderPlugin(HTTPDownloaderPlugin):
    """
    Plugin for downloading papers from ML4PS (Machine Learning for Physical Sciences) workshop.

    This plugin scrapes papers from the ML4PS workshop website and fetches abstracts
    from the NeurIPS virtual conference pages. Uses the lightweight plugin API.

    Notes
    -----
    Only years 2022 and later are supported. For years before 2022, the NeurIPS
    virtual conference pages (which are the only source for full abstracts) are
    not available, so those papers would have empty abstracts and are therefore
    excluded from the supported years.
    """

    plugin_name = "ml4ps"
    plugin_description = "ML4PS (Machine Learning for Physical Sciences) workshop downloader"
    _start_year = 2022
    conference_name = "ML4PS"
    _USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    _SOURCE_LABEL = "ML4PS data"
    _DEFAULT_MAX_WORKERS = 10

    # NeurIPS virtual page base URL for fetching abstracts (years >= 2022 only)
    _NEURIPS_VIRTUAL_BASES = {
        2025: "https://neurips.cc/virtual/2025/loc/san-diego/poster/",
    }

    def get_url(self, year: int) -> str:
        """
        Get the ML4PS workshop website URL for a specific year.

        Parameters
        ----------
        year : int
            Workshop year

        Returns
        -------
        str
            URL to the ML4PS workshop page for the given year.
        """
        return f"https://ml4physicalsciences.github.io/{year}/"

    def __init__(self) -> None:
        """Initialize the ML4PS downloader plugin."""
        super().__init__()
        self.configure_pool(20)
        self._current_year: int = self._start_year
        self._download_lock = threading.Lock()

    @property
    def session(self):
        """Return the shared HTTP session for backwards compatibility."""
        return self._session

    def _get_neurips_virtual_base(self, year: int) -> Optional[str]:
        """
        Get the NeurIPS virtual conference base URL for a given year.

        Abstract fetching from NeurIPS virtual pages is only available for years >= 2022.

        Parameters
        ----------
        year : int
            Workshop year

        Returns
        -------
        str or None
            Base URL for NeurIPS virtual poster pages, or None if not available
        """
        if year < 2022:
            return None
        return self._NEURIPS_VIRTUAL_BASES.get(year, f"https://neurips.cc/virtual/{year}/poster/")

    def _download_uncached(
        self,
        year: int,
        output_path: Optional[str],
        options: DownloadOptions,
    ) -> List[LightweightPaper]:
        """
        Scrape the ML4PS workshop page and fetch abstracts for *year*.

        Parameters
        ----------
        year : int
            Workshop year.
        output_path : str, optional
            Cache path (unused here; the template persists the result).
        options : DownloadOptions
            Resolved download options. ``max_workers`` controls parallel
            abstract fetching.

        Returns
        -------
        list of LightweightPaper
            List of validated paper objects ready for database insertion.
        """
        with self._download_lock:
            self._current_year = year

            logger.info(f"Scraping ML4PS {year} workshop papers...")

            papers_raw = self._scrape_papers(
                year,
                timeout=options.timeout,
                verify_ssl=options.verify_ssl,
                request_delay=options.request_delay,
            )

            if not papers_raw:
                raise RuntimeError("No papers were scraped; refusing to report an empty successful download.")

            logger.info(f"Fetching abstracts for {len(papers_raw)} papers...")
            self._fetch_abstracts_for_papers(
                papers_raw,
                year,
                max_workers=options.max_workers,
                timeout=options.timeout,
                verify_ssl=options.verify_ssl,
                request_delay=options.request_delay,
            )

        lightweight_papers_data = self._convert_to_lightweight_format(papers_raw, year)
        papers = validate_lightweight_papers(lightweight_papers_data)

        logger.info(f"Successfully downloaded {len(papers)} papers from ML4PS {year}")

        return papers

    def get_metadata(self) -> Dict[str, Any]:
        """
        Get plugin metadata.

        Returns
        -------
        dict
            Plugin metadata including name, description, supported years, conference name
        """
        return {
            "name": self.plugin_name,
            "description": self.plugin_description,
            "supported_years": self.supported_years,
            "conference_name": self.conference_name,
            "parameters": {
                "year": {
                    "type": "int",
                    "required": True,
                    "description": "Workshop year to download",
                    "default": max(self.supported_years, default=self._start_year),
                },
                "output_path": {"type": "str", "required": False, "description": "Path to save the downloaded data"},
                "force_download": {
                    "type": "bool",
                    "required": False,
                    "description": "Force re-download even if file exists",
                    "default": False,
                },
                "max_workers": {
                    "type": "int",
                    "required": False,
                    "description": "Maximum parallel workers for fetching abstracts",
                    "default": self._DEFAULT_MAX_WORKERS,
                },
            },
        }

    # Internal helper methods

    def _fetch_page(
        self,
        url: str,
        max_retries: int = 3,
        timeout: Optional[float] = None,
        verify_ssl: Optional[bool] = None,
        request_delay: float = 0.0,
    ) -> Optional[BeautifulSoup]:
        """Fetch and parse a web page, returning ``None`` after retries fail."""
        try:
            if request_delay > 0:
                time.sleep(request_delay)
            response = self._request(
                url,
                timeout if timeout is not None else self.timeout,
                verify_ssl if verify_ssl is not None else self.verify_ssl,
                max_attempts=max_retries,
            )
            return BeautifulSoup(response.content, "html.parser")
        except RuntimeError as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            return None

    def _clean_text(self, text: str) -> str:
        """Clean text by removing extra whitespace and unwanted characters."""
        text = re.sub(r"\[\s*paper\s*(?:pdf)?\s*\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\s*pdf\s*\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\s*poster\s*\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\s*video\s*\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\s*\]", "", text)
        text = re.sub(r"[🏅]", "", text)
        text = " ".join(text.split())
        return text.strip()

    def _extract_paper_id_from_poster_url(self, poster_url: str) -> Optional[str]:
        """Extract paper_id from poster URL (needed for fetching abstracts)."""
        match = re.search(r"/(\d+)\.png$", poster_url)
        if match:
            return match.group(1)
        return None

    def _fetch_abstract_and_openreview(
        self,
        paper_id: str,
        year: Optional[int] = None,
        timeout: Optional[float] = None,
        verify_ssl: Optional[bool] = None,
        request_delay: float = 0.0,
    ) -> tuple[Optional[str], Optional[str]]:
        """Fetch abstract and OpenReview URL from NeurIPS virtual conference page."""
        resolved_year = self._current_year if year is None else year
        virtual_base = self._get_neurips_virtual_base(resolved_year)
        if not virtual_base:
            return None, None

        url = f"{virtual_base}{paper_id}"
        soup = self._fetch_page(
            url,
            timeout=timeout,
            verify_ssl=verify_ssl,
            request_delay=request_delay,
        )

        if not soup:
            return None, None

        abstract_text = None
        openreview_url = None

        # Find the Abstract section
        abstract_heading = soup.find(["h3", "h4", "h5"], string=re.compile(r"Abstract", re.IGNORECASE))

        if abstract_heading:
            abstract_content = abstract_heading.find_next(["p", "div"])
            if abstract_content:
                abstract_text = abstract_content.get_text(strip=True)
                abstract_text = " ".join(abstract_text.split())
                abstract_text = re.sub(r"^Abstract\s*", "", abstract_text, flags=re.IGNORECASE)

        # Alternative: Look for div with class containing 'abstract'
        if not abstract_text:
            abstract_div = soup.find("div", class_=re.compile(r"abstract", re.IGNORECASE))
            if abstract_div:
                abstract_text = abstract_div.get_text(strip=True)
                abstract_text = " ".join(abstract_text.split())
                abstract_text = re.sub(r"^Abstract\s*", "", abstract_text, flags=re.IGNORECASE)

        # Find OpenReview link
        openreview_link = soup.find("a", class_=re.compile(r"action-btn"), href=re.compile(r"openreview\.net"))

        if not openreview_link:
            openreview_link = soup.find("a", href=re.compile(r"openreview\.net"))

        if openreview_link:
            href = openreview_link.get("href")
            openreview_url = href if isinstance(href, str) else None
            if openreview_url and not openreview_url.startswith("http"):
                openreview_url = urljoin("https://openreview.net", openreview_url)

        return abstract_text, openreview_url

    def _extract_paper_info_from_row(self, row, year: Optional[int] = None) -> Optional[Dict]:
        """Extract paper information from a table row."""
        cells = row.find_all("td")
        if len(cells) < 2:
            return None

        resolved_year = self._current_year if year is None else year
        base_url = self.get_url(resolved_year)

        try:
            # Extract paper ID
            paper_id = cells[0].get_text(strip=True)
            if not paper_id.isdigit():
                return None

            # Extract content from second cell
            content = cells[1]

            # Extract links
            links = content.find_all("a")
            paper_url = None
            poster_url = None
            video_url = None

            for link in links:
                href = link.get("href", "")
                link_text = link.get_text(strip=True).lower()

                if link_text in ("paper", "paper pdf", "pdf", "[paper]", "[paper pdf]", "[pdf]"):
                    paper_url = urljoin(base_url, href)
                elif link_text in ("poster", "[poster]"):
                    poster_url = urljoin(base_url, href)
                elif link_text in ("video", "[video]"):
                    video_url = urljoin(base_url, href)

            # Extract title from <strong> or <b> tag
            strong_tag = content.find(["strong", "b"])
            if strong_tag:
                title = strong_tag.get_text(strip=True)
            else:
                title = ""

            # Extract authors - handle both <br>...</br> and <br/> formats
            authors = ""
            br_tag = content.find("br")
            if br_tag:
                # Case 1: Authors inside <br> tag (old format: <br>Authors</br>)
                if br_tag.string:
                    authors = br_tag.string
                elif br_tag.contents:
                    authors_parts = []
                    for item in br_tag.contents:
                        if isinstance(item, str):
                            authors_parts.append(item.strip())
                        else:
                            authors_parts.append(item.get_text(strip=True))
                    authors = " ".join(authors_parts)

                # Case 2: Authors after self-closing <br/> tag (new format)
                if not authors.strip():
                    # Get all siblings after the br tag
                    authors_parts = []
                    for sibling in br_tag.next_siblings:
                        if isinstance(sibling, str):
                            text = sibling.strip()
                            if text:
                                authors_parts.append(text)
                        elif sibling.name not in ["a", "br"]:  # Skip links and nested br tags
                            text = sibling.get_text(strip=True)
                            if text:
                                authors_parts.append(text)
                    if authors_parts:
                        authors = " ".join(authors_parts)

            # Clean title and authors
            title = self._clean_text(title)
            authors_str = self._clean_text(authors)

            # Extract awards and determine event type
            full_text = content.get_text(separator=" ", strip=True)
            awards = []
            eventtype = "Poster"
            decision = "Accept (poster)"

            if "Spotlight Talk" in full_text:
                awards.append("Spotlight Talk")
                eventtype = "Spotlight"
                decision = "Accept (spotlight)"
            if "Best Poster (by Popular Vote -- tie)" in full_text:
                awards.append("Best Poster (by Popular Vote -- tie)")
            elif "Best Poster" in full_text:
                awards.append("Best Poster")
            if "Reproducibility Prize" in full_text:
                awards.append("Reproducibility Prize")

            # Remove awards from authors if they got mixed in
            for award in awards:
                authors_str = authors_str.replace(award, "").replace("🏅", "")
            authors_str = " ".join(authors_str.split())

            paper_info = {
                "id": int(paper_id),
                "title": title,
                "authors_str": authors_str,
                "paper_url": paper_url,
                "poster_url": poster_url,
                "video_url": video_url,
                "awards": awards if awards else [],
                "abstract": None,
                "neurips_paper_id": None,
                "eventtype": eventtype,
                "decision": decision,
            }

            return paper_info

        except Exception as e:
            logger.warning(f"Error parsing paper row: {e}")
            return None

    def _scrape_papers(
        self,
        year: Optional[int] = None,
        timeout: Optional[float] = None,
        verify_ssl: Optional[bool] = None,
        request_delay: float = 0.0,
    ) -> List[Dict]:
        """Scrape all papers from the workshop page."""
        resolved_year = self._current_year if year is None else year
        base_url = self.get_url(resolved_year)
        logger.info(f"Scraping ML4PS {resolved_year} workshop papers...")

        soup = self._fetch_page(
            base_url,
            timeout=timeout,
            verify_ssl=verify_ssl,
            request_delay=request_delay,
        )
        if not soup:
            return []

        # Find papers section
        papers_section = soup.find("h2", string=re.compile(r"Papers"))
        if not papers_section:
            logger.error("Could not find Papers section")
            return []

        # Find table
        table = papers_section.find_next("table")
        if not table:
            logger.error("Could not find papers table")
            return []

        # Extract papers
        papers = []
        rows = table.find_all("tr")
        logger.info(f"Processing {len(rows)} rows...")

        for row in rows:
            paper = self._extract_paper_info_from_row(row, resolved_year)
            if paper:
                papers.append(paper)
                if len(papers) % 50 == 0:
                    logger.info(f"Extracted {len(papers)} papers...")

        logger.info(f"Successfully scraped {len(papers)} papers")
        return papers

    def _fetch_single_abstract(
        self,
        paper: Dict,
        year: Optional[int] = None,
        timeout: Optional[float] = None,
        verify_ssl: Optional[bool] = None,
        request_delay: float = 0.0,
    ) -> tuple[Dict, bool]:
        """Fetch abstract for a single paper."""
        resolved_year = self._current_year if year is None else year
        if not paper.get("poster_url"):
            return paper, False

        neurips_paper_id = self._extract_paper_id_from_poster_url(paper["poster_url"])

        if not neurips_paper_id:
            return paper, False

        paper["neurips_paper_id"] = neurips_paper_id

        # Fetch abstract and OpenReview URL
        abstract, openreview_url = self._fetch_abstract_and_openreview(
            neurips_paper_id,
            resolved_year,
            timeout=timeout,
            verify_ssl=verify_ssl,
            request_delay=request_delay,
        )

        if abstract:
            paper["abstract"] = abstract

        if openreview_url:
            paper["openreview_url"] = openreview_url

        success = abstract is not None or openreview_url is not None
        return paper, success

    def _fetch_abstracts_for_papers(
        self,
        papers: List[Dict],
        year: Optional[int] = None,
        max_workers: int = 20,
        timeout: Optional[float] = None,
        verify_ssl: Optional[bool] = None,
        request_delay: float = 0.0,
    ):
        """Fetch abstracts for all papers in parallel."""
        resolved_year = self._current_year if year is None else year
        logger.info(f"Fetching abstracts for {len(papers)} papers using {max_workers} parallel workers...")

        success_count = 0
        fail_count = 0
        processed_count = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_paper = {
                executor.submit(
                    self._fetch_single_abstract,
                    paper,
                    resolved_year,
                    timeout,
                    verify_ssl,
                    request_delay,
                ): paper
                for paper in papers
            }

            for future in as_completed(future_to_paper):
                paper, success = future.result()

                processed_count += 1
                if success:
                    success_count += 1
                else:
                    fail_count += 1

                if processed_count % 10 == 0:
                    logger.info(
                        f"Progress: {processed_count}/{len(papers)} papers processed "
                        f"({success_count} abstracts fetched, {fail_count} failed)"
                    )

        logger.info(f"Abstract fetching complete: {success_count} successful, {fail_count} failed")

    def _convert_to_lightweight_format(self, papers: List[Dict], year: Optional[int] = None) -> List[Dict]:
        """
        Convert scraped papers to lightweight format.

        The lightweight format requires only:
        - title: str
        - authors: list (strings or dicts)
        - abstract: str
        - session: str
        - poster_position: str

        Optional fields:
        - id: int
        - paper_pdf_url: str
        - poster_image_url: str
        - url: str (OpenReview or other)
        - award: str
        - keywords: list
        """
        lightweight_papers = []
        resolved_year = self._current_year if year is None else year

        for paper in papers:
            # Extract author names from authors_str
            authors_str = paper.get("authors_str", "")
            authors = [name.strip() for name in authors_str.split(",") if name.strip()]
            authors = sanitize_author_names(authors)

            # Determine session based on event type
            session = f"ML4PhysicalSciences {resolved_year} Workshop"
            if paper.get("eventtype") == "Spotlight":
                session = f"ML4PhysicalSciences {resolved_year} Workshop - Spotlight"

            # Extract award from awards list if present
            awards_list = paper.get("awards", [])
            award_str = ", ".join(awards_list) if awards_list else None

            lightweight_paper = {
                # Required fields
                "title": paper["title"],
                "authors": authors,
                "abstract": paper.get("abstract") or "",
                "session": session,
                "poster_position": str(paper["id"]),  # Use paper ID as position
                # Optional fields
                "original_id": paper["id"],
                "paper_pdf_url": paper.get("paper_url"),
                "poster_image_url": paper.get("poster_url"),
                "url": paper.get("openreview_url") or paper.get("paper_url"),
                "award": award_str,
                "year": resolved_year,
                "conference": self.conference_name,  # Use plugin's conference_name for consistency
            }

            # Remove None values from optional fields (keep empty strings for required fields)
            lightweight_paper = {k: v for k, v in lightweight_paper.items() if v is not None}

            lightweight_papers.append(lightweight_paper)

        return lightweight_papers


# Auto-register the plugin when imported
def _register() -> None:
    """Auto-register the ML4PS plugin."""
    from abstracts_explorer.plugins import register_plugin

    plugin = ML4PSDownloaderPlugin()
    register_plugin(plugin)
    logger.debug("ML4PS downloader plugin registered")


# Register on import
_register()
