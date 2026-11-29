# Plugin System

Abstracts Explorer includes an extensible plugin system that allows you to download papers from multiple sources beyond the official NeurIPS conference.

## Overview

All plugins subclass `DownloaderPlugin` and return lightweight
`LightweightPaper` objects. HTTP-based sources typically subclass
`HTTPDownloaderPlugin` (shared retry/rate-limit handling), and EventHosts-backed
conferences subclass `JSONConferenceDownloaderPlugin`.

### EventHosts JSON sources

Conference plugins backed by EventHosts can extend
`JSONConferenceDownloaderPlugin`. For main URLs ending in
`-orals-posters.json`, the downloader automatically retrieves the corresponding
`-abstracts.json` file when records do not contain inline abstracts. Abstracts are
joined by paper/event ID before lightweight validation. Existing inline abstracts
are preserved, and unmatched records are reported and skipped.

If the companion file cannot be downloaded or parsed, the valid records are still
cached and the still-missing IDs are recorded in `<cache>.failed.json` (for example
`data/neurips_2026.failed.json`). The next download refreshes the data and
merges recovered abstracts into the cache. Records that are simply absent from a
successfully downloaded companion file are treated as genuinely having no abstract
and are not retried. Delete the sidecar file to skip the automatic retry.

Plugins with a different companion URL convention can override
`get_companion_abstracts_url()`.

## Available Plugins

### aaai

Official AAAI conference proceedings downloader using Open Journal Systems (OJS).

```bash
uv run abstracts-explorer data download --conference aaai --year 2026
```

- **Years**: 2010 onward; current-year availability is checked against proceedings.
  Earlier proceedings outside OJS are not supported.
- **Source**: [Official proceedings archive](https://ojs.aaai.org/index.php/AAAI/issue/archive)
- **Fields**: Title, authors, abstract, proceedings section as `session`, conference
  year, article ID, article/PDF URLs, and keywords when provided.
  Unavailable poster positions are empty; presentation times are not inferred.
- **Scope**: AAAI sections only; excludes frontmatter and separately labeled
  co-located IAAI/EAAI sections.

The downloader follows archive pagination to include all matching issues and
deduplicates by article ID. Requests are sequential, with a 0.5-second delay by
default, so a full recent year can take a long time. Existing JSON caches are
reused; use CLI `--force` to fetch fresh data.

Individual issue and article pages are retried on transient failures. If a page
still fails, it is skipped so the rest of the year continues; successful papers
are cached, and failed URLs are recorded in `<cache>.failed.json` (for example
`data/aaai_2023.failed.json`). The next download retries those URLs automatically
and merges recovered papers into the cache. Delete the sidecar file to skip
automatic retries.

### neurips

Official NeurIPS conference data downloader.

```bash
uv run abstracts-explorer data download --conference neurips --year 2025
```

- **Years**: 1987 onward (2020+ from EventHosts JSON, earlier from the NeurIPS proceedings)
- **Source**: [neurips.cc](https://neurips.cc/) / [papers.nips.cc](https://papers.nips.cc/)
- **Fields**: Full schema (~40+ fields)

Pre-2020 years are scraped from the official NeurIPS proceedings. Those
records have no session, poster position, room, or presentation time, and some
older papers may not have an abstract. Per-paper fetch failures are recorded in
a `<cache>.failed.json` sidecar and retried on the next run.

### icml

Official ICML conference data downloader.

```bash
uv run abstracts-explorer data download --conference icml --year 2019
```

- **Years**: 2013 onward (2020+ from EventHosts JSON, earlier from PMLR proceedings)
- **Source**: [proceedings.mlr.press](https://proceedings.mlr.press/)
- **Fields**: Full schema with abstracts; pre-2020 records lack session/poster metadata

### iclr

Official ICLR conference data downloader.

```bash
uv run abstracts-explorer data download --conference iclr --year 2019
```

- **Years**: 2017 onward (2020+ from EventHosts JSON, earlier from OpenReview)
- **Source**: [openreview.net](https://openreview.net/) with a
  [Semantic Scholar](https://www.semanticscholar.org/) fallback
- **Fields**: Full schema with abstracts; pre-2020 records lack session/poster metadata

The OpenReview API can be protected by a bot challenge. When an
unauthenticated request is rejected and no credentials are configured, the
downloader prompts for an OpenReview email and password in an interactive
terminal (leave the email empty to skip). You can also provide credentials
up-front with `--openreview-email` and `--openreview-password` (or the
`OPENREVIEW_EMAIL`/`OPENREVIEW_PASSWORD` environment variables), or pass an
existing bearer token with `--openreview-token`. When OpenReview is unavailable,
the downloader falls back to the Semantic Scholar bulk search API. Use
`--request-delay` to slow down requests if the fallback rate-limits.

### ml4ps

ML4PS (Machine Learning for Physical Sciences) workshop downloader.

```bash
uv run abstracts-explorer data download --conference ml4ps --year 2025
```

- **Years**: 2025
- **Source**: [ML4PS Workshop](https://ml4physicalsciences.github.io/)
- **Fields**: Full schema with abstracts from NeurIPS virtual site

### haicon

HAICON (Helmholtz AI Conference) data downloader.

```bash
uv run abstracts-explorer data download --conference haicon --year 2026
```

- **Years**: 2026+
- **Source**: [ConfTool](https://www.conftool.pro/haicon26/) / [haicon.cc](https://haicon.cc/)
- **Fields**: Lightweight schema (title, authors, abstract, session, keywords, start time)

### agu

AGU annual meeting abstracts from the public m-anage program API.

```bash
uv run abstracts-explorer data download --conference agu --year 2026
```

- **Years**: 2014 onward (2014–2023 use the legacy `fmYY` slug, 2024+ use `aguYY`)
- **Source**: [AGU program](https://studio.m-anage.com/agu/)
- **Fields**: Lightweight schema (title, authors, abstract, session, and presentation number when available)
- **Concurrency**: Session, paper, and people-index requests run concurrently.
  Use `--max-workers` to tune concurrency (default: 20 from the CLI, 16 when
  calling the plugin directly). Use `--request-delay` to add a per-request
  delay if m-anage starts rate-limiting.
- **Resume**: Long downloads checkpoint completed phases next to the output
  file. If a run is interrupted, rerun to resume; `--force` still reuses a
  matching checkpoint. Use `--no-resume` to discard a checkpoint and start
  fresh.
- **Progress**: The plugin shows progress bars for session discovery, paper fetching,
  people indexing, and fallback batch reads in interactive terminals. Resumed
  runs keep the full totals and count checkpointed entries as completed
  progress instead of resetting the bars. Pass `progress=True` or
  `progress=False` to force them on or off.

## Using Plugins via CLI

### List Available Plugins

```bash
uv run abstracts-explorer data download --list-plugins
```

### Download with a Plugin

```bash
# Basic usage
uv run abstracts-explorer data download --conference ml4ps --year 2025

# With options
uv run abstracts-explorer data download \
    --conference ml4ps \
    --year 2025 \
    \
    --fetch-abstracts \
    --max-workers 10
```

## Creating Your Own Plugin

### When to Use Each API

**Use Full Schema API when:**

- Downloading from official sources with rich metadata
- You need precise control over all ~40+ schema fields
- Handling complex data transformations
- Source provides detailed information (PDFs, posters, event times, etc.)

**Use Lightweight API when:**

- Scraping workshops or small conferences
- Only essential paper information is available
- You want quick plugin development
- Minimal boilerplate code

### Lightweight API (Recommended)

The Lightweight API requires only 5 fields per paper and optionally supports 8 more.

#### Required Fields

- `title` (str): Paper title
- `authors` (list): List of author names (strings or dicts with 'name' key)
- `abstract` (str): Paper abstract
- `session` (str): Session/workshop name
- `poster_position` (str): Poster identifier or position

#### Optional Fields

- `id` (int): Paper ID (auto-generated if not provided)
- `paper_pdf_url` (str): URL to paper PDF
- `poster_image_url` (str): URL to poster image
- `url` (str): General URL (OpenReview, ArXiv, etc.)
- `room_name` (str): Presentation room
- `keywords` (list): Keywords/tags
- `starttime` (str): Start time
- `endtime` (str): End time
- `award` (str): Award name (e.g., "Best Paper Award", "Outstanding Paper")

#### Example: Simple Workshop Plugin

Create `my_workshop_plugin.py`:

```python
from abstracts_explorer.plugins import (
    DownloaderPlugin,
    convert_to_lightweight_schema,
    register_plugin
)
import requests
from bs4 import BeautifulSoup


class MyWorkshopPlugin(DownloaderPlugin):
    """Downloader for My Workshop."""
    
    plugin_name = "myworkshop"
    plugin_description = "My Workshop downloader"
    supported_years = [2024, 2025]
    
    def download(self, year=None, output_path=None, force_download=False, **kwargs):
        """Download papers from My Workshop website."""
        self.validate_year(year)
        
        # Scrape workshop website
        url = f'https://myworkshop.com/{year}/papers'
        response = requests.get(url)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        papers = []
        for paper_elem in soup.find_all('div', class_='paper'):
            paper = {
                # Required fields
                'title': paper_elem.find('h2', class_='title').text.strip(),
                'authors': [
                    a.text.strip() 
                    for a in paper_elem.find_all('span', class_='author')
                ],
                'abstract': paper_elem.find('p', class_='abstract').text.strip(),
                'session': paper_elem.get('data-session', 'Main Track'),
                'poster_position': paper_elem.get('data-poster', 'TBD'),
                
                # Optional fields
                'paper_pdf_url': paper_elem.find('a', class_='pdf')['href'] if paper_elem.find('a', class_='pdf') else None,
                'keywords': [
                    tag.text.strip() 
                    for tag in paper_elem.find_all('span', class_='tag')
                ],
            }
            papers.append(paper)
        
        # Convert to full NeurIPS schema
        return convert_to_lightweight_schema(
            papers,
            session_default=f'My Workshop {year}',
            event_type='Workshop Poster',
            source_url=url
        )
    
    def get_metadata(self):
        """Return plugin metadata."""
        return {
            'name': self.plugin_name,
            'description': self.plugin_description,
            'supported_years': self.supported_years
        }


# Auto-register the plugin
def _register():
    register_plugin(MyWorkshopPlugin())

_register()
```

#### Using Your Plugin

```python
# Import to register
from my_workshop_plugin import MyWorkshopPlugin

# Or use via CLI
# uv run abstracts-explorer data download --conference myworkshop --year 2025
```

#### Flexible Author Format

The Lightweight API accepts authors in multiple formats:

```python
# Simple strings
'authors': ['John Doe', 'Jane Smith']

# Dicts with name
'authors': [
    {'name': 'John Doe', 'affiliation': 'MIT'},
    {'name': 'Jane Smith', 'affiliation': 'Stanford'}
]

# Mixed (will be converted to strings)
'authors': [
    'John Doe',
    {'name': 'Jane Smith'}
]
```

### Full Schema API

For more complex cases where you need complete control over all fields.

#### Example: Advanced Plugin

```python
from abstracts_explorer.plugins import DownloaderPlugin, register_plugin
import requests


class AdvancedPlugin(DownloaderPlugin):
    """Advanced plugin with full schema control."""
    
    plugin_name = "advanced"
    plugin_description = "Advanced conference downloader"
    supported_years = [2024, 2025]
    
    def download(self, year=None, output_path=None, force_download=False, **kwargs):
        """Download papers with full schema."""
        self.validate_year(year)
        
        # Your complex data fetching logic
        papers_data = self._fetch_from_api(year)
        
        # Build full schema
        results = []
        for raw_paper in papers_data:
            paper = {
                # Core fields
                'id': raw_paper['id'],
                'name': raw_paper['title'],
                'abstract': raw_paper['abstract'],
                
                # Author information
                'authors': [
                    {
                        'name': author['full_name'],
                        'institution': author.get('affiliation', ''),
                        'email': author.get('email', '')
                    }
                    for author in raw_paper['authors']
                ],
                
                # Event information
                'session': raw_paper.get('session_name', f'Conference {year}'),
                'event_type': raw_paper.get('presentation_type', 'Poster'),
                'poster_position': raw_paper.get('poster_id', 'TBD'),
                'room_name': raw_paper.get('room', ''),
                
                # URLs and media
                'paper_pdf_url': raw_paper.get('pdf_link'),
                'poster_image_url': raw_paper.get('poster_image'),
                'openreview_url': raw_paper.get('openreview_link'),
                
                # Metadata
                'keywords': raw_paper.get('keywords', []),
                'tldr': raw_paper.get('summary', ''),
                
                # Timestamps
                'starttime': raw_paper.get('start_time'),
                'endtime': raw_paper.get('end_time'),
                
                # Additional fields...
            }
            results.append(paper)
        
        return {
            'count': len(results),
            'next': None,
            'previous': None,
            'results': results
        }
    
    def get_metadata(self):
        """Return plugin metadata."""
        return {
            'name': self.plugin_name,
            'description': self.plugin_description,
            'supported_years': self.supported_years
        }
    
    def _fetch_from_api(self, year):
        """Fetch data from external API."""
        response = requests.get(f'https://api.example.com/papers?year={year}')
        return response.json()['papers']


def _register():
    register_plugin(AdvancedPlugin())

_register()
```

## Schema Conversion

The `convert_to_lightweight_schema()` function automatically converts lightweight format to the full NeurIPS schema:

```python
from abstracts_explorer.plugins import convert_to_lightweight_schema

papers = [
    {
        'title': 'Paper Title',
        'authors': ['John Doe', 'Jane Smith'],
        'abstract': 'Paper abstract...',
        'session': 'Morning Session',
        'poster_position': 'A1',
        'paper_pdf_url': 'https://example.com/paper.pdf',
    }
]

full_schema_data = convert_to_lightweight_schema(
    papers,
    session_default='Workshop 2025',
    event_type='Workshop Poster',
    source_url='https://workshop.com/2025'
)

# Result has full schema with ~40+ fields
print(full_schema_data['count'])  # 1
print(full_schema_data['results'][0]['name'])  # 'Paper Title'
print(full_schema_data['results'][0]['eventmedia'])  # Generated from URLs
```

### Converter Parameters

- `papers` (list): List of lightweight format papers
- `session_default` (str): Default session name if not provided
- `event_type` (str): Default event type (e.g., 'Workshop Poster', 'Conference Talk')
- `source_url` (str, optional): Source URL for reference

## Plugin Installation

### From Package

If your plugin is in the package's `src/abstracts_explorer/plugins/` directory, it will be auto-discovered when the package loads.

### External Plugin

For plugins outside the package:

```python
# In your code
from abstracts_explorer.plugins import register_plugin
from my_external_plugin import MyPlugin

register_plugin(MyPlugin())
```

Or set `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/plugins:$PYTHONPATH
uv run abstracts-explorer data download --conference myplugin --year 2025
```

## Testing Your Plugin

### Unit Test Example

```python
import pytest
from my_plugin import MyPlugin


def test_plugin_metadata():
    """Test plugin metadata."""
    plugin = MyPlugin()
    metadata = plugin.get_metadata()
    
    assert metadata['name'] == 'myplugin'
    assert 2025 in metadata['supported_years']


def test_plugin_download():
    """Test plugin download."""
    plugin = MyPlugin()
    data = plugin.download(year=2025)
    
    # Check schema
    assert 'count' in data
    assert 'results' in data
    assert data['count'] == len(data['results'])
    
    # Check paper structure
    if data['results']:
        paper = data['results'][0]
        assert 'name' in paper
        assert 'abstract' in paper
        assert 'authors' in paper


def test_invalid_year():
    """Test invalid year handling."""
    plugin = MyPlugin()
    
    with pytest.raises(ValueError):
        plugin.download(year=2099)
```

### Manual Testing

```python
from my_plugin import MyPlugin

# Create instance
plugin = MyPlugin()

# Test metadata
print(plugin.get_metadata())

# Test download
data = plugin.download(year=2025)
print(f"Downloaded {data['count']} papers")

# Verify first paper
if data['results']:
    paper = data['results'][0]
    print(f"Title: {paper['name']}")
    print(f"Authors: {len(paper['authors'])} authors")
    print(f"Abstract length: {len(paper['abstract'])} chars")
```

## Best Practices

### 1. Error Handling

```python
def download(self, year=None, **kwargs):
    self.validate_year(year)
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to fetch data: {e}")
    
    try:
        data = response.json()
    except ValueError as e:
        raise RuntimeError(f"Invalid JSON response: {e}")
```

### 2. Caching

```python
def download(self, year=None, output_path=None, force_download=False, **kwargs):
    # Check if already downloaded
    if output_path and Path(output_path).exists() and not force_download:
        logger.info(f"Data already exists at {output_path}")
        # Load and return cached data
        return self._load_cached_data(output_path)
    
    # Download fresh data
    return self._fetch_from_source(year)
```

### 3. Logging

```python
import logging

logger = logging.getLogger(__name__)

class MyPlugin(DownloaderPlugin):
    def download(self, year=None, **kwargs):
        logger.info(f"Starting download for {year}")
        
        papers = self._scrape_papers(year)
        logger.info(f"Found {len(papers)} papers")
        
        return convert_to_lightweight_schema(papers, ...)
```

### 4. Progress Indication

```python
from tqdm import tqdm

def _scrape_papers(self, year):
    paper_links = self._get_paper_links(year)
    papers = []
    
    for link in tqdm(paper_links, desc="Scraping papers"):
        paper = self._scrape_single_paper(link)
        papers.append(paper)
    
    return papers
```

### 5. Rate Limiting

```python
import time

def _scrape_papers(self, year, delay=1.0):
    papers = []
    
    for link in paper_links:
        paper = self._scrape_single_paper(link)
        papers.append(paper)
        time.sleep(delay)  # Be nice to the server
    
    return papers
```

## API Comparison

| Feature             | Lightweight API              | Full Schema API                 |
| ------------------- | ---------------------------- | ------------------------------- |
| **Required Fields** | 5 fields                     | ~15 fields                      |
| **Total Fields**    | 13 fields                    | ~40+ fields                     |
| **Complexity**      | Low                          | High                            |
| **Setup Time**      | Minutes                      | Hours                           |
| **Use Case**        | Workshops, small conferences | Official conferences, rich data |
| **Auto-conversion** | Yes                          | N/A                             |
| **Author Format**   | Flexible (strings/dicts)     | Strict dict format              |
| **Validation**      | Automatic                    | Manual                          |

## See Also

- [CLI Reference](cli_reference.md) - Command-line interface documentation
- [Usage Guide](usage.md) - General package usage
- [Plugin README](https://github.com/thawn/abstracts-explorer/blob/main/src/abstracts_explorer/plugins/README.md) - Technical plugin guide
