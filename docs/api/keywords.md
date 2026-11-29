# Keywords Module

The keywords module handles TF-IDF keyword extraction from result sets,
aggregation of stored generated keywords, and per-paper keyword generation.

## Quick Start

```python
from abstracts_explorer.keywords import extract_top_keywords, top_keywords_from_papers

# Prefer stored generated keywords when available
topics = top_keywords_from_papers(papers, n_keywords=10)

# Fall back to TF-IDF extraction for inputs without generated keywords
if not topics:
    topics = extract_top_keywords(papers, n_keywords=10)
```

## API Reference

```{eval-rst}
.. automodule:: abstracts_explorer.keywords
   :members:
   :undoc-members:
   :show-inheritance:
```
