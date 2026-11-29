"""
Keyword extraction, aggregation, and generation support.

This package provides TF-IDF keyword extraction from result sets, aggregation
of stored generated keywords, and TF-IDF generation for papers. Generated
keywords are stored in the ``papers.generated_keywords`` column and used for
runtime topic aggregation instead of the source keywords supplied by
downloaders.
"""

from abstracts_explorer.keywords.extraction import extract_top_keywords, top_keywords_from_papers
from abstracts_explorer.keywords.generation import generate_keywords_for_scope, top_terms_for_documents

__all__ = [
    "extract_top_keywords",
    "generate_keywords_for_scope",
    "top_keywords_from_papers",
    "top_terms_for_documents",
]
