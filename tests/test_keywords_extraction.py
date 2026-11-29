"""Tests for runtime keyword extraction and aggregation."""

from abstracts_explorer.keywords import extract_top_keywords, top_keywords_from_papers


class TestExtractTopKeywords:
    """Tests for the extract_top_keywords helper function."""

    def test_returns_empty_list_for_empty_input(self):
        """Should return empty list when no papers are provided."""
        result = extract_top_keywords([])
        assert result == []

    def test_returns_empty_list_for_papers_without_text(self):
        """Should return empty list when all papers have no title or abstract."""
        result = extract_top_keywords([{"uid": "p1"}, {"uid": "p2"}])
        assert result == []

    def test_extracts_keywords_from_single_paper(self):
        """Should extract keywords from a single paper."""
        papers = [
            {
                "title": "Neural Network Optimization",
                "abstract": "We study gradient descent optimization for neural networks.",
            }
        ]
        result = extract_top_keywords(papers, n_keywords=3)
        assert isinstance(result, list)
        assert len(result) <= 3
        assert all(isinstance(kw, str) for kw in result)

    def test_extracts_keywords_from_multiple_papers(self):
        """Should extract keywords from multiple papers."""
        papers = [
            {
                "title": "Deep Learning for Vision",
                "abstract": "Convolutional neural networks for image classification.",
            },
            {"title": "Transformer Models", "abstract": "Attention mechanism in deep learning for NLP tasks."},
            {
                "title": "Reinforcement Learning",
                "abstract": "Policy gradient methods for deep reinforcement learning agents.",
            },
        ]
        result = extract_top_keywords(papers, n_keywords=5)
        assert isinstance(result, list)
        assert len(result) <= 5
        assert all(isinstance(kw, str) for kw in result)
        assert all(len(kw.split()) >= 2 for kw in result)
        all_kw = " ".join(result).lower()
        assert "deep learning" in all_kw

    def test_respects_n_keywords_parameter(self):
        """Should return at most n_keywords results."""
        papers = [
            {"title": "Neural Networks", "abstract": "Deep learning optimization with gradient descent algorithms."},
            {
                "title": "Convolutional Networks",
                "abstract": "Image recognition with convolutional neural network layers.",
            },
        ]
        for n in [1, 3, 5]:
            result = extract_top_keywords(papers, n_keywords=n)
            assert len(result) <= n

    def test_supports_custom_ngram_range(self):
        """Should honor a custom n-gram range such as unigrams and bigrams."""
        papers = [
            {"title": "Deep Learning for Vision"},
            {"title": "Deep Learning at Scale"},
        ]

        result = extract_top_keywords(papers, n_keywords=5, ngram_range=(1, 2))

        assert result
        assert all(len(keyword.split()) <= 2 for keyword in result)


class TestTopKeywordsFromPapers:
    """Tests for runtime aggregation of stored generated keywords."""

    def test_aggregates_case_insensitively_and_preserves_first_spelling(self):
        papers = [
            {"generated_keywords": ["Deep Learning", "Transformers"]},
            {"generated_keywords": ["deep learning", "Alignment"]},
            {"generated_keywords": ["DEEP LEARNING"]},
        ]

        result = top_keywords_from_papers(papers, n_keywords=3)

        assert result == ["Deep Learning", "Transformers", "Alignment"]

    def test_returns_empty_when_no_generated_keywords(self):
        assert top_keywords_from_papers([{"keywords": ["source"]}]) == []

    def test_ignores_source_keywords(self):
        papers = [{"keywords": ["source"], "generated_keywords": ["generated"]}]

        assert top_keywords_from_papers(papers) == ["generated"]
