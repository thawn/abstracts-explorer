"""Tests for interesting-paper summaries and recommendations."""

from collections import Counter
from unittest.mock import Mock, patch

import pytest

from abstracts_explorer.interesting_papers import (
    load_interesting_papers,
    normalize_priorities,
    recommend_related_papers,
    suggest_authors_to_meet,
    summarize_interesting_papers,
)


def _paper(
    uid: str,
    title: str = None,
    conference: str = "ICLR",
    year: int = 2026,
    keywords=None,
    authors=None,
    session: str = "Oral",
    abstract: str = "An abstract about transformers and alignment.",
):
    return {
        "uid": uid,
        "title": title or f"Paper {uid}",
        "authors": authors or ["Alice", "Bob"],
        "abstract": abstract,
        "session": session,
        "year": year,
        "conference": conference,
        "keywords": keywords or ["transformers", "alignment"],
        "generated_keywords": keywords or ["transformers", "alignment"],
    }


def _mock_db(papers):
    db = Mock()
    by_uid = {paper["uid"]: paper for paper in papers}
    db.get_papers_by_uids.side_effect = lambda uids: [by_uid[uid] for uid in uids if uid in by_uid]
    db.keyword_search.return_value = [paper for paper in papers if paper["uid"] not in {"p1", "p2"}]
    db.resolve_paper_uids.return_value = [paper["uid"] for paper in papers]
    return db


class TestNormalizePriorities:
    def test_normalizes_dict_ratings(self):
        result = normalize_priorities(
            {
                "a": {"priority": 4},
                "b": {"priority": "5", "searchTerm": "llms"},
                "c": {"priority": -2},
            }
        )

        assert result["a"] == {"priority": 4, "searchTerm": "Unknown"}
        assert result["b"] == {"priority": 5, "searchTerm": "llms"}
        assert result["c"] == {"priority": 0, "searchTerm": "Unknown"}

    @pytest.mark.parametrize("value", [4, None, [5], "5"])
    def test_rejects_legacy_scalar_ratings(self, value):
        with pytest.raises(ValueError, match="Invalid rating format"):
            normalize_priorities({"a": value})


class TestLoadInterestingPapers:
    def test_filters_by_conference_and_year(self):
        papers = [
            _paper("p1", conference="ICLR", year=2026),
            _paper("p2", conference="ICLR", year=2026),
            _paper("p3", conference="NeurIPS", year=2025),
        ]
        db = _mock_db(papers)

        loaded = load_interesting_papers(
            db,
            priorities={"p1": {"priority": 5}, "p2": {"priority": 4}, "p3": {"priority": 3}},
            conference="ICLR 2026",
        )

        assert [paper["uid"] for paper in loaded["papers"]] == ["p1", "p2"]
        assert loaded["filters"] == {"conferences": ["ICLR"], "years": [2026]}


class TestSummarizeInterestingPapers:
    def test_summary_statistics_and_papers(self):
        papers = [
            _paper("p1", keywords=["transformers", "alignment"]),
            _paper("p2", title="Second", keywords=["alignment", "rl"]),
            _paper("p3", conference="NeurIPS", year=2025),
        ]
        db = _mock_db(papers)

        summary = summarize_interesting_papers(
            db,
            priorities={
                "p1": {"priority": 5, "searchTerm": "llms"},
                "p2": {"priority": 4, "searchTerm": "llms"},
                "p3": {"priority": 3},
            },
            conference="ICLR",
            years=[2026],
        )

        assert summary["total_interesting"] == 2
        assert summary["rated_count"] == 2
        assert summary["average_rating"] == 4.5
        assert summary["rating_distribution"]["5"] == 1
        assert summary["rating_distribution"]["4"] == 1
        assert summary["conferences"] == {"ICLR": 2}
        assert summary["years"] == {"2026": 2}
        assert summary["top_rated_papers"][0]["uid"] == "p1"
        assert summary["top_rated_papers"][0]["abstract_snippet"]
        assert "alignment" in summary["top_keywords"]
        assert [paper["uid"] for paper in summary["papers"]] == ["p1", "p2"]

    def test_summary_selects_up_to_three_papers_per_search_term(self):
        papers = []
        priorities = {}
        terms = [f"topic-{index}" for index in range(4)]
        for term_index, term in enumerate(terms):
            for paper_index in range(4):
                uid = f"p{term_index}-{paper_index}"
                papers.append(_paper(uid, title=f"{term} paper {paper_index}"))
                priorities[uid] = {"priority": 5 - paper_index, "searchTerm": term}

        summary = summarize_interesting_papers(_mock_db(papers), priorities=priorities)

        selected = summary["top_rated_papers"]
        counts = Counter(paper["searchTerm"] for paper in selected)
        assert len(selected) == 12
        assert counts == {term: 3 for term in terms}
        for term_index, term in enumerate(terms):
            term_papers = [paper for paper in selected if paper["searchTerm"] == term]
            assert [paper["uid"] for paper in term_papers] == [
                f"p{term_index}-0",
                f"p{term_index}-1",
                f"p{term_index}-2",
            ]
            assert all(paper["abstract_snippet"] for paper in term_papers)

    def test_empty_summary_has_warning(self):
        db = _mock_db([])
        summary = summarize_interesting_papers(db, priorities={})

        assert summary["total_interesting"] == 0
        assert summary["warning"]

    def test_top_keywords_use_generated_keywords_not_source_keywords(self):
        paper = _paper("p1", keywords=["source keyword"])
        paper["generated_keywords"] = ["generated keyword"]
        db = _mock_db([paper])

        summary = summarize_interesting_papers(db, priorities={"p1": {"priority": 5}}, conference="ICLR")

        assert "generated keyword" in summary["top_keywords"]
        assert "source keyword" not in summary["top_keywords"]


class TestRecommendRelatedPapers:
    def _mock_embeddings(self, query_result):
        em = Mock()
        em.collection.get.return_value = {
            "ids": ["p1", "p2"],
            "embeddings": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        }
        em.collection.count.return_value = 4
        em.collection.query.return_value = query_result
        return em

    def test_recommends_nearest_unrated_papers(self):
        papers = [
            _paper("p1"),
            _paper("p2"),
            _paper("p3", title="Recommended", keywords=["alignment"], authors=["Alice"]),
            _paper("p4", title="Other"),
        ]
        db = _mock_db(papers)
        em = self._mock_embeddings(
            {
                "ids": [["p1", "p3", "p4"]],
                "distances": [[0.0, 0.2, 0.4]],
            }
        )

        result = recommend_related_papers(
            db,
            em,
            priorities={"p1": {"priority": 5}, "p2": {"priority": 1}},
            conferences=["ICLR"],
            years=[2026],
            limit=2,
        )

        assert result["seed_count"] == 2
        assert [paper["uid"] for paper in result["papers"]] == ["p3", "p4"]
        assert result["papers"][0]["recommendation_score"] == 0.8
        assert any("alignment" in reason for reason in result["papers"][0]["recommendation_reasons"])
        # Seed papers are excluded from recommendations.
        assert all(paper["uid"] not in {"p1", "p2"} for paper in result["papers"])

    def test_infers_scope_from_seed_papers(self):
        papers = [_paper("p1"), _paper("p2")]
        db = _mock_db(papers)
        em = self._mock_embeddings({"ids": [[]], "distances": [[]]})

        recommend_related_papers(db, em, priorities={"p1": {"priority": 5}, "p2": {"priority": 1}}, limit=5)

        assert em.collection.query.call_args.kwargs["ids"] == ["p1", "p2"]

    def test_falls_back_to_metadata_when_embeddings_missing(self):
        papers = [_paper("p1")]
        db = _mock_db(papers)
        db.keyword_search.return_value = [_paper("p3", title="Keyword Match")]
        em = Mock()
        em.collection.get.return_value = {"ids": ["p1"], "embeddings": None}

        result = recommend_related_papers(db, em, priorities={"p1": {"priority": 5}}, limit=5)

        assert result["papers"]
        assert result["papers"][0]["uid"] == "p3"
        assert result["warning"]


class TestConferenceYearParsing:
    def test_apostrophe_year_is_split(self):
        papers = [_paper("p1", conference="ICLR", year=2026)]
        db = _mock_db(papers)

        loaded = load_interesting_papers(db, priorities={"p1": {"priority": 5}}, conference="ICLR'26")

        assert loaded["filters"] == {"conferences": ["ICLR"], "years": [2026]}
        assert [paper["uid"] for paper in loaded["papers"]] == ["p1"]


class TestSuggestAuthorsToMeet:
    def _recommendations(self, papers):
        return {
            "papers": papers,
            "recommendations_count": len(papers),
            "filters": {"conferences": ["ICLR"], "years": [2026]},
            "warning": None,
        }

    def test_ranks_by_similarity_weighted_frequency(self):
        seed = _paper("p1", authors=["Alice", "Bob"])
        db = _mock_db([seed])
        recommendations = self._recommendations(
            [
                _paper("r1", authors=["Alice", "Carol"], session="Poster"),
                _paper("r2", authors=["Alice", "Carol"]),
                _paper("r3", authors=["Bob"]),
            ]
        )
        for paper, score in zip(recommendations["papers"], [0.9, 0.8, 0.5]):
            paper["recommendation_score"] = score
        recommendations["papers"][0]["poster_position"] = "12"

        with patch(
            "abstracts_explorer.interesting_papers.authors.recommend_related_papers",
            return_value=recommendations,
        ) as mock_recommend:
            result = suggest_authors_to_meet(
                db,
                Mock(),
                priorities={"p1": {"priority": 5}},
                limit=10,
                paper_limit=20,
            )

        mock_recommend.assert_called_once()
        assert mock_recommend.call_args.kwargs["limit"] == 20
        assert [author["name"] for author in result["authors"]] == ["Alice", "Carol", "Bob"]
        assert [author["score"] for author in result["authors"]] == [2.7, 1.7, 1.5]
        assert result["authors"][0]["starred_author"] is True
        assert result["authors"][1]["starred_author"] is False
        assert result["authors"][2]["starred_author"] is True
        assert result["authors"][0]["similar_paper_count"] == 2
        assert result["authors"][0]["starred_paper_count"] == 1
        assert result["authors"][0]["papers"][0]["poster_position"] == "12"
        assert result["authors"][2]["starred_papers"][0]["priority"] == 5
        assert result["papers_considered"] == 3
        assert result["seed_count"] == 1

    def test_dedupes_author_names_case_insensitively(self):
        seed = _paper("p1", authors=["Alice  Smith"])
        db = _mock_db([seed])
        recommended = _paper("r1", authors=["alice smith"])
        recommended["recommendation_score"] = 0.7
        recommendations = self._recommendations([recommended])

        with patch(
            "abstracts_explorer.interesting_papers.authors.recommend_related_papers",
            return_value=recommendations,
        ):
            result = suggest_authors_to_meet(db, Mock(), priorities={"p1": {"priority": 5}})

        assert result["authors_count"] == 1
        assert result["authors"][0]["similar_paper_count"] == 1
        assert result["authors"][0]["starred_paper_count"] == 1

    def test_respects_author_limit(self):
        seed = _paper("p1", authors=["Alice"])
        db = _mock_db([seed])
        recommendations = self._recommendations(
            [_paper(f"r{index}", authors=[f"Author {index}"]) for index in range(5)]
        )
        for index, paper in enumerate(recommendations["papers"]):
            paper["recommendation_score"] = 1.0 - index / 10

        with patch(
            "abstracts_explorer.interesting_papers.authors.recommend_related_papers",
            return_value=recommendations,
        ):
            result = suggest_authors_to_meet(db, Mock(), priorities={"p1": {"priority": 5}}, limit=2)

        assert result["authors_count"] == 2

    def test_empty_when_no_interesting_papers(self):
        db = _mock_db([])

        result = suggest_authors_to_meet(db, Mock(), priorities={})

        assert result["authors"] == []
        assert result["authors_count"] == 0
        assert "No interesting papers" in result["warning"]
