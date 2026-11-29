"""
Topic-relevance analysis tools.
"""

import json
import logging
from collections import Counter
from typing import Optional

from abstracts_explorer.embeddings import QueryEmbedding
from abstracts_explorer.mcp import resources, shared_dependencies
from abstracts_explorer.mcp.errors import ToolError
from abstracts_explorer.mcp.server import mcp

logger = logging.getLogger(__name__)


@mcp.tool()
def analyze_topic_relevance(
    topic: str,
    distance_threshold: float = 1.1,
    conferences: Optional[list[str]] = None,
    years: Optional[list[int]] = None,
    collection_name: Optional[str] = None,
) -> str:
    """
    Analyze the relevance of a topic by counting papers within a specified distance in embedding space.

    This tool measures topic relevance by finding papers semantically similar to the topic
    within a specified Euclidean distance threshold. It's useful for identifying how prevalent
    or relevant a research topic is at a conference.
    A conference must be specified.

    Parameters
    ----------
    topic : str
        The topic or research question to analyze (e.g., "Uncertainty quantification",
        "Graph neural networks", "Transformer architectures")
    distance_threshold : float, optional
        Maximum Euclidean distance in embedding space to consider papers relevant (default: 1.1).
        Lower values mean stricter matching. Typical range: 0.5-2.0 for normalized embeddings.
    conferences : list of str, optional
        Conference names to filter by (e.g., ["NeurIPS", "ICLR"]).
        Required – returns an error when not provided.
    years : list of int, optional
        Filter results to specific years (e.g., [2024, 2025])
    collection_name : str, optional
        Name of ChromaDB collection (uses config default if not provided)

    Returns
    -------
    str
        JSON string containing:
        - topic: The topic analyzed
        - distance_threshold: Distance threshold applied
        - total_papers: Number of papers found within distance
        - total_considered: Total number of filtered papers considered
        - conferences: Conferences represented (with counts)
        - years: Years represented (with counts)
        - sample_papers: Sample of closest papers with titles and distances
        - relevance_score: Percentage of filtered papers within distance (0-100)

    Examples
    --------
    Topic: "Uncertainty quantification"
    Result: 75 papers found within distance 1.1
    Interpretation: High relevance - this is a significant topic at the conference

    Query: "Quantum machine learning"
    Result: 3 papers found within distance 1.1
    Interpretation: Low relevance - emerging or niche topic
    """
    try:
        if not conferences:
            raise ToolError(
                "A conference must be specified for topic relevance analysis. "
                "Please provide conferences parameter."
            )

        config = shared_dependencies.get_config()
        collection_name = collection_name or config.collection_name

        with resources._get_mcp_resources(collection_name) as (em, db):
            em = resources._require_embeddings(em)

            # Find papers within distance
            logger.info(f"Analyzing relevance for topic: {topic}")
            logger.info(f"Distance threshold: {distance_threshold}")
            if conferences:
                logger.info(f"Filtering by conferences: {conferences}")
            if years:
                logger.info(f"Filtering by years: {years}")

            candidate_ids = db.resolve_paper_uids(conferences=conferences, years=years)
            if candidate_ids:
                query = QueryEmbedding(topic, em)
                matches = em.query_ids_within_distance(
                    query=query,
                    distance_threshold=distance_threshold,
                    ids=candidate_ids,
                )
                total_considered = len(candidate_ids)
            else:
                matches = []
                total_considered = 0

            total_papers = len(matches)

            # Count by conference/year using lightweight scopes for all matches.
            conference_counts: Counter[str] = Counter()
            year_counts: Counter[int] = Counter()
            matched_uids = [uid for uid, _ in matches]
            scopes = db.get_paper_scopes_by_uids(matched_uids) if matched_uids else {}
            for uid in matched_uids:
                scope = scopes.get(uid)
                if scope is None:
                    continue
                conference_name = scope.get("conference")
                paper_year = scope.get("year")
                if conference_name:
                    conference_counts[conference_name] += 1
                if paper_year is not None:
                    year_counts[int(paper_year)] += 1

            # Calculate relevance score (0-100 scale)
            # Ratio of papers within distance threshold to total filtered papers
            if total_considered > 0:
                relevance_score = (total_papers / total_considered) * 100
            else:
                relevance_score = 0

            # Hydrate only the top five closest matches.
            sample_papers = []
            for paper in db.get_result_details(matches[:5]):
                sample_papers.append(
                    {
                        "uid": paper.get("uid", ""),
                        "title": paper.get("title", ""),
                        "year": paper.get("year"),
                        "conference": paper.get("conference", ""),
                        "distance": paper.get("distance"),
                    }
                )

            # Build result
            result = {
                "topic": topic,
                "distance_threshold": distance_threshold,
                "filters": {
                    "conferences": conferences,
                    "years": years,
                },
                "total_papers": total_papers,
                "total_considered": total_considered,
                "relevance_score": round(relevance_score, 1),
                "conferences": dict(sorted(conference_counts.items(), key=lambda x: (-x[1], x[0]))),
                "years": dict(sorted(year_counts.items(), key=lambda x: x[0])),
                "sample_papers": sample_papers,
                "closest_distance": matches[0][1] if matches else None,
            }

            return json.dumps(result, indent=2)

    except ToolError:
        raise
    except Exception as e:
        logger.exception("Failed to analyze topic relevance: %s", e)
        raise ToolError.from_exception(e, "Topic relevance analysis failed") from e
