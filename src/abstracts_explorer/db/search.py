"""
Keyword and semantic search methods.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from abstracts_explorer.db.errors import DatabaseError
from abstracts_explorer.db.filters import PaperFilters, _filter_has_key
from abstracts_explorer.db.papers import PapersMixin

if TYPE_CHECKING:
    from abstracts_explorer.embeddings.query import QueryEmbedding

PaperMatch = tuple[str, float]

# Extra semantic matches hydrated per result limit so grouping duplicate
# presentations can still fill the requested number of papers.
RESULT_OVERFETCH = 1.5


@dataclass
class KeywordSearchOptions:
    """Options for :meth:`DatabaseManager.keyword_search`."""

    filters: PaperFilters = field(default_factory=PaperFilters)
    limit: int = 100


@dataclass
class DistanceSearchOptions:
    """Options for :meth:`DatabaseManager.find_paper_ids_within_distance`."""

    filters: PaperFilters = field(default_factory=PaperFilters)
    distance_threshold: float = 1.1
    limit: Optional[int] = None


@dataclass
class SearchOptions:
    """Options for :meth:`DatabaseManager.search`."""

    filters: PaperFilters = field(default_factory=PaperFilters)
    limit: int = 10
    use_embeddings: bool = False
    distance_threshold: float = 1.1
    embeddings_manager: Optional[Any] = None


_FILTER_FIELDS = (
    "conferences",
    "years",
    "sessions",
    "locations",
    "where_filters",
    "field_filters",
)


def _merge_filters(filters: Optional[PaperFilters], values: Dict[str, Any]) -> PaperFilters:
    """Merge legacy filter keyword arguments into a :class:`PaperFilters`."""
    base = filters or PaperFilters()
    merged = {name: getattr(base, name) for name in _FILTER_FIELDS}
    for name in _FILTER_FIELDS:
        if values.get(name) is not None:
            merged[name] = values[name]
    return PaperFilters(**merged)


def _coerce_keyword_options(
    options: Optional[KeywordSearchOptions | PaperFilters],
    values: Dict[str, Any],
) -> KeywordSearchOptions:
    if isinstance(options, PaperFilters):
        base = KeywordSearchOptions(filters=options)
    elif isinstance(options, KeywordSearchOptions):
        base = options
    elif options is None:
        base = KeywordSearchOptions()
    else:
        raise TypeError("options must be a KeywordSearchOptions or PaperFilters instance")
    limit = values.pop("limit", base.limit)
    unknown = set(values) - set(_FILTER_FIELDS)
    if unknown:
        raise TypeError(f"Unexpected keyword arguments: {', '.join(sorted(unknown))}")
    return replace(base, filters=_merge_filters(base.filters, values), limit=limit)


def _coerce_distance_options(
    options: Optional[DistanceSearchOptions | PaperFilters],
    values: Dict[str, Any],
) -> DistanceSearchOptions:
    if isinstance(options, PaperFilters):
        base = DistanceSearchOptions(filters=options)
    elif isinstance(options, DistanceSearchOptions):
        base = options
    elif options is None:
        base = DistanceSearchOptions()
    else:
        raise TypeError("options must be a DistanceSearchOptions or PaperFilters instance")
    limit = values.pop("limit", base.limit)
    distance_threshold = values.pop("distance_threshold", base.distance_threshold)
    unknown = set(values) - set(_FILTER_FIELDS)
    if unknown:
        raise TypeError(f"Unexpected keyword arguments: {', '.join(sorted(unknown))}")
    return replace(
        base,
        filters=_merge_filters(base.filters, values),
        limit=limit,
        distance_threshold=distance_threshold,
    )


def _coerce_search_options(
    options: Optional[SearchOptions | PaperFilters],
    values: Dict[str, Any],
) -> SearchOptions:
    if isinstance(options, PaperFilters):
        base = SearchOptions(filters=options)
    elif isinstance(options, SearchOptions):
        base = options
    elif options is None:
        base = SearchOptions()
    else:
        raise TypeError("options must be a SearchOptions or PaperFilters instance")
    limit = values.pop("limit", base.limit)
    use_embeddings = values.pop("use_embeddings", base.use_embeddings)
    distance_threshold = values.pop("distance_threshold", base.distance_threshold)
    embeddings_manager = values.pop("embeddings_manager", base.embeddings_manager)
    unknown = set(values) - set(_FILTER_FIELDS)
    if unknown:
        raise TypeError(f"Unexpected keyword arguments: {', '.join(sorted(unknown))}")
    return replace(
        base,
        filters=_merge_filters(base.filters, values),
        limit=limit,
        use_embeddings=use_embeddings,
        distance_threshold=distance_threshold,
        embeddings_manager=embeddings_manager,
    )


logger = logging.getLogger(__name__)


class SearchMixin(PapersMixin):
    """Keyword and semantic search methods."""

    def _resolve_filter_ids(
        self,
        *,
        conferences: Optional[List[str]] = None,
        years: Optional[List[int]] = None,
        sessions: Optional[List[str]] = None,
        locations: Optional[List[str]] = None,
        where_filters: Optional[Dict[str, Any]] = None,
        field_filters: Optional[Dict[str, str]] = None,
    ) -> Optional[List[str]]:
        """Return candidate UIDs, or None when no filters are present."""
        if not (conferences or years or sessions or locations or where_filters or field_filters):
            return None
        return self.resolve_paper_uids(
            conferences=conferences,
            years=years,
            sessions=sessions,
            locations=locations,
            where_filters=where_filters,
            field_filters=field_filters,
        )

    def keyword_search(
        self,
        keyword: Optional[str] = None,
        options: Optional[KeywordSearchOptions | PaperFilters] = None,
        **filter_kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """
        Search papers in the SQL database.

        This method handles database search requests with keyword,
        field-specific, session, year and conference filters.  It delegates
        the actual query to :meth:`find_papers`.

        Parameters
        ----------
        keyword : str, optional
            Keyword to search in title, abstract, or keywords fields.
        options : KeywordSearchOptions or PaperFilters, optional
            Typed search options.  Legacy filter keyword arguments are also
            accepted for convenience.

        Returns
        -------
        list of dict
            Matching papers as dictionaries.

        Raises
        ------
        DatabaseError
            If search fails.
        """
        opts = _coerce_keyword_options(options, dict(filter_kwargs))
        filters = opts.filters
        limit = opts.limit
        try:
            normalized_where = self._normalize_where_filters(filters.where_filters)
            filter_terms: List[Dict[str, Any]] = []

            if normalized_where:
                filter_terms.append(normalized_where)

            if keyword:
                filter_terms.append(
                    {
                        "$or": [
                            {"title": {"$contains": keyword}},
                            {"abstract": {"$contains": keyword}},
                            {"keywords": {"$contains": keyword}},
                        ]
                    }
                )

            if filters.conferences and not _filter_has_key(normalized_where, "conference"):
                filter_terms.append({"conference": {"$in": filters.conferences}})
            if filters.years and not _filter_has_key(normalized_where, "year"):
                filter_terms.append({"year": {"$in": filters.years}})
            if filters.sessions and not _filter_has_key(normalized_where, "session"):
                filter_terms.append({"session": {"$in": filters.sessions}})
            if filters.locations and not _filter_has_key(normalized_where, "location"):
                filter_terms.append({"location": {"$in": filters.locations}})
            if filters.field_filters:
                for field_name, value in filters.field_filters.items():
                    filter_terms.append({field_name: {"$contains": value}})

            if not filter_terms:
                combined_filters: Optional[Dict[str, Any]] = None
            elif len(filter_terms) == 1:
                combined_filters = filter_terms[0]
            else:
                combined_filters = {"$and": filter_terms}

            return self.find_papers(combined_filters, limit=limit)
        except DatabaseError:
            raise
        except Exception as e:
            raise self._db_error("Search failed", e)

    def find_paper_ids_within_distance(
        self,
        query: QueryEmbedding,
        options: Optional[DistanceSearchOptions | PaperFilters] = None,
        **filter_kwargs: Any,
    ) -> List[PaperMatch]:
        """
        Return ordered paper matches within a distance threshold.

        This method resolves structured filters to candidate paper UIDs and
        runs one Chroma distance query.  It returns ordered ``(paper_uid, distance)``
        pairs for all matches within the threshold, no full paper details.
        use :meth:`get_result_details` for that.

        Parameters
        ----------
        query : QueryEmbedding
            Query embedding object. Its vector is generated lazily once.
        options : DistanceSearchOptions or PaperFilters, optional
            Typed search options.  Legacy filter keyword arguments are also
            accepted for convenience.

        Returns
        -------
        list of tuple
            Ordered ``(paper_uid, distance)`` pairs within the threshold.
        """
        opts = _coerce_distance_options(options, dict(filter_kwargs))
        filters = opts.filters
        ids = self._resolve_filter_ids(**filters.as_kwargs())
        if ids is not None and not ids:
            return []

        return query.embeddings_manager.find_ids_within_distance(
            query=query,
            distance_threshold=opts.distance_threshold,
            ids=ids,
            limit=opts.limit,
        )

    def get_result_details(
        self,
        matches: Sequence[PaperMatch],
        result_slice: Optional[slice] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hydrate a slice of ordered semantic matches.

        The slice is applied before querying the SQL database, so only the
        selected paper UIDs are fetched. Distances and match order are
        preserved for the hydrated papers.

        Parameters
        ----------
        matches : sequence of tuple[str, float]
            Ordered ``(paper_uid, distance)`` pairs returned by
            :meth:`find_paper_ids_within_distance`.
        result_slice : slice, optional
            Slice of *matches* to hydrate. Use ``slice(0, limit)`` for the
            first page, ``slice(offset, offset + limit)`` for pagination, or
            ``None`` for all matches. Standard Python slice semantics apply,
            including negative indices and steps.

        Returns
        -------
        list of dict
            Hydrated paper dictionaries with ``distance`` and ``similarity``
            fields, preserving the selected match order. Returns an empty list
            when the slice selects no matches.

        Examples
        --------
        >>> matches = db.find_paper_ids_within_distance(query, threshold)
        >>> total_matches = len(matches)
        >>> first_page = db.get_result_details(matches, slice(0, 20))
        >>> second_page = db.get_result_details(matches, slice(20, 40))
        >>> all_results = db.get_result_details(matches)
        """
        selected = matches if result_slice is None else matches[result_slice]
        if not selected:
            return []

        ids = [uid for uid, _ in selected]
        distances = [distance for _, distance in selected]
        papers_by_uid = {paper["uid"]: paper for paper in self.get_papers_by_uids(ids)}
        papers: List[Dict[str, Any]] = []
        for uid, distance in zip(ids, distances):
            paper = papers_by_uid.get(uid)
            if paper is None:
                continue
            paper["distance"] = distance
            paper["similarity"] = max(0.0, 1.0 - float(distance))
            papers.append(paper)
        return papers

    @staticmethod
    def group_papers_by_content(papers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Collapse duplicate presentations of the same abstract.

        Rows that share a ``content_hash`` within the same conference and year
        (for example streamed orals or an oral and poster for the same paper)
        are merged into one result.  The merged result keeps the first row's
        fields and adds a ``locations`` list plus a ``presentations`` list
        describing each presentation.

        Parameters
        ----------
        papers : sequence of dict
            Paper dictionaries, typically from a search result.

        Returns
        -------
        list of dict
            Grouped paper dictionaries in first-seen order.
        """
        grouped: Dict[tuple, Dict[str, Any]] = {}
        order: List[tuple] = []
        for paper in papers:
            key = (
                paper.get("conference"),
                paper.get("year"),
                str(paper.get("content_hash") or paper.get("uid") or ""),
            )
            if key not in grouped:
                entry = dict(paper)
                entry["locations"] = []
                entry["presentations"] = []
                grouped[key] = entry
                order.append(key)
            entry = grouped[key]
            location = paper.get("location")
            if location and location not in entry["locations"]:
                entry["locations"].append(location)
            entry["presentations"].append(
                {
                    "uid": paper.get("uid"),
                    "session": paper.get("session"),
                    "room_name": paper.get("room_name"),
                    "poster_position": paper.get("poster_position"),
                    "location": location,
                }
            )
        return [grouped[key] for key in order]

    def search(
        self,
        query: str,
        options: Optional[SearchOptions | PaperFilters] = None,
        **option_kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """
        Perform a user-query search, optionally using semantic embeddings.

        This is the main search entry point for the web UI.  It parses
        ``field:"value"`` filters from *query* and combines the keyword or
        semantic search primitives.

        Parameters
        ----------
        query : str
            Search query text.  May include ``field:"value"`` filters.
        options : SearchOptions or PaperFilters, optional
            Typed search options.  Legacy option keyword arguments are also
            accepted for convenience.

        Returns
        -------
        list of dict
            Matching papers.  Semantic searches hydrate a small buffer of
            matches so grouping duplicate presentations can still fill up to
            ``limit`` results.

        Raises
        ------
        DatabaseError
            If the search fails.
        """
        from abstracts_explorer.embeddings import EmbeddingsManager

        opts = _coerce_search_options(options, dict(option_kwargs))
        field_filters, remaining_query = self.parse_field_filters(query)
        filters = PaperFilters(
            conferences=opts.filters.conferences,
            years=opts.filters.years,
            sessions=opts.filters.sessions,
            locations=opts.filters.locations,
            where_filters=opts.filters.where_filters,
            field_filters=field_filters or None,
        )
        limit = opts.limit

        if not opts.use_embeddings:
            papers = self.keyword_search(
                keyword=remaining_query if remaining_query else None,
                options=KeywordSearchOptions(filters=filters, limit=limit),
            )
            return self.group_papers_by_content(papers)

        if field_filters and not remaining_query:
            uids = self._resolve_filter_ids(**filters.as_kwargs()) or []
            papers = self.get_papers_by_uids(uids[:limit] if limit else uids)
            return self.group_papers_by_content(papers)

        if not field_filters:
            author_filters = replace(filters, field_filters={"authors": remaining_query})
            author_uids = self._resolve_filter_ids(**author_filters.as_kwargs()) or []
            if author_uids:
                return self.group_papers_by_content(self.get_papers_by_uids(author_uids[:limit]))

        owns_manager = opts.embeddings_manager is None
        em = opts.embeddings_manager or EmbeddingsManager()
        try:
            from abstracts_explorer.embeddings.query import QueryEmbedding

            query_embedding = QueryEmbedding(remaining_query, em)
            candidate_limit = math.ceil(limit * RESULT_OVERFETCH) if limit else limit
            matches = self.find_paper_ids_within_distance(
                query_embedding,
                options=DistanceSearchOptions(
                    filters=filters,
                    distance_threshold=opts.distance_threshold,
                    limit=candidate_limit,
                ),
            )
            grouped = self.group_papers_by_content(self.get_result_details(matches))
            return grouped[:limit] if limit else grouped
        finally:
            if owns_manager:
                em.close()
