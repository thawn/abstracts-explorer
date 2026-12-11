"""
Flask web application for Abstracts Explorer.

Provides a web interface for searching papers, chatting with RAG,
and exploring the abstracts database.
"""

import os
import secrets
import signal
import socket
import sys
import gzip
import logging
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, cast
from flask import (
    Flask,
    Response,
    render_template,
    request,
    jsonify,
    send_file,
    abort,
    session,
    stream_with_context,
)
from werkzeug.middleware.proxy_fix import ProxyFix

from abstracts_explorer.db import normalize_model_name
from abstracts_explorer.db.errors import DatabaseError
from abstracts_explorer.monitoring.service import persist_chat_turn
from abstracts_explorer.clustering import (
    DEFAULT_CLUSTERING_METHOD,
    DEFAULT_CLUSTERING_PARAMS,
    DEFAULT_LEVEL_SCALE,
    DEFAULT_N_COMPONENTS,
    DEFAULT_NR_LEVELS,
    DEFAULT_REDUCTION_METHOD,
    build_cluster_centers_from_points,
    derive_hierarchy_levels,
)
from abstracts_explorer.embeddings import QueryEmbedding
from abstracts_explorer.export import export_papers_to_zip
from abstracts_explorer.keywords import extract_top_keywords, top_keywords_from_papers
from abstracts_explorer.profiling import profile_span
from abstracts_explorer.web_ui import request_services as services
from abstracts_explorer.web_ui.api_utils import (
    ApiError,
    api_error_handler,
    coerce_bool,
    coerce_limit,
    coerce_number,
    coerce_paper_priorities,
    coerce_rating,
    coerce_str_list,
    coerce_text,
    coerce_year_list,
    error_response,
    get_conference_year_params,
    get_json_object,
    get_query_or_json_object,
    get_str_list_param,
)
from abstracts_explorer.web_ui.constants import (
    DEFAULT_SEARCH_DISTANCE_THRESHOLD,
    ERROR_INTERNAL,
    ERROR_METHOD_NOT_ALLOWED,
    ERROR_NOT_FOUND,
    ERROR_PAYLOAD_TOO_LARGE,
    ERROR_TOOL_ERROR,
    EXPORT_SORT_ORDERS,
    GZIP_MIN_BYTES,
    MAX_BATCH_PAPER_IDS,
    MAX_CHAT_CONTEXT_PAPERS,
    MAX_CHAT_MESSAGE_LENGTH,
    MAX_CLUSTER_RESULTS,
    MAX_CONFERENCE_LENGTH,
    MAX_DISTANCE,
    MAX_FILTER_ITEMS,
    MAX_LOCATION_LENGTH,
    MAX_PAPER_UID_LENGTH,
    MAX_QUERY_LENGTH,
    MAX_SEARCH_TERM_LENGTH,
    MAX_TRANSCRIPT_CHARS,
    MAX_TRANSCRIPT_MESSAGES,
    MAX_YEAR,
    METADATA_CACHE_PATHS,
    METADATA_CACHE_TTL_SECONDS,
    MIN_YEAR,
)
from abstracts_explorer.web_ui.rate_limit import enforce_client_rate_limit
from abstracts_explorer.web_ui.profiling import init_profiling
from abstracts_explorer.web_ui.warmup import warm_up

# Import version
try:
    from abstracts_explorer._version import __version__
except ImportError:
    # Fallback if _version.py doesn't exist (e.g., editable install without build)
    from abstracts_explorer import __version__

logger = logging.getLogger(__name__)


def _client_id() -> str:
    """Return a stable identifier for the current client."""
    return request.remote_addr or "unknown"


# Get the directory where this file is located
PACKAGE_DIR = Path(__file__).parent


def _load_secret_key(persist: bool = True) -> str:
    """
    Return a Flask secret key from the environment or data directory.

    When ``persist`` is false (for example during tests), an ephemeral key is
    returned without touching the filesystem or reading configuration.
    """
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    if not persist:
        return secrets.token_hex(32)
    try:
        data_dir = services.get_config().data_dir
    except Exception:
        data_dir = None
    if not isinstance(data_dir, (str, os.PathLike)):
        return secrets.token_hex(32)
    key_path = Path(data_dir) / ".flask_secret"
    try:
        if key_path.exists():
            existing = key_path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        generated = secrets.token_hex(32)
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(generated, encoding="utf-8")
        key_path.chmod(0o600)
        return generated
    except OSError:
        logger.warning("Could not persist a Flask secret key; using an ephemeral key", exc_info=True)
        return secrets.token_hex(32)


# Initialize Flask app with correct template/static folders
app = Flask(__name__, template_folder=str(PACKAGE_DIR / "templates"), static_folder=str(PACKAGE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_CONTENT_LENGTH", 2 * 1024 * 1024))


# Apply ProxyFix so Flask correctly interprets X-Forwarded-* headers set by a
# reverse proxy (e.g. nginx).  The hop counts are read from environment variables
# (PROXY_X_FOR, PROXY_X_PROTO, PROXY_X_HOST, PROXY_X_PREFIX) so the number of
# trusted proxy layers can be tuned in docker-compose.yml or the .env file
# without rebuilding the image.  The defaults (0) trust no forwarded headers;
# deployments behind a proxy must set the hop counts explicitly.  Set any value
# to 0 to disable that header entirely.  When the app is run directly (no
# proxy), no X-Forwarded-* headers are present so ProxyFix is a no-op.
def _configure_proxy_fix(config) -> None:
    """Apply ProxyFix once using the current configuration."""
    if app.config.get("_PROXY_FIX_CONFIGURED"):
        return
    app.wsgi_app = ProxyFix(  # type: ignore[assignment]
        app.wsgi_app,
        x_for=config.proxy_x_for,
        x_proto=config.proxy_x_proto,
        x_host=config.proxy_x_host,
        x_prefix=config.proxy_x_prefix,
    )
    app.config["_PROXY_FIX_CONFIGURED"] = True


def _ensure_secret_key(persist: bool = False) -> None:
    """Generate the Flask secret key lazily (never at import time)."""
    if not app.secret_key:
        app.secret_key = _load_secret_key(persist=persist)


@app.before_request
def _ensure_runtime_secret() -> None:
    """Ensure a session secret exists before any route handles a request."""
    _ensure_secret_key()


app.teardown_appcontext(services.teardown_db)


def _allowed_cors_origins() -> list[str]:
    """Return the configured CORS origins, read at request time."""
    return [origin.strip() for origin in os.environ.get("CORS_ORIGINS", "").split(",") if origin.strip()]


@app.before_request
def _handle_api_preflight():
    """Answer CORS preflight requests for API routes."""
    if request.method == "OPTIONS" and request.path.startswith("/api/"):
        return app.make_default_options_response()
    return None


def _is_json_response(response: Response) -> bool:
    """Return whether the response is JSON."""
    return response.mimetype == "application/json"


def _apply_cache_policy(response: Response) -> Response:
    """Apply per-route ``Cache-Control`` and conditional-request handling."""
    is_metadata_get = (
        request.method == "GET"
        and request.path in METADATA_CACHE_PATHS
        and response.status_code == 200
        and _is_json_response(response)
    )
    if not is_metadata_get:
        response.headers["Cache-Control"] = "no-store"
        return response

    response.headers["Cache-Control"] = f"public, max-age={METADATA_CACHE_TTL_SECONDS}"
    response.add_etag()
    return cast(Response, response.make_conditional(request))


def _sse_event(event: str, data: dict) -> str:
    """Format one server-sent event frame."""
    payload = json.dumps(data, default=str, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _maybe_gzip_json(response: Response) -> Response:
    """Gzip large JSON API responses when the client accepts it."""
    if response.status_code != 200 or not _is_json_response(response):
        return response
    if response.headers.get("Content-Encoding"):
        return response
    data = response.get_data()
    if len(data) < GZIP_MIN_BYTES:
        return response

    response.vary.add("Accept-Encoding")
    if not request.accept_encodings["gzip"]:
        return response

    compressed = gzip.compress(data, compresslevel=6)
    response.set_data(compressed)
    response.headers["Content-Encoding"] = "gzip"
    response.headers["Content-Length"] = str(len(compressed))
    return response


@app.after_request
def _apply_api_headers(response):
    """Apply per-route caching, compression, and opt-in CORS headers."""
    if not request.path.startswith("/api/"):
        return response

    # Compress before adding the ETag so the validator describes the actual
    # (possibly gzip-encoded) representation; otherwise a conditional request
    # could match an ETag computed for a different content encoding.
    response = _maybe_gzip_json(response)
    response = _apply_cache_policy(response)

    origins = _allowed_cors_origins()
    if origins:
        origin = request.headers.get("Origin")
        if "*" in origins:
            response.headers["Access-Control-Allow-Origin"] = "*"
        elif origin and origin in origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.vary.add("Origin")
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


@app.route("/")
def index():
    """
    Render the main page.

    Returns
    -------
    str
        Rendered HTML template
    """
    config = services.get_config()
    llm_backend = services.get_llm_backend_info(config.llm_backend_url)
    return render_template(
        "index.html",
        version=__version__,
        read_only=config.read_only,
        imprint_link=config.imprint_link,
        url_conference=None,
        url_conference_error=None,
        llm_backend=llm_backend,
    )


@app.route("/<conference_name>")
def conference_index(conference_name):
    """
    Render the main page with a specific conference pre-selected.

    Resolves the conference name case-insensitively against known
    conferences from plugins and the database. Unknown paths and
    conferences without downloaded data return 404 while still rendering
    the helpful error banner.

    Paths starting with a dot (e.g. ``.well-known``) are excluded so
    that ACME challenges and other hidden-path conventions are not
    intercepted.

    Parameters
    ----------
    conference_name : str
        Conference name from the URL path (case-insensitive).

    Returns
    -------
    tuple
        Rendered HTML template and HTTP status code
    """
    # Don't intercept hidden paths (e.g. .well-known used by Let's Encrypt)
    if conference_name.startswith("."):
        abort(404)

    config = services.get_config()
    llm_backend = services.get_llm_backend_info(config.llm_backend_url)
    try:
        database = services.get_database()
        result = database.resolve_conference_for_url(conference_name)
    except DatabaseError as exc:
        logger.error("Database error in conference URL route: %s", exc, exc_info=True)
        return (
            render_template(
                "index.html",
                version=__version__,
                read_only=config.read_only,
                imprint_link=config.imprint_link,
                url_conference=None,
                url_conference_error={"message": "Conference data is temporarily unavailable."},
                llm_backend=llm_backend,
            ),
            503,
        )
    except Exception as exc:
        logger.error("Error in conference URL route: %s", exc, exc_info=True)
        return (
            render_template(
                "index.html",
                version=__version__,
                read_only=config.read_only,
                imprint_link=config.imprint_link,
                url_conference=None,
                url_conference_error={"message": "Unable to load conference information."},
                llm_backend=llm_backend,
            ),
            500,
        )

    status = 200 if result.get("reason") == "found" else 404
    return (
        render_template(
            "index.html",
            version=__version__,
            read_only=config.read_only,
            imprint_link=config.imprint_link,
            url_conference=result["conference"],
            url_conference_error=result["error"],
            llm_backend=llm_backend,
        ),
        status,
    )


@app.route("/health")
def health():
    """
    Health check endpoint for container orchestration.

    Returns
    -------
    tuple
        JSON response with status and HTTP status code
    """
    try:
        # Cheap connectivity check; do not count papers on every probe.
        db = services.get_database()
        db.ping()
        return jsonify({"status": "healthy", "service": "abstracts-explorer"}), 200
    except Exception as e:
        # Log the actual error for debugging
        logger.error(f"Health check failed: {e}", exc_info=True)
        # Return generic message for security
        return jsonify({"status": "unhealthy", "error": "Service unavailable"}), 503


def _filter_cluster_results_by_locations(cached: dict, locations: List[str]) -> dict:
    """
    Return a filtered copy of cached clustering points for selected locations.

    Recomputes cluster statistics and centers for the visible subset. Cluster
    labels and hierarchy are kept because they describe the full clustering.
    The input ``cached`` mapping is never mutated.
    """
    selected = set(locations)
    points = []
    for point in cached.get("points", []):
        point_locations = point.get("locations")
        if not point_locations:
            single = point.get("location")
            point_locations = [single] if single else []
        if selected & set(point_locations):
            points.append(point)

    counts: dict = {}
    for point in points:
        cluster_id = point.get("cluster")
        if cluster_id is None:
            continue
        counts[cluster_id] = counts.get(cluster_id, 0) + 1

    cluster_sizes: dict = {}
    for key, value in counts.items():
        try:
            cluster_id = int(key)
        except (TypeError, ValueError):
            logger.warning("Ignoring malformed cluster id %r in cached clustering data", key)
            continue
        if cluster_id >= 0:
            cluster_sizes[cluster_id] = int(value)
    n_noise = sum(1 for point in points if point.get("cluster") == -1)
    statistics = dict(cached.get("statistics") or {})
    statistics.update(
        {
            "cluster_sizes": cluster_sizes,
            "n_clusters": len(cluster_sizes),
            "n_noise": n_noise,
            "total_papers": len(points),
        }
    )

    filtered = dict(cached)
    filtered["points"] = points
    filtered["statistics"] = statistics
    filtered["cluster_centers"] = build_cluster_centers_from_points(points)
    return filtered


@app.route("/api/stats")
@api_error_handler
def stats():
    """
    Get database statistics, optionally filtered by year and conference.

    Query parameters:
    - year: int (optional) - Filter by specific year
    - conference: str (optional) - Filter by specific conference

    Returns
    -------
    dict
        Statistics including paper count, year, and conference
    """
    conference, year = get_conference_year_params(request)
    locations = get_str_list_param(
        request,
        "locations",
        max_items=MAX_FILTER_ITEMS,
        max_item_length=MAX_LOCATION_LENGTH,
    )

    database = services.get_database()
    stats_data = database.get_stats(
        year=year,
        conference=conference,
        locations=locations or None,
    )

    return jsonify(stats_data)


@app.route("/api/embedding-model-check")
@api_error_handler
def check_embedding_model():
    """
    Check if the embedding model in the configuration matches the one in the database.

    Returns
    -------
    dict
        - compatible: bool - True if models match or no model is stored
        - stored_model: str or None - Model stored in database
        - current_model: str - Current model from configuration
        - warning: str or None - Warning message if incompatible
    """
    config = services.get_config()
    database = services.get_database()

    # Get the stored embedding model from the database
    stored_model = database.get_embedding_model()
    current_model = config.embedding_model

    # Check compatibility
    if stored_model is None:
        # No model stored yet, considered compatible
        compatible = True
        warning = None
    elif normalize_model_name(stored_model) == normalize_model_name(current_model):
        # Models match (ignoring alias- prefixes)
        compatible = True
        warning = None
    else:
        # Models differ
        compatible = False
        warning = (
            f"Embedding model mismatch detected! The embeddings were created with '{stored_model}' "
            f"but the current configuration uses '{current_model}'. Embeddings from different models "
            f"are incompatible. Please recreate the embeddings using: "
            f"abstracts-explorer embeddings create --force"
        )

    return jsonify(
        {
            "compatible": compatible,
            "stored_model": stored_model,
            "current_model": current_model,
            "warning": warning,
        }
    )


@app.route("/api/filters")
@api_error_handler
def get_sessions():
    """
    Get available session filter options for a conference/year/location.

    Query parameters:
    - year: int (optional) - Filter by specific year
    - conference: str (optional) - Filter by specific conference
    - locations: repeatable str (optional) - Filter by presentation location(s)

    Returns
    -------
    dict
        Dictionary with a ``sessions`` list filtered by the request.
    """
    conference, year = get_conference_year_params(request)
    locations = get_str_list_param(
        request,
        "locations",
        max_items=MAX_FILTER_ITEMS,
        max_item_length=MAX_LOCATION_LENGTH,
    )
    location = locations[0] if len(locations) == 1 else None

    database = services.get_database()
    sessions = database.get_sessions(conference=conference, year=year, location=location)
    return jsonify({"sessions": sessions})


@app.route("/api/available-filters")
@api_error_handler
def get_available_filters() -> Response:
    """
    Get available conferences and years from the database.

    Returns conferences and years that actually have data in the database,
    along with sensible defaults.

    Returns
    -------
    dict
        Dictionary with:
        - conferences: list of conference names available in the DB
        - years: list of all unique years in the DB (descending)
        - conference_years: dict mapping conference names to years with data in the DB
        - default_conference: conference to pre-select (guaranteed to have DB data, if any exists)
        - default_year: year to pre-select (guaranteed to have DB data for the default conference)
    """
    config = services.get_config()
    database = services.get_database()

    db_conference_years = database.get_conference_years_from_db()
    conference_year_locations = database.get_conference_year_locations()

    conferences = sorted(db_conference_years.keys())
    all_years: set[int] = set()
    for years in db_conference_years.values():
        all_years.update(years)
    years_sorted = sorted(all_years, reverse=True)

    configured_conf = config.default_conference or ""
    configured_year = config.default_year if config.default_year else None
    default_result = database.confirm_default_conference_year_exists(configured_conf, configured_year)

    return jsonify(
        {
            "conferences": conferences,
            "years": years_sorted,
            "conference_years": db_conference_years,
            "conference_year_locations": conference_year_locations,
            "default_conference": default_result["conference"],
            "default_year": default_result["year"],
            "default_conference_error": default_result["error"],
            "default_distance_threshold": DEFAULT_SEARCH_DISTANCE_THRESHOLD,
        }
    )


@app.route("/api/search", methods=["POST"])
@api_error_handler
def search():
    """
    Search for papers.

    Expected JSON body:
    - query: str - Search query
    - use_embeddings: bool - Use semantic search
    - limit: int - Maximum results (default: 10)
    - sessions: list[str] - Filter by sessions (optional)
    - years: list[int] - Filter by years (optional)
    - conferences: list[str] - Filter by conferences (optional)

    Returns
    -------
    dict
        Search results with papers
    """
    data = get_json_object()
    query = coerce_text(data.get("query"), "query", MAX_QUERY_LENGTH)
    use_embeddings = coerce_bool(data.get("use_embeddings"), "use_embeddings")
    limit = coerce_limit(data.get("limit", 10))
    sessions = coerce_str_list(data.get("sessions", []), "sessions", max_items=MAX_FILTER_ITEMS)
    years = coerce_year_list(data.get("years", []), "years", max_items=MAX_FILTER_ITEMS)
    conferences = coerce_str_list(data.get("conferences", []), "conferences", max_items=MAX_FILTER_ITEMS)
    locations = coerce_str_list(
        data.get("locations", []),
        "locations",
        max_items=MAX_FILTER_ITEMS,
        max_item_length=MAX_LOCATION_LENGTH,
    )
    distance_threshold = coerce_number(
        data.get("distance_threshold"),
        "distance_threshold",
        default=DEFAULT_SEARCH_DISTANCE_THRESHOLD,
        minimum=0.0,
        maximum=MAX_DISTANCE,
    )

    if not query.strip():
        raise ApiError("Query is required", 400)

    if use_embeddings:
        enforce_client_rate_limit(_client_id())

    database = services.get_database()
    embeddings_manager = services.get_embeddings_manager() if use_embeddings else None
    papers = database.search(
        query=query,
        limit=limit,
        sessions=sessions,
        years=years,
        conferences=conferences,
        locations=locations,
        use_embeddings=use_embeddings,
        distance_threshold=distance_threshold,
        embeddings_manager=embeddings_manager,
    )

    related_topics = top_keywords_from_papers(papers)
    if not related_topics:
        related_topics = extract_top_keywords(papers)

    response_data = {
        "papers": papers,
        "count": len(papers),
        "query": query,
        "use_embeddings": use_embeddings,
        "related_topics": related_topics,
    }

    return jsonify(response_data)


@app.route("/api/paper/<string:paper_uid>")
@api_error_handler
def get_paper(paper_uid):
    """
    Get a specific paper by UID.

    Parameters
    ----------
    paper_uid : str
        Paper UID (unique identifier string)

    Returns
    -------
    dict
        Paper details including authors
    """
    paper_uid = coerce_text(paper_uid, "paper_uid", MAX_PAPER_UID_LENGTH)
    database = services.get_database()
    paper = database.get_paper_by_uid(paper_uid)
    if paper is None:
        raise ApiError(f"Paper with uid={paper_uid} not found", 404)
    return jsonify(paper)


@app.route("/api/papers/batch", methods=["POST"])
@api_error_handler
def get_papers_batch():
    """
    Get multiple papers by their UIDs.

    Parameters
    ----------
    paper_ids : list of str
        List of paper UIDs to fetch (note: parameter name kept for compatibility)

    Returns
    -------
    dict
        Dictionary with 'papers' key containing list of paper details
    """
    data = get_json_object()
    paper_ids = coerce_str_list(
        data.get("paper_ids"),
        "paper_ids",
        max_items=MAX_BATCH_PAPER_IDS,
        max_item_length=MAX_PAPER_UID_LENGTH,
    )

    if not paper_ids:
        raise ApiError("No paper IDs provided", 400)

    enforce_client_rate_limit(_client_id())
    database = services.get_database()
    papers = database.get_papers_by_uids(paper_ids)

    return jsonify({"papers": papers})


_MONITORING_CONSENT_KEY = "monitoring_consent"
_MONITORING_CONVERSATION_KEY = "monitoring_conversation_id"
_MONITORING_CONVERSATIONS_KEY = "monitoring_conversation_ids"
_MAX_TRACKED_CONVERSATIONS = 50


def _monitoring_enabled(config) -> bool:
    """Return whether monitoring capture can run (enabled and writable)."""
    return bool(getattr(config, "monitoring_collection_enabled", False)) and not bool(
        getattr(config, "read_only", False)
    )


def _monitoring_consent_granted(config) -> bool:
    """Return ``True`` when this session has valid monitoring consent."""
    consent = session.get(_MONITORING_CONSENT_KEY)
    if not isinstance(consent, dict):
        return False
    return bool(consent.get("granted")) and consent.get("version") == config.monitoring_consent_version


def _current_monitoring_conversation_id() -> str:
    """Return (and create) the current monitoring conversation UUID."""
    conversation_id = session.get(_MONITORING_CONVERSATION_KEY)
    if not isinstance(conversation_id, str) or not conversation_id:
        conversation_id = str(uuid.uuid4())
        session[_MONITORING_CONVERSATION_KEY] = conversation_id
        _track_monitoring_conversation(conversation_id)
    return conversation_id


def _track_monitoring_conversation(conversation_id: str) -> None:
    """Remember a conversation UUID so the user can request erasure later."""
    tracked = session.get(_MONITORING_CONVERSATIONS_KEY)
    if not isinstance(tracked, list):
        tracked = []
    if conversation_id not in tracked:
        tracked.append(conversation_id)
        session[_MONITORING_CONVERSATIONS_KEY] = tracked[-_MAX_TRACKED_CONVERSATIONS:]


def _rotate_monitoring_conversation() -> None:
    """Start a fresh conversation on chat reset."""
    session.pop(_MONITORING_CONVERSATION_KEY, None)


def _persist_monitoring_turn(config, database, message: str, event: dict) -> None:
    """Persist a completed turn when consent is granted; annotate the event."""
    if not _monitoring_enabled(config) or not _monitoring_consent_granted(config):
        return
    conversation_id = _current_monitoring_conversation_id()
    _track_monitoring_conversation(conversation_id)
    guard = (event.get("metadata") or {}).get("guard")
    try:
        turn_index = persist_chat_turn(
            database,
            conversation_id=conversation_id,
            user_message=message,
            assistant_message=str(event.get("response", "")),
            guard=guard,
            guard_model=config.guard_model,
            consent_version=config.monitoring_consent_version,
            source="web",
            chat_model=config.chat_model,
            config=config,
        )
    except Exception:
        logger.exception("Failed to persist monitoring chat turn")
        return
    event["conversation_id"] = conversation_id
    event["turn_index"] = turn_index
    event["monitoring"] = {"conversation_id": conversation_id, "turn_index": turn_index}


@app.route("/api/chat", methods=["POST"])
@api_error_handler
def chat():
    """
    Chat with RAG system.

    Expected JSON body:
    - message: str - User message
    - n_papers: int (optional) - Number of papers for context
    - reset: bool (optional) - Reset conversation
    - sessions: list (optional) - Filter by sessions
    - years: list (optional) - Filter by years
    - conferences: list (optional) - Filter by conferences
    - paper_priorities: dict (optional) - Interesting-paper ratings from the web UI

    Returns
    -------
    Response
        Server-sent event stream. Events are ``start``, ``tool``, ``token``,
        ``final``, and ``error``.
    """
    config = services.get_config()  # Get config lazily
    data = get_json_object()
    message = coerce_text(data.get("message"), "message", MAX_CHAT_MESSAGE_LENGTH)
    n_papers = coerce_limit(
        data.get("n_papers", config.max_context_papers),
        default=config.max_context_papers,
        maximum=MAX_CHAT_CONTEXT_PAPERS,
    )
    reset = coerce_bool(data.get("reset"), "reset")
    paper_priorities = coerce_paper_priorities(data.get("paper_priorities"), "paper_priorities")

    # Get filters
    sessions = coerce_str_list(data.get("sessions", []), "sessions", max_items=MAX_FILTER_ITEMS)
    years = coerce_year_list(data.get("years", []), "years", max_items=MAX_FILTER_ITEMS)
    conferences = coerce_str_list(data.get("conferences", []), "conferences", max_items=MAX_FILTER_ITEMS)

    if not message.strip():
        raise ApiError("Message is required", 400)

    enforce_client_rate_limit(_client_id())

    services.init_chat_session(reset=reset)
    if _monitoring_enabled(config) and _monitoring_consent_granted(config):
        _current_monitoring_conversation_id()

    def generate():
        try:
            database = services.get_database()
            available_conferences = database.get_conferences()
            with services.chat_session(reset=reset) as rag:
                yield _sse_event("start", {"message": message})
                for event in rag.query_stream(
                    message,
                    limit=n_papers,
                    conferences=conferences if conferences else None,
                    years=years if years else None,
                    sessions=sessions if sessions else None,
                    available_conferences=available_conferences,
                    paper_priorities=paper_priorities,
                ):
                    event_name = event.pop("event", "message")
                    if event_name == "final":
                        event.setdefault("message", message)
                        _persist_monitoring_turn(config, database, message, event)
                    elif event_name == "error":
                        if event.get("code") != "response_too_long":
                            event["message"] = "The chat request could not be completed. Please try again."
                    yield _sse_event(event_name, event)
        except Exception:
            logger.exception("Streaming chat failed")
            yield _sse_event("error", {"message": "The chat request could not be completed. Please try again."})

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/chat/reset", methods=["POST"])
@api_error_handler
def reset_chat():
    """
    Reset the chat conversation.

    Returns
    -------
    dict
        Success message
    """
    services.reset_chat_history()
    _rotate_monitoring_conversation()
    return jsonify({"success": True, "message": "Conversation reset"})


@app.route("/api/clusters", methods=["GET", "POST"])
@api_error_handler
def get_cached_clusters():
    """
    Return pre-computed clustering results from the database cache.

    This is a read-only endpoint despite accepting an optional POST body; both
    ``GET`` query parameters and ``POST`` JSON payloads are supported.

    Clustering always uses BERTopic with Agglomerative clustering
    (distance_threshold=0.5, linkage=ward) on 5-D UMAP embeddings and
    2-D UMAP visualization.  Results must be populated via the CLI
    ``clustering cache populate`` command.

    Request parameters
    ------------------
    conferences : list[str] (optional)
        Filter by conferences.
    years : list[int] (optional)
        Filter by years.
    locations : list[str] (optional)
        Filter by presentation locations.
    hierarchy_levels : int (optional)
        Number of derived hierarchy levels.
    hierarchy_level_scale : str (optional)
        ``"linear"`` or ``"log"``.

    Returns
    -------
    dict
        Clustering results with points, statistics, hierarchy levels derived
        from the cached tree, and metadata
    """
    data = get_query_or_json_object(list_keys={"conferences", "years", "locations"})

    conferences = coerce_str_list(data.get("conferences"), "conferences", max_items=MAX_FILTER_ITEMS) or None
    years = coerce_year_list(data.get("years"), "years", max_items=MAX_FILTER_ITEMS) or None
    locations = (
        coerce_str_list(
            data.get("locations"),
            "locations",
            max_items=MAX_FILTER_ITEMS,
            max_item_length=MAX_LOCATION_LENGTH,
        )
        or None
    )
    hierarchy_levels = coerce_limit(
        data.get("hierarchy_levels"),
        default=DEFAULT_NR_LEVELS,
        minimum=1,
        maximum=100,
    )
    level_scale = (
        coerce_text(
            data.get("hierarchy_level_scale"),
            "hierarchy_level_scale",
            max_length=32,
            default=DEFAULT_LEVEL_SCALE,
        ).strip()
        or DEFAULT_LEVEL_SCALE
    )
    if level_scale not in ("linear", "lin", "log", "logarithmic"):
        raise ApiError("hierarchy_level_scale must be 'linear' or 'log'", 400)

    enforce_client_rate_limit(_client_id())

    # Get config and database
    config = services.get_config()
    database = services.get_database()

    # Get current embedding model
    current_model = config.embedding_model

    # Fixed clustering parameters (only true clustering params, not conference/year)
    clustering_params = dict(DEFAULT_CLUSTERING_PARAMS)

    # Determine single conference/year for cache lookup
    cache_conference = conferences[0] if conferences and len(conferences) == 1 else None
    cache_year = years[0] if years and len(years) == 1 else None

    # Look up pre-computed results from the cache
    cached = database.get_clustering_cache(
        embedding_model=current_model,
        reduction_method=DEFAULT_REDUCTION_METHOD,
        n_components=DEFAULT_N_COMPONENTS,
        clustering_method=DEFAULT_CLUSTERING_METHOD,
        n_clusters=None,
        clustering_params=clustering_params if clustering_params else None,
        conference=cache_conference,
        year=cache_year,
        collection_name=config.collection_name,
    )

    if cached:
        hierarchy = cached.get("hierarchy") or {}
        if "tree" not in hierarchy:
            raise ApiError(
                "Cached clustering data is outdated. Regenerate it with "
                "'abstracts-explorer clustering cache populate --force'.",
                409,
            )
        if not locations:
            tree = hierarchy.get("tree") or []
            centers = cached.get("cluster_centers")
            has_centers = isinstance(centers, dict) and bool(tree) and all(node.get("center") for node in tree)
            if not has_centers:
                raise ApiError(
                    "Cached clustering data is missing precomputed centers. "
                    "Run 'python scripts/backfill_cluster_centers_median.py'.",
                    409,
                )
        if locations:
            cached = _filter_cluster_results_by_locations(cached, locations)
        cached["hierarchy"] = derive_hierarchy_levels(
            cached,
            nr_levels=hierarchy_levels,
            level_scale=level_scale,
            recompute_centers=bool(locations),
        )
        return jsonify(cached)

    raise ApiError(
        "No pre-computed clustering data available for this conference/year combination. "
        "Run 'abstracts-explorer clustering cache populate' to generate clustering data.",
        404,
    )


@app.route("/api/clusters/search", methods=["POST"])
@api_error_handler
def search_custom_cluster():
    """
    Find papers within a specified distance from a custom search query.

    This endpoint treats the search query as a clustering center and returns
    papers within the specified Euclidean distance radius in embedding space.

    Request Body
    ------------
    {
        "query": str (required) - The search query text
        "distance": float (optional, default: 1.2) - Euclidean distance radius
        "conference": str (optional) - Single conference, defaults to config
        "year": int (optional) - Single year, defaults to config
        "locations": list[str] (optional) - Filter by presentation locations
    }

    Returns
    -------
    dict
        {
            "query": str - The search query
            "distance": float - The distance threshold used
            "papers": list[dict] - Papers within the distance radius as {uid, distance}
            "count": int - Number of papers found
        }
    """
    data = get_json_object()

    if not data.get("query"):
        raise ApiError("Missing required field: query", 400)

    query = coerce_text(data["query"], "query", MAX_QUERY_LENGTH)
    if not query.strip():
        raise ApiError("Missing required field: query", 400)
    distance_threshold = coerce_number(
        data.get("distance"),
        "distance",
        default=DEFAULT_SEARCH_DISTANCE_THRESHOLD,
        minimum=0.0,
        maximum=MAX_DISTANCE,
    )
    conference_value = coerce_text(data.get("conference"), "conference", max_length=MAX_CONFERENCE_LENGTH).strip()
    year_value = data.get("year")
    locations = (
        coerce_str_list(
            data.get("locations"),
            "locations",
            max_items=MAX_FILTER_ITEMS,
            max_item_length=MAX_LOCATION_LENGTH,
        )
        or None
    )

    config = services.get_config()
    conference = conference_value or (config.default_conference or "").strip() or None
    if year_value in (None, ""):
        year = config.default_year or None
    else:
        try:
            year = int(year_value)
        except (TypeError, ValueError) as exc:
            raise ApiError("year must be an integer", 400) from exc
        if year < MIN_YEAR or year > MAX_YEAR:
            raise ApiError(f"year must be between {MIN_YEAR} and {MAX_YEAR}", 400)
    if not conference:
        raise ApiError("A single conference is required", 400)
    if not year:
        raise ApiError("A single year is required", 400)

    # Get embeddings manager and database
    enforce_client_rate_limit(_client_id())
    em = services.get_embeddings_manager()
    database = services.get_database()

    query_embedding = QueryEmbedding(query, em)
    matches = database.find_paper_ids_within_distance(
        query_embedding,
        distance_threshold=distance_threshold,
        conferences=[conference],
        years=[year],
        locations=locations,
        limit=MAX_CLUSTER_RESULTS,
    )
    papers = [{"uid": uid, "distance": distance} for uid, distance in matches]
    return jsonify(
        {
            "query": query,
            "distance": distance_threshold,
            "papers": papers,
            "count": len(papers),
        }
    )


@app.route("/api/topic-evolution", methods=["POST"])
@api_error_handler(error_message="Could not compute topic evolution. Please try again.")
def topic_evolution():
    """
    Get topic evolution data for a given topic across years.

    Uses the MCP ``get_topic_evolution`` tool to compute how many papers
    match a topic query per year for the requested conference(s).

    Request Body
    ------------
    {
        "topic_keywords": str (required) - Topic keywords to search for
        "conferences": list[str] (optional) - Conference names
        "distance_threshold": float (optional, default: 1.2) - Distance threshold
    }

    Returns
    -------
    dict
        Topic evolution data with per-conference year_counts and year_relative
    """
    data = get_json_object()

    if not data.get("topic_keywords"):
        raise ApiError("Missing required field: topic_keywords", 400)

    topic_keywords = coerce_text(data["topic_keywords"], "topic_keywords", MAX_QUERY_LENGTH)
    if not topic_keywords.strip():
        raise ApiError("Missing required field: topic_keywords", 400)
    conferences = coerce_str_list(data.get("conferences"), "conferences", max_items=MAX_FILTER_ITEMS) or None
    distance_threshold = coerce_number(
        data.get("distance_threshold"),
        "distance_threshold",
        default=DEFAULT_SEARCH_DISTANCE_THRESHOLD,
        minimum=0.0,
        maximum=MAX_DISTANCE,
    )

    from abstracts_explorer.mcp.errors import ToolError
    from abstracts_explorer.mcp import get_topic_evolution as mcp_get_topic_evolution

    enforce_client_rate_limit(_client_id())
    try:
        with profile_span("mcp.get_topic_evolution", "tool", conferences=conferences):
            result_json = mcp_get_topic_evolution(
                topic_keywords=topic_keywords,
                conferences=conferences,
                distance_threshold=distance_threshold,
            )
    except ToolError as exc:
        return error_response(str(exc), 502, ERROR_TOOL_ERROR)

    result = json.loads(result_json)
    return jsonify(result)


@app.route("/api/papers-per-year")
@api_error_handler(error_message="Could not load paper counts. Please try again.")
def papers_per_year():
    """
    Get paper counts per year for a conference.

    Query Parameters
    ----------------
    conference : str (optional)
        Conference name to filter by

    Returns
    -------
    dict
        Dictionary with year_counts mapping year to paper count
    """
    conference = coerce_text(request.args.get("conference"), "conference", MAX_CONFERENCE_LENGTH).strip() or None
    database = services.get_database()

    counts = database.get_year_counts(conference=conference)
    year_counts = {year: values["total_papers"] for year, values in sorted(counts.items())}

    return jsonify({"year_counts": year_counts, "conference": conference})


@app.route("/api/export/interesting-papers", methods=["POST"])
@api_error_handler
def export_interesting_papers():
    """
    Export interesting papers to a zip file with folder structure.

    Parameters
    ----------
    paper_ids : list of int
        List of paper IDs to export
    priorities : dict
        Dictionary mapping paper IDs to dicts with ``priority`` and
        ``searchTerm`` fields
    search_query : str, optional
        Search query context

    Returns
    -------
    file
        Zip file containing folder structure with README.md and search term markdown files
    """
    data = get_json_object()
    paper_ids = coerce_str_list(
        data.get("paper_ids"),
        "paper_ids",
        max_items=MAX_BATCH_PAPER_IDS,
        max_item_length=MAX_PAPER_UID_LENGTH,
    )
    priorities = coerce_paper_priorities(data.get("priorities"), "priorities")
    sort_order = coerce_text(data.get("sort_order"), "sort_order", 50, default="search-rating-poster")
    if sort_order not in EXPORT_SORT_ORDERS:
        raise ApiError("Invalid sort_order", 400)

    if not paper_ids:
        raise ApiError("No paper IDs provided", 400)

    enforce_client_rate_limit(_client_id())

    # Fetch papers from database in one batch to avoid an N+1 query.
    database = services.get_database()
    requested_uids = paper_ids
    fetched_papers = database.get_papers_by_uids(requested_uids)
    fetched_uids = {paper.get("uid") for paper in fetched_papers}
    for paper_uid in requested_uids:
        if paper_uid not in fetched_uids:
            logger.warning(f"Paper {paper_uid} not found")

    papers = []
    for paper in fetched_papers:
        paper_uid = str(paper.get("uid", ""))
        priority_data = priorities.get(paper_uid, {})
        paper["priority"] = max(0, min(int(priority_data.get("priority", 0)), 5))
        paper["searchTerm"] = coerce_text(
            priority_data.get("searchTerm", "Unknown"),
            "searchTerm",
            MAX_SEARCH_TERM_LENGTH,
            default="Unknown",
        )
        papers.append(paper)

    if not papers:
        raise ApiError("No papers found", 404)

    # Use export utility function to sort and generate ZIP
    zip_buffer = export_papers_to_zip(papers, sort_order)

    return send_file(
        zip_buffer,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f'interesting-papers-{papers[0].get("year", "2025")}.zip',
    )


@app.route("/api/donate-data", methods=["POST"])
@api_error_handler
def donate_data():
    """
    Donate anonymized interesting papers data for validation purposes.

    Parameters
    ----------
    paper_priorities : dict
        Dictionary mapping paper UIDs to priority data (``priority`` and
        ``searchTerm``).

    Returns
    -------
    dict
        Success message with count of donated papers
    """
    data = get_json_object()
    paper_priorities = coerce_paper_priorities(data.get("paper_priorities"), "paper_priorities")

    if not paper_priorities:
        raise ApiError("No data provided", 400)

    enforce_client_rate_limit(_client_id())
    database = services.get_database()

    try:
        # Use DatabaseManager's donate_validation_data method
        donated_count = database.donate_validation_data(paper_priorities)
    except ValueError as e:
        # Validation errors return 400
        raise ApiError(str(e), 400) from e

    return jsonify(
        {
            "success": True,
            "message": f"Successfully donated {donated_count} paper(s). Thank you for contributing!",
            "count": donated_count,
        }
    )


@app.route("/api/donate-chat", methods=["POST"])
@api_error_handler
def donate_chat():
    """
    Donate a chat transcript with thumbs up/down feedback.

    Parameters
    ----------
    rating : str
        Feedback rating ('up' or 'down').
    transcript : list
        List of message dicts with 'role' and 'text' keys.

    Returns
    -------
    dict
        Success message with donation ID.
    """
    data = get_json_object()
    rating_value = data.get("rating")
    transcript = data.get("transcript")

    if rating_value is None or not transcript:
        raise ApiError("Both 'rating' and 'transcript' are required", 400)
    rating = coerce_rating(rating_value)
    if not isinstance(transcript, list):
        raise ApiError("transcript must be a list", 400)
    if len(transcript) > MAX_TRANSCRIPT_MESSAGES:
        raise ApiError(f"transcript must contain at most {MAX_TRANSCRIPT_MESSAGES} messages", 400)
    total_chars = 0
    for message in transcript:
        if not isinstance(message, dict):
            raise ApiError("transcript entries must be objects", 400)
        text = message.get("text", "")
        total_chars += len(str(text))
    if total_chars > MAX_TRANSCRIPT_CHARS:
        raise ApiError(f"transcript must contain at most {MAX_TRANSCRIPT_CHARS} characters", 400)

    enforce_client_rate_limit(_client_id())
    database = services.get_database()

    try:
        donation_id = database.donate_chat_transcript(rating, transcript)
    except ValueError as e:
        raise ApiError(str(e), 400) from e

    return jsonify(
        {
            "success": True,
            "message": "Thank you for your feedback! 🎉❤️",
            "id": donation_id,
        }
    )


@app.route("/api/monitoring/consent", methods=["GET"])
@api_error_handler
def get_monitoring_consent():
    """
    Return the monitoring collection consent state for this session.

    Returns
    -------
    dict
        Whether collection is enabled, the active consent version, whether
        consent was granted, and the current conversation UUID when granted.
    """
    config = services.get_config()
    consent = session.get(_MONITORING_CONSENT_KEY)
    granted = _monitoring_consent_granted(config)
    return jsonify(
        {
            "enabled": _monitoring_enabled(config),
            "version": config.monitoring_consent_version,
            "granted": granted,
            "stored_version": consent.get("version") if isinstance(consent, dict) else None,
            "conversation_id": _current_monitoring_conversation_id() if granted else None,
        }
    )


@app.route("/api/monitoring/consent", methods=["POST"])
@api_error_handler
def set_monitoring_consent():
    """
    Record or revoke monitoring data collection consent.

    Expected JSON body:
    - granted: bool - Whether the user consents.
    - version: str (optional) - Consent text version shown to the user.

    Returns
    -------
    dict
        Updated consent state.
    """
    config = services.get_config()
    data = get_json_object()
    granted = coerce_bool(data.get("granted"), "granted")
    version = data.get("version") or config.monitoring_consent_version

    if not granted:
        session.pop(_MONITORING_CONSENT_KEY, None)
        return jsonify({"success": True, "granted": False})

    if not _monitoring_enabled(config):
        raise ApiError("Monitoring data collection is disabled", 403)
    if version != config.monitoring_consent_version:
        raise ApiError("Consent version mismatch; reload the page and try again", 400)

    session[_MONITORING_CONSENT_KEY] = {
        "granted": True,
        "version": version,
        "granted_at": datetime.now(timezone.utc).isoformat(),
    }
    conversation_id = _current_monitoring_conversation_id()
    return jsonify({"success": True, "granted": True, "conversation_id": conversation_id})


@app.route("/api/monitoring/rating", methods=["POST"])
@api_error_handler
def set_monitoring_rating():
    """
    Attach a thumbs up/down rating to a stored assistant answer.

    Expected JSON body:
    - rating: str - ``"up"`` or ``"down"``.
    - conversation_id: str (optional) - Defaults to the current conversation.
    - turn_index: int - Zero-based turn being rated.

    Returns
    -------
    dict
        Whether the rating was stored.
    """
    config = services.get_config()
    if not _monitoring_enabled(config) or not _monitoring_consent_granted(config):
        return jsonify({"success": False, "stored": False})

    data = get_json_object()
    rating = coerce_rating(data.get("rating"))
    conversation_id = data.get("conversation_id") or _current_monitoring_conversation_id()
    raw_turn = data.get("turn_index")
    if raw_turn is None:
        raise ApiError("turn_index is required", 400)
    try:
        turn_index = int(raw_turn)
    except (TypeError, ValueError) as exc:
        raise ApiError("turn_index must be an integer", 400) from exc
    if turn_index < 0:
        raise ApiError("turn_index must be non-negative", 400)

    tracked = session.get(_MONITORING_CONVERSATIONS_KEY)
    allowed = isinstance(tracked, list) and conversation_id in tracked
    if conversation_id != session.get(_MONITORING_CONVERSATION_KEY) and not allowed:
        raise ApiError("Unknown conversation", 404)

    database = services.get_database()
    stored = database.update_monitoring_rating(conversation_id, turn_index, rating)
    return jsonify({"success": True, "stored": stored})


@app.route("/api/monitoring/forget", methods=["POST"])
@api_error_handler
def forget_monitoring_data():
    """
    Delete all monitoring conversations captured in this session.

    Expected JSON body (optional):
    - revoke: bool - Also revoke consent for future collection.

    Returns
    -------
    dict
        Number of deleted conversations.
    """
    data = get_json_object()
    revoke = coerce_bool(data.get("revoke"), "revoke")
    config = services.get_config()

    tracked = session.get(_MONITORING_CONVERSATIONS_KEY)
    conversation_ids = list(tracked) if isinstance(tracked, list) else []
    current = session.get(_MONITORING_CONVERSATION_KEY)
    if isinstance(current, str) and current and current not in conversation_ids:
        conversation_ids.append(current)

    deleted = 0
    if _monitoring_enabled(config):
        database = services.get_database()
        for conversation_id in conversation_ids:
            deleted += database.delete_monitoring_conversation(conversation_id)

    session.pop(_MONITORING_CONVERSATION_KEY, None)
    session.pop(_MONITORING_CONVERSATIONS_KEY, None)
    if revoke:
        session.pop(_MONITORING_CONSENT_KEY, None)
    return jsonify({"success": True, "deleted": deleted, "revoked": revoke})


def _html_error_response(message: str, status_code: int) -> Response:
    """Return a minimal HTML error page for non-API routes."""
    body = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{status_code} {message}</title></head><body>"
        f"<h1>{status_code} {message}</h1></body></html>"
    )
    return Response(body, status=status_code, mimetype="text/html")


def _error_handler_response(message: str, status_code: int, code: str) -> Response:
    """Return JSON for ``/api/*`` routes and HTML for page routes."""
    if request.path.startswith("/api/"):
        return error_response(message, status_code, code)
    return _html_error_response(message, status_code)


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors with JSON for API routes and HTML for pages."""
    return _error_handler_response("Not found", 404, ERROR_NOT_FOUND)


@app.errorhandler(405)
def method_not_allowed(e):
    """Handle unsupported HTTP methods with JSON for API routes."""
    return _error_handler_response("Method not allowed", 405, ERROR_METHOD_NOT_ALLOWED)


@app.errorhandler(413)
def payload_too_large(e):
    """Handle requests larger than MAX_CONTENT_LENGTH."""
    return _error_handler_response("Request body too large", 413, ERROR_PAYLOAD_TOO_LARGE)


@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors with JSON for API routes and HTML for pages."""
    return _error_handler_response("Internal server error", 500, ERROR_INTERNAL)


def _port_conflict_message(host: str, port: int) -> str:
    """Return an actionable message for an already occupied web UI port."""
    return (
        f"Port {port} on {host} is already in use. On macOS, port 5000 is often "
        "occupied by AirPlay Receiver, which answers with HTTP 403 Forbidden. "
        "Choose another port with --port or disable AirPlay Receiver in "
        "System Settings > General > AirDrop & Handoff."
    )


def _port_in_use(host: str, port: int) -> bool:
    """
    Return True when a TCP listener already accepts connections on host:port.

    Parameters
    ----------
    host : str
        Host the web UI would bind to.
    port : int
        Port the web UI would bind to.

    Returns
    -------
    bool
        ``True`` if something is already listening, otherwise ``False``.
    """
    probe_host = "127.0.0.1" if host in ("", "0.0.0.0", "::", "localhost") else host
    try:
        with socket.create_connection((probe_host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _resolve_threads(config, threads) -> int:
    """Return the worker thread count, validating the configured/custom value."""
    resolved = config.web_ui_threads if threads is None else threads
    if resolved < 1:
        raise ValueError(f"threads must be >= 1, got {resolved}")
    return resolved


def _restrict_debug_to_loopback(host: str, debug: bool) -> bool:
    """Disable debug mode when binding to a non-loopback host."""
    if debug and host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning("Debug mode is disabled for non-loopback hosts; use -v for INFO logging instead.")
        return False
    return debug


def _validate_database(config) -> None:
    """Raise ``FileNotFoundError`` when a configured SQLite database is missing."""
    if not config.database_url.startswith("sqlite:///"):
        # PostgreSQL connections are validated at runtime.
        return
    db_path = config.database_url.replace("sqlite:///", "")
    if os.path.exists(db_path):
        return
    logger.error(
        "Database not found: %s. Create and populate it with "
        "'abstracts-explorer data download --conference neurips --year 2025', "
        "then optionally 'abstracts-explorer embeddings create'.",
        db_path,
    )
    raise FileNotFoundError(f"Database not found: {db_path}")


def _migrate_schema() -> None:
    """Apply or verify schema migrations before serving requests."""
    from abstracts_explorer.db import DatabaseManager

    with DatabaseManager() as database:
        database.connect()
        database.create_tables()


def _prepare_app(config) -> None:
    """Apply runtime configuration and warm up shared resources."""
    _ensure_secret_key(persist=True)
    _configure_proxy_fix(config)
    init_profiling(app)
    _migrate_schema()
    warm_up()


def _log_startup(config, host: str, port: int) -> None:
    """Log startup details and warn about an occupied port."""
    logger.info("Starting Abstracts Explorer Web Interface")
    logger.info("Database: %s", config.masked_database_url)
    logger.info("Embeddings: %s", config.embedding_db)
    if config.read_only:
        logger.info("Mode: read-only (database and embedding writes are disabled)")
    if _port_in_use(host, port):
        logger.warning(_port_conflict_message(host, port))
    logger.info("Server: http://%s:%s", host, port)


def _serve(config, host: str, port: int, debug: bool, dev: bool, threads: int) -> None:
    """Run the Flask development server or the Waitress production server."""
    if dev:
        logger.warning("Using Flask development server (not suitable for production)")
        app.run(host=host, port=port, debug=debug)
        return
    try:
        from waitress import serve  # type: ignore[import-untyped]
    except ImportError:
        logger.warning("Waitress not installed, falling back to Flask development server")
        app.run(host=host, port=port, debug=debug)
        return
    logger.info("Using Waitress production WSGI server with %s threads", threads)
    if debug:
        logger.warning("Debug mode enabled (logging level set to DEBUG via -vv)")
    app.debug = debug
    serve(app, host=host, port=port, threads=threads)


def run_server(host="127.0.0.1", port=5001, debug=False, dev=False, threads=None):
    """
    Run the Flask web server.

    Parameters
    ----------
    host : str
        Host to bind to (default: 127.0.0.1)
    port : int
        Port to bind to (default: 5001)
    debug : bool
        Enable debug mode (default: False)
    dev : bool
        Use Flask development server instead of production server (default: False)
    threads : int, optional
        Number of worker threads for Waitress. Defaults to ``WEB_UI_THREADS``
        from the configuration (built-in default: 6). Must be >= 1.

    Raises
    ------
    ValueError
        If threads is less than 1 or the port is already occupied.
    FileNotFoundError
        If the database file does not exist.
    """
    config = services.get_config()
    threads = _resolve_threads(config, threads)
    debug = _restrict_debug_to_loopback(host, debug)
    _validate_database(config)
    _prepare_app(config)
    _log_startup(config, host, port)

    # Register SIGTERM handler for graceful shutdown (e.g., docker stop).
    # Without this, PID 1 in a container ignores SIGTERM by default, forcing Docker
    # to wait the full stop-timeout before sending SIGKILL.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
    services.start_chat_history_cleanup()

    try:
        _serve(config, host, port, debug, dev, threads)
    except OSError as exc:
        raise ValueError(_port_conflict_message(host, port)) from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Abstracts Explorer Web Interface")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=5001, help="Port to bind to")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (verbose logging and Flask debug features; does not change server type)",
    )
    parser.add_argument(
        "--dev", action="store_true", help="Use Flask development server instead of production server"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of Waitress worker threads (default: WEB_UI_THREADS or 6)",
    )

    args = parser.parse_args()

    run_server(host=args.host, port=args.port, debug=args.debug, dev=args.dev, threads=args.threads)
