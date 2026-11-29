"""Shared helpers for Flask API routes in the web UI."""

import logging
import math
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, ParamSpec, Tuple, TypeVar, overload

from flask import Request, Response, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType

from abstracts_explorer.utils.http_utils import (
    is_llm_connection_error,
    is_llm_rate_limit_error,
    is_llm_timeout,
)
from abstracts_explorer.utils.read_only import ReadOnlyError
from abstracts_explorer.web_ui.constants import (
    ERROR_INTERNAL,
    ERROR_INVALID_JSON,
    ERROR_MISSING_BODY,
    ERROR_PAYLOAD_TOO_LARGE,
    ERROR_READ_ONLY,
    ERROR_UNSUPPORTED_MEDIA_TYPE,
    ERROR_UPSTREAM_RATE_LIMITED,
    ERROR_UPSTREAM_TIMEOUT,
    ERROR_UPSTREAM_UNAVAILABLE,
    MAX_CONFERENCE_LENGTH,
    MAX_PRIORITY_ENTRIES,
    MAX_RATING,
    MAX_SEARCH_TERM_LENGTH,
    MAX_YEAR,
    MIN_RATING,
    MIN_YEAR,
    error_code_or_default,
)

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

_TIMEOUT_ERROR_MESSAGE = (
    "The AI service took too long to respond. Please try again. "
    "If this keeps happening, try a shorter question or fewer papers."
)
_UNAVAILABLE_ERROR_MESSAGE = "The AI service is temporarily unavailable. Please try again in a moment."
_GENERIC_ERROR_MESSAGE = "Something went wrong while processing your request. Please try again."


def _format_seconds(value: float) -> str:
    """Format a duration without trailing decimals."""
    return f"{value:.0f}s"


def _rate_limit_details() -> Tuple[float, int, float]:
    """
    Return the configured rate-limit cooldown, attempt budget, and wait time.

    Returns
    -------
    tuple
        ``(cooldown_seconds, attempts, remaining_seconds)``.  The remaining
        time comes from the shared cooldown and falls back to the configured
        cooldown when no cooldown is active.
    """
    from abstracts_explorer.config import get_config
    from abstracts_explorer.rate_limiter import get_global_cooldown

    config = get_config()
    cooldown = float(getattr(config, "llm_rate_limit_delay", 60.0))
    attempts = max(1, int(getattr(config, "llm_max_attempts", 1)))
    remaining = get_global_cooldown().remaining()
    if remaining <= 0:
        remaining = cooldown
    return cooldown, attempts, remaining


def _rate_limit_message() -> str:
    """Build a user-facing message describing backend rate limiting and backoff."""
    cooldown, attempts, remaining = _rate_limit_details()
    return (
        "The AI service is rate-limiting requests (HTTP 429). Requests were retried "
        f"with exponential backoff and a shared cooldown of up to {_format_seconds(cooldown)} "
        f"across at most {attempts} attempts. Please wait about {_format_seconds(remaining)} "
        "and try again."
    )


def _timeout_message() -> str:
    """Build a timeout message, including recent rate-limit backoff when relevant."""
    from abstracts_explorer.rate_limiter import get_last_rate_limit

    cooldown, attempts, _ = _rate_limit_details()
    last = get_last_rate_limit(max_age=max(60.0, cooldown * attempts))
    if last is None:
        return _TIMEOUT_ERROR_MESSAGE
    delay, _ = last
    return (
        f"{_TIMEOUT_ERROR_MESSAGE} The AI backend was rate-limiting requests just before "
        f"the timeout (HTTP 429, backoff {_format_seconds(delay)}, up to {attempts} attempts), "
        "which likely caused the delay."
    )


def error_response(
    message: str,
    status_code: int = 400,
    code: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Response:
    """
    Build the standard ``/api/*`` error response.

    Parameters
    ----------
    message : str
        Human-readable error message (the ``error`` field stays a string).
    status_code : int, optional
        HTTP status code.  Error responses must never use a 2xx status.
    code : str, optional
        Stable machine-readable error code.  Defaults to the code associated
        with ``status_code``.
    headers : dict, optional
        Additional response headers.

    Returns
    -------
    flask.Response
        JSON response with the standard error envelope.
    """
    if 200 <= status_code < 300:
        raise ValueError(f"Error responses cannot use a 2xx status (got {status_code})")
    response = jsonify({"error": message, "code": error_code_or_default(status_code, code)})
    response.status_code = status_code
    for header, value in (headers or {}).items():
        response.headers[header] = value
    return response


def _backend_error_response(
    exc: BaseException,
    error_message: Optional[str] = None,
) -> Response:
    """Map backend failures to user-friendly messages and HTTP status codes."""
    if is_llm_rate_limit_error(exc):
        _, _, remaining = _rate_limit_details()
        return error_response(
            _rate_limit_message(),
            429,
            ERROR_UPSTREAM_RATE_LIMITED,
            headers={"Retry-After": str(max(1, math.ceil(remaining)))},
        )
    if is_llm_timeout(exc):
        return error_response(_timeout_message(), 504, ERROR_UPSTREAM_TIMEOUT)
    if is_llm_connection_error(exc):
        return error_response(_UNAVAILABLE_ERROR_MESSAGE, 503, ERROR_UPSTREAM_UNAVAILABLE)
    return error_response(error_message or _GENERIC_ERROR_MESSAGE, 500, ERROR_INTERNAL)


class ApiError(Exception):
    """
    Controlled API error with an HTTP status code and stable error code.

    Parameters
    ----------
    message : str
        Error message returned to the client.
    status_code : int, optional
        HTTP status code to return (default is 500).
    headers : dict, optional
        Additional response headers.
    code : str, optional
        Stable machine-readable error code.  Defaults to the code associated
        with ``status_code``.
    """

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        headers: Optional[Dict[str, str]] = None,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.headers = headers or {}
        self.code = error_code_or_default(status_code, code)


@overload
def api_error_handler(func: Callable[P, R], *, error_message: Optional[str] = None) -> Callable[P, R]: ...


@overload
def api_error_handler(
    func: None = None, *, error_message: Optional[str] = None
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def api_error_handler(func: Optional[Callable[P, R]] = None, *, error_message: Optional[str] = None) -> Any:
    """
    Catch and convert exceptions raised by an API route into JSON responses.

    Parameters
    ----------
    func : callable, optional
        The Flask view function to wrap. When omitted, the decorator is
        returned so it can be used with keyword arguments.
    error_message : str, optional
        Generic message returned for unexpected non-backend exceptions. When
        omitted, a safe generic message is returned; technical details stay in
        the server log.

    Returns
    -------
    callable
        Decorated view function, or a decorator when ``func`` is omitted.
    """

    def decorator(view: Callable[P, R]) -> Callable[P, R]:
        @wraps(view)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> Any:
            try:
                return view(*args, **kwargs)
            except ApiError as exc:
                if exc.status_code >= 500:
                    logger.error("API error in %s: %s", request.endpoint, exc.message, exc_info=True)
                    if is_llm_timeout(exc) or is_llm_connection_error(exc) or is_llm_rate_limit_error(exc):
                        return _backend_error_response(exc)
                return error_response(exc.message, exc.status_code, exc.code, exc.headers)
            except ReadOnlyError as exc:
                logger.info("Write blocked in read-only mode in %s: %s", request.endpoint, exc)
                return error_response(str(exc), 403, ERROR_READ_ONLY)
            except UnsupportedMediaType as exc:
                logger.warning("Unsupported media type in %s: %s", request.endpoint, exc)
                return error_response("Content-Type must be application/json", 415, ERROR_UNSUPPORTED_MEDIA_TYPE)
            except BadRequest as exc:
                logger.warning("Invalid request body in %s: %s", request.endpoint, exc)
                return error_response("Invalid JSON request body", 400, ERROR_INVALID_JSON)
            except RequestEntityTooLarge as exc:
                logger.warning("Request body too large in %s: %s", request.endpoint, exc)
                return error_response("Request body too large", 413, ERROR_PAYLOAD_TOO_LARGE)
            except Exception as exc:
                logger.error("Error in %s endpoint: %s", request.endpoint, exc, exc_info=True)
                return _backend_error_response(exc, error_message)

        return wrapped

    if func is None:
        return decorator
    return decorator(func)


def get_json_object() -> Dict[str, Any]:
    """
    Return the request JSON body as a dict.

    Distinguishes the common failure modes with stable error codes:

    - missing/empty body -> 400 ``missing_body``
    - wrong ``Content-Type`` -> 415 ``unsupported_media_type``
    - malformed JSON -> 400 ``invalid_json``
    - valid JSON that is not an object -> 400 ``invalid_json``

    Returns
    -------
    dict
        Parsed JSON object.

    Raises
    ------
    ApiError
        If the body is missing or does not contain a JSON object.
    """
    raw = request.get_data(cache=True)
    if not raw or not raw.strip():
        raise ApiError("Request body is required", 400, code=ERROR_MISSING_BODY)
    # Let Werkzeug raise UnsupportedMediaType / BadRequest so the shared error
    # handler can map them to the standard envelope.
    data = request.get_json()
    if not isinstance(data, dict):
        raise ApiError("Request body must be a JSON object", 400, code=ERROR_INVALID_JSON)
    return data


def get_query_or_json_object(list_keys: Optional[set[str]] = None) -> Dict[str, Any]:
    """
    Return request parameters from the query string (GET) or JSON body (POST).

    Repeated query parameters are returned as lists.  Keys listed in
    ``list_keys`` are always returned as lists, even when supplied once, so GET
    and POST payloads share the same coercion rules.

    Parameters
    ----------
    list_keys : set of str, optional
        Query parameter names that are always list-valued.

    Returns
    -------
    dict
        Request parameters.
    """
    if request.method == "GET":
        data: Dict[str, Any] = {}
        always_list = list_keys or set()
        for key in request.args:
            values = request.args.getlist(key)
            if key in always_list or len(values) > 1:
                data[key] = values
            else:
                data[key] = values[0]
        return data
    return get_json_object()


def coerce_bool(value: Any, name: str, default: bool = False) -> bool:
    """
    Coerce a client-supplied value into a strict boolean.

    Accepts real booleans and the explicit string/number spellings ``true``,
    ``false``, ``1``, and ``0`` (case-insensitive for strings).  Anything else,
    including the empty string, is rejected.  This avoids treating the string
    ``"false"`` as truthy.

    Parameters
    ----------
    value : Any
        Raw client value.  ``None`` selects ``default``.
    name : str
        Parameter name used in the error message.
    default : bool, optional
        Value returned when ``value`` is ``None``.

    Returns
    -------
    bool
        Parsed boolean value.

    Raises
    ------
    ApiError
        If the value is not an explicit boolean.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1"):
            return True
        if normalized in ("false", "0"):
            return False
    elif isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ApiError(f"{name} must be a boolean", 400)


def coerce_limit(value: Any, default: int = 10, minimum: int = 1, maximum: int = 1000) -> int:
    """Coerce a client-supplied result limit into a safe integer range."""
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(f"Invalid limit: {value}", 400) from exc
    if parsed < minimum or parsed > maximum:
        raise ApiError(f"limit must be between {minimum} and {maximum}", 400)
    return parsed


def coerce_int_list(value: Any, name: str, max_items: int = 100) -> List[int]:
    """Coerce a client-supplied value into a list of integers."""
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise ApiError(f"{name} must be a list", 400)
    if len(value) > max_items:
        raise ApiError(f"{name} must contain at most {max_items} items", 400)
    try:
        return [int(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ApiError(f"{name} must contain integers", 400) from exc


def coerce_year_list(
    value: Any,
    name: str = "years",
    max_items: int = 100,
    min_year: int = MIN_YEAR,
    max_year: int = MAX_YEAR,
) -> List[int]:
    """
    Coerce a client-supplied value into a bounded list of years.

    Parameters
    ----------
    value : Any
        Raw client value.
    name : str, optional
        Parameter name used in error messages.
    max_items : int, optional
        Maximum number of entries.
    min_year : int, optional
        Lowest accepted year.
    max_year : int, optional
        Highest accepted year.

    Returns
    -------
    list of int
        Parsed years.

    Raises
    ------
    ApiError
        If an entry is not an integer or falls outside the allowed range.
    """
    years = coerce_int_list(value, name, max_items=max_items)
    for year in years:
        if year < min_year or year > max_year:
            raise ApiError(f"{name} entries must be between {min_year} and {max_year}", 400)
    return years


def coerce_rating(value: Any, name: str = "rating") -> str:
    """
    Coerce a chat feedback rating into ``"up"`` or ``"down"``.

    Parameters
    ----------
    value : Any
        Raw client value.  Strings are matched case-insensitively.
    name : str, optional
        Parameter name used in error messages.

    Returns
    -------
    str
        ``"up"`` or ``"down"``.

    Raises
    ------
    ApiError
        If the value is not a recognised rating.
    """
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("up", "down"):
            return normalized
    raise ApiError(f"{name} must be 'up' or 'down'", 400)


def coerce_paper_priorities(
    value: Any,
    name: str = "paper_priorities",
    max_entries: int = MAX_PRIORITY_ENTRIES,
) -> Dict[str, Dict[str, Any]]:
    """
    Validate and normalize a paper-priorities mapping.

    Each entry must be an object with an optional integer ``priority`` in the
    range 0-5 and an optional string ``searchTerm``.  Unknown keys are kept.

    Parameters
    ----------
    value : Any
        Raw client value keyed by paper UID.
    name : str, optional
        Parameter name used in error messages.
    max_entries : int, optional
        Maximum number of paper entries.

    Returns
    -------
    dict
        Normalized mapping of UID to priority data.

    Raises
    ------
    ApiError
        If the mapping or one of its entries is invalid.
    """
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ApiError(f"{name} must be an object", 400)
    if len(value) > max_entries:
        raise ApiError(f"{name} must contain at most {max_entries} entries", 400)

    normalized: Dict[str, Dict[str, Any]] = {}
    for paper_uid, entry in value.items():
        key = str(paper_uid)
        if not isinstance(entry, dict):
            raise ApiError(
                f"Invalid rating format for paper '{key}': expected an object with "
                "'priority' and optional 'searchTerm'.",
                400,
            )
        cleaned = dict(entry)
        if "priority" in entry and entry["priority"] is not None:
            try:
                priority = int(entry["priority"])
            except (TypeError, ValueError) as exc:
                raise ApiError(f"Invalid priority for paper '{key}'", 400) from exc
            if priority < MIN_RATING or priority > MAX_RATING:
                raise ApiError(
                    f"Invalid priority for paper '{key}': must be between " f"{MIN_RATING} and {MAX_RATING}",
                    400,
                )
            cleaned["priority"] = priority
        if "searchTerm" in entry and entry["searchTerm"] is not None:
            cleaned["searchTerm"] = coerce_text(
                entry["searchTerm"],
                f"{name}['{key}'].searchTerm",
                MAX_SEARCH_TERM_LENGTH,
            )
        normalized[key] = cleaned
    return normalized


def get_str_list_param(
    request_obj: Request,
    name: str,
    max_items: int = 100,
    max_item_length: int = 200,
) -> List[str]:
    """
    Read a repeatable string query parameter as a list.

    Parameters
    ----------
    request_obj : flask.Request
        The incoming Flask request.
    name : str
        Query parameter name.
    max_items : int, optional
        Maximum number of entries.
    max_item_length : int, optional
        Maximum length of each entry.

    Returns
    -------
    list of str
        Values supplied for the parameter, in order.
    """
    values = request_obj.args.getlist(name)
    if not values:
        return []
    return coerce_str_list(values, name, max_items=max_items, max_item_length=max_item_length)


def coerce_str_list(
    value: Any,
    name: str,
    max_items: int = 100,
    max_item_length: int = 200,
) -> List[str]:
    """Coerce a client-supplied value into a list of strings."""
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise ApiError(f"{name} must be a list", 400)
    if len(value) > max_items:
        raise ApiError(f"{name} must contain at most {max_items} items", 400)
    result = [str(item) for item in value]
    if any(len(item) > max_item_length for item in result):
        raise ApiError(f"{name} items must be at most {max_item_length} characters", 400)
    return result


def coerce_text(value: Any, name: str, max_length: int, default: str = "") -> str:
    """Coerce a client-supplied value into a length-bounded string."""
    text = default if value is None else str(value)
    if len(text) > max_length:
        raise ApiError(f"{name} must be at most {max_length} characters", 400)
    return text


def coerce_number(
    value: Any,
    name: str,
    default: Optional[float] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Coerce a client-supplied value into a finite, bounded number."""
    if value is None:
        if default is None:
            raise ApiError(f"{name} is required", 400)
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(f"{name} must be a number", 400) from exc
    if not math.isfinite(parsed):
        raise ApiError(f"{name} must be a finite number", 400)
    if minimum is not None and parsed < minimum:
        raise ApiError(f"{name} must be at least {minimum}", 400)
    if maximum is not None and parsed > maximum:
        raise ApiError(f"{name} must be at most {maximum}", 400)
    return parsed


def get_int_param(
    request: Request,
    name: str,
    default: Optional[int] = None,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> Optional[int]:
    """
    Read an integer query parameter from a request.

    Parameters
    ----------
    request : flask.Request
        The incoming Flask request.
    name : str
        Query parameter name.
    default : int, optional
        Value returned when the parameter is absent or empty.
    minimum : int, optional
        Lowest accepted value.
    maximum : int, optional
        Highest accepted value.

    Returns
    -------
    int or None
        Parsed integer value, or ``default`` when not provided.

    Raises
    ------
    ApiError
        If the parameter is present but cannot be converted to an integer or
        falls outside the requested bounds.
    """

    value = request.args.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(f"Invalid {name} parameter: {exc}", 400) from exc
    if minimum is not None and parsed < minimum:
        raise ApiError(f"{name} must be at least {minimum}", 400)
    if maximum is not None and parsed > maximum:
        raise ApiError(f"{name} must be at most {maximum}", 400)
    return parsed


def get_conference_year_params(
    request: Request,
) -> Tuple[Optional[str], Optional[int]]:
    """
    Read the common ``conference`` and ``year`` query parameters.

    Parameters
    ----------
    request : flask.Request
        The incoming Flask request.

    Returns
    -------
    tuple
        ``(conference, year)`` where each value is ``None`` when the
        corresponding query parameter is absent or empty.
    """

    conference_param = request.args.get("conference")
    conference = (
        coerce_text(conference_param, "conference", MAX_CONFERENCE_LENGTH).strip() or None
        if conference_param
        else None
    )
    year = get_int_param(request, "year", minimum=MIN_YEAR, maximum=MAX_YEAR)
    return conference, year
