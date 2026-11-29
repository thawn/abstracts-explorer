"""
MCP tool errors.

This module is the single place that imports the MCP SDK's ``ToolError`` so the
brittle third-party import is isolated behind a small, stable API.
"""

import json

try:  # pragma: no cover - exercised implicitly by importing the package
    from mcp.server.mcpserver.exceptions import ToolError as _SDKToolError
except Exception:  # pragma: no cover - only when the MCP SDK layout changes
    _SDKToolError = Exception  # type: ignore[assignment,misc]


__all__ = ["ClusterAnalysisError", "ToolError", "tool_error_json"]


class ToolError(_SDKToolError):  # type: ignore[misc]
    """Exception raised for anticipated MCP tool failures."""

    @classmethod
    def from_exception(cls, exc: Exception, context: str) -> "ToolError":
        """
        Map an arbitrary exception to a tool error with a stable message.

        Parameters
        ----------
        exc : Exception
            The original exception.
        context : str
            A short description of the failed operation.

        Returns
        -------
        ToolError
            ``exc`` itself when it already is a tool error, a message-only error
            for value/type errors, or a contextual error for unexpected failures.
        """
        if isinstance(exc, cls):
            return exc
        if isinstance(exc, (ValueError, TypeError)):
            return cls(str(exc))
        return cls(f"{context}; check server logs for details.")


class ClusterAnalysisError(ToolError):
    """Exception raised for cluster analysis errors."""


def tool_error_json(message: str) -> str:
    """
    Build the shared JSON error envelope used by MCP tool dispatch.

    Parameters
    ----------
    message : str
        Human-readable error message.

    Returns
    -------
    str
        JSON string of the form ``{"error": message}``.
    """
    return json.dumps({"error": message}, indent=2)
