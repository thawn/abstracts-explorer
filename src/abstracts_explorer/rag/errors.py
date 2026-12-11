"""RAG errors."""


class RAGError(Exception):
    """Exception raised for RAG-related errors."""

    pass


class RAGResponseTooLongError(RAGError):
    """Raised when the model exhausts its token budget before answering."""

    pass
