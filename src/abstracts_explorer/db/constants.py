"""Database search and compatibility defaults."""

RESULT_OVERFETCH = 1.5

# SQLite 3.32.0 raised the default SQLITE_MAX_VARIABLE_NUMBER from 999 to 32766.
MIN_SQLITE_VERSION = (3, 32, 0)
