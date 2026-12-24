"""Per-action row counts of a DML job (``statistics.query.dmlStats``).

BigQuery reports how many rows a DML statement inserted, updated and
deleted, each only for the statements that can do it: ``INSERT`` has an
inserted count, ``UPDATE`` an updated one, ``DELETE`` and ``TRUNCATE
TABLE`` a deleted one, and ``MERGE`` all three. DuckDB returns one
``Count`` for all of them, which is enough for every statement but
``MERGE`` - so a ``MERGE`` runs with ``RETURNING merge_action``, one row
per affected row, naming what happened to it.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pyarrow as pa

#: The column ``RETURNING merge_action`` gives a ``MERGE`` result.
MERGE_ACTION_COLUMN = "merge_action"

#: The one count each non-``MERGE`` statement type reports.
_COUNT_BY_STATEMENT = {
    "INSERT": "insertedRowCount",
    "UPDATE": "updatedRowCount",
    "DELETE": "deletedRowCount",
    "TRUNCATE_TABLE": "deletedRowCount",
}

#: The count each DuckDB merge action adds to.
_COUNT_BY_MERGE_ACTION = {
    "INSERT": "insertedRowCount",
    "UPDATE": "updatedRowCount",
    "DELETE": "deletedRowCount",
}


def returning_merge_actions(duckdb_sql: str) -> str:
    """Return the ``MERGE`` statement ``duckdb_sql`` with its actions as its result."""
    return f"{duckdb_sql.rstrip().rstrip(';')}\nRETURNING {MERGE_ACTION_COLUMN}"


def build_dml_stats(
    arrow_table: pa.Table,
    statement_type: str,
    affected_rows: int | None,
) -> dict[str, str] | None:
    """Return the ``dmlStats`` object of a finished job, or ``None`` if not DML.

    ``arrow_table`` is DuckDB's own result of the statement, before it is
    trimmed to BigQuery's empty DML result. Counts are strings, as every
    int64 is on the REST wire.
    """
    if statement_type == "MERGE" and MERGE_ACTION_COLUMN in arrow_table.column_names:
        actions = Counter(arrow_table.column(MERGE_ACTION_COLUMN).to_pylist())
        return {count: str(actions[action]) for action, count in _COUNT_BY_MERGE_ACTION.items()}
    count = _COUNT_BY_STATEMENT.get(statement_type)
    if count is None or affected_rows is None:
        return None
    return {count: str(affected_rows)}
