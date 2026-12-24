"""Unit tests for :mod:`bqemulator.jobs.dml_stats`."""

from __future__ import annotations

import duckdb
import pyarrow as pa
import pytest

from bqemulator.jobs.dml_stats import build_dml_stats, returning_merge_actions

pytestmark = pytest.mark.unit


class TestReturningMergeActions:
    """The clause that makes DuckDB name each row's action."""

    @pytest.mark.parametrize("end", ["", ";", " ;\n", " -- a comment"])
    def test_duckdb_reports_each_affected_row(self, end: str) -> None:
        """However the statement ends, the result has one action per affected row."""
        connection = duckdb.connect()
        connection.execute("CREATE TABLE t AS SELECT 1 AS id, 'a' AS v")
        rows = connection.execute(
            returning_merge_actions(
                "MERGE INTO t USING (VALUES (1, 'b'), (2, 'c')) AS s(id, v) ON t.id = s.id "
                "WHEN MATCHED THEN UPDATE SET v = s.v "
                f"WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v){end}",
            ),
        ).fetchall()
        assert sorted(rows) == [("INSERT",), ("UPDATE",)]


class TestBuildDmlStats:
    """The ``dmlStats`` object per statement type."""

    @pytest.mark.parametrize(
        ("statement_type", "expected"),
        [
            ("INSERT", {"insertedRowCount": "3"}),
            ("UPDATE", {"updatedRowCount": "3"}),
            ("DELETE", {"deletedRowCount": "3"}),
            ("TRUNCATE_TABLE", {"deletedRowCount": "3"}),
        ],
    )
    def test_single_action_statements(self, statement_type: str, expected: dict[str, str]) -> None:
        """A statement with one action reports only that action's count."""
        assert build_dml_stats(pa.table({"Count": [3]}), statement_type, 3) == expected

    def test_merge_splits_its_actions(self) -> None:
        """MERGE reports the three counts, an action that did not occur as zero."""
        table = pa.table({"merge_action": ["INSERT", "UPDATE", "INSERT"]})
        assert build_dml_stats(table, "MERGE", 3) == {
            "insertedRowCount": "2",
            "updatedRowCount": "1",
            "deletedRowCount": "0",
        }

    def test_merge_that_changes_nothing_reports_zeros(self) -> None:
        """MERGE with no affected row still reports the three counts."""
        table = pa.table({"merge_action": pa.array([], pa.string())})
        assert build_dml_stats(table, "MERGE", 0) == {
            "insertedRowCount": "0",
            "updatedRowCount": "0",
            "deletedRowCount": "0",
        }

    def test_not_dml_has_no_stats(self) -> None:
        """A SELECT has no ``dmlStats``."""
        assert build_dml_stats(pa.table({"one": [1]}), "SELECT", None) is None
