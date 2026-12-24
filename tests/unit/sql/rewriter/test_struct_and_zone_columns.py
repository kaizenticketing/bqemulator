"""Tests for calls that read a column's name or value: ``STRUCT(c.id)``, ``DATETIME(ts, c.tz)``."""

from __future__ import annotations

from typing import Any

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit


def _translate(bq_sql: str) -> str:
    result = SQLTranslator().translate(bq_sql)
    assert isinstance(result, Ok), result
    return result.value


def _value(bq_sql: str) -> Any:
    row = duckdb.connect().execute(_translate(bq_sql)).fetchone()
    assert row is not None
    return row[0]


class TestStructOfColumns:
    """A struct takes a field's name from its column."""

    def test_columns_name_the_fields(self) -> None:
        sql = "SELECT STRUCT(c.id, c.tz) FROM (SELECT 1 AS id, 'UTC' AS tz) AS c"
        assert _value(sql) == {"id": 1, "tz": "UTC"}

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT STRUCT(1, 2)",
            "SELECT [STRUCT(c.id, 1), STRUCT(c.id, 2)] FROM c",
            "SELECT STRUCT(c.id, c.tz) FROM c UNION ALL SELECT STRUCT(c.id, c.tz) FROM c",
            "INSERT INTO d.t (s) SELECT STRUCT(c.id, c.tz) FROM c",
        ],
    )
    def test_position_decides_elsewhere(self, sql: str) -> None:
        assert "ROW(" in _translate(sql)


class TestDatetimeOfAColumn:
    """The value of a column tells a zone from a time of day."""

    @pytest.mark.parametrize(
        ("second", "expected"),
        [
            ("'Europe/London'", "2026-07-01T13:00:00"),
            ("'America/New_York'", "2026-07-01T08:00:00"),
            ("TIME '09:30:00'", "2026-07-01T09:30:00"),
        ],
    )
    def test_zone_or_time(self, second: str, expected: str) -> None:
        sql = (
            "SELECT DATETIME(p.at, p.x) FROM "
            f"(SELECT TIMESTAMP '2026-07-01 12:00:00+00' AS at, {second} AS x) AS p"
        )
        assert _value(sql).isoformat() == expected


def test_distinct_array_agg_ignores_nulls() -> None:
    sql = "SELECT ARRAY_AGG(DISTINCT v IGNORE NULLS) FROM UNNEST(['a', NULL, 'a']) AS v"
    assert _value(sql) == ["a"]
