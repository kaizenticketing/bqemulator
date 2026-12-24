"""Tests for the ``SELECT AS STRUCT`` and ``a.b.*`` rewrites, run on DuckDB."""

from __future__ import annotations

from typing import Any

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit

_ROWS = "(SELECT [STRUCT(2 AS at, 'b' AS name), STRUCT(1 AS at, 'a' AS name)] AS scans) AS l"


def _run(bq_sql: str) -> list[tuple[Any, ...]]:
    result = SQLTranslator().translate(bq_sql)
    assert isinstance(result, Ok), result
    return duckdb.connect().execute(result.value).fetchall()


def test_star_takes_the_first_row_in_order() -> None:
    first_scan = "SELECT AS STRUCT s.* FROM UNNEST(l.scans) AS s ORDER BY s.at LIMIT 1"
    sql = f"SELECT ({first_scan}) FROM {_ROWS}"
    assert _run(sql) == [({"at": 1, "name": "a"},)]


def test_star_without_from_reads_the_enclosing_row() -> None:
    sql = (
        "SELECT (SELECT AS STRUCT t.* EXCEPT (a, b), t.a AS z) AS tx "
        "FROM (SELECT 1 AS a, 2 AS b, 3 AS c, 4 AS d) AS t"
    )
    assert _run(sql) == [({"c": 3, "d": 4, "z": 1},)]


def test_unaliased_column_beside_a_star_keeps_its_place() -> None:
    sql = "SELECT (SELECT AS STRUCT t.* EXCEPT (a), t.a) AS tx FROM (SELECT 1 AS a, 2 AS b) AS t"
    ((value,),) = _run(sql)
    assert list(value.values()) == [2, 1]


def test_order_by_a_projected_name() -> None:
    sql = (
        "SELECT ARRAY(SELECT DISTINCT AS STRUCT r AS value FROM UNNEST(c.rs) AS r ORDER BY value) "
        "FROM (SELECT ['b', 'a', 'b'] AS rs) AS c"
    )
    assert _run(sql) == [([{"value": "a"}, {"value": "b"}],)]


def test_struct_select_as_a_table_gives_columns() -> None:
    sql = "SELECT s.x + s.y FROM (SELECT AS STRUCT 1 AS x, 2 AS y) AS s"
    assert _run(sql) == [(3,)]


def test_struct_column_star_expands_its_fields() -> None:
    sql = "SELECT y.tx.*, y.z FROM (SELECT STRUCT(1 AS a, 'q' AS b) AS tx, 9 AS z) AS y"
    assert _run(sql) == [(1, "q", 9)]


def test_star_of_a_struct_in_a_struct() -> None:
    sql = "SELECT y.tx.n.* FROM (SELECT STRUCT(STRUCT(5 AS a, 6 AS b) AS n) AS tx) AS y"
    assert _run(sql) == [(5, 6)]


def test_table_star_with_a_dataset_is_not_a_struct_star() -> None:
    result = SQLTranslator().translate("SELECT ds.t.* FROM ds.t")
    assert isinstance(result, Ok)
    assert "UNNEST" not in result.value


def test_plain_select_as_struct_keeps_the_literal() -> None:
    result = SQLTranslator().translate("SELECT (SELECT AS STRUCT a AS x FROM t ORDER BY b)")
    assert isinstance(result, Ok)
    assert "bqemu_row" not in result.value
