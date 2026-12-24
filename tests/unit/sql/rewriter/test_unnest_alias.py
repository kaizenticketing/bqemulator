"""Tests for an ``UNNEST`` alias that is also a column of a joined table."""

from __future__ import annotations

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit

_ORGS = "(SELECT 7 AS id, 99 AS org_id, 'x' AS name)"


def _translate(bq_sql: str) -> str:
    result = SQLTranslator().translate(bq_sql)
    assert isinstance(result, Ok), result
    return result.value


def test_element_wins_over_a_joined_column() -> None:
    sql = (
        "SELECT o.name, org_id FROM UNNEST([7, 8]) AS org_id "
        f"INNER JOIN {_ORGS} AS o ON o.id = org_id"
    )
    assert duckdb.connect().execute(_translate(sql)).fetchall() == [("x", 7)]


def test_element_of_a_joined_unnest_wins() -> None:
    sql = f"SELECT org_id FROM {_ORGS} AS o CROSS JOIN UNNEST([1, 2]) AS org_id ORDER BY org_id"
    assert duckdb.connect().execute(_translate(sql)).fetchall() == [(1,), (2,)]


def test_nested_select_resolves_its_own_columns() -> None:
    sql = (
        f"SELECT (SELECT MAX(org_id) FROM {_ORGS}) FROM UNNEST([7]) AS org_id "
        f"INNER JOIN {_ORGS} AS o ON o.id = org_id"
    )
    assert duckdb.connect().execute(_translate(sql)).fetchall() == [(99,)]


def test_select_without_a_join_is_unchanged() -> None:
    assert "bqemu_unnest" not in _translate("SELECT v FROM UNNEST([1]) AS v")
