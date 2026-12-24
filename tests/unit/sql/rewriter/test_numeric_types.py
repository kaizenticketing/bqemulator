"""Tests for the explicit scale of ``NUMERIC`` and ``BIGNUMERIC``."""

from __future__ import annotations

from decimal import Decimal

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit


def _translate(bq_sql: str) -> str:
    result = SQLTranslator().translate(bq_sql)
    assert isinstance(result, Ok), result
    return result.value


@pytest.mark.parametrize(
    ("bq_type", "duckdb_type"),
    [
        ("NUMERIC", "DECIMAL(38, 9)"),
        ("BIGNUMERIC", "DECIMAL(38, 10)"),
        ("NUMERIC(10, 2)", "DECIMAL(10, 2)"),
        ("ARRAY<STRUCT<v NUMERIC>>", "STRUCT(v DECIMAL(38, 9))[]"),
    ],
)
def test_column_types(bq_type: str, duckdb_type: str) -> None:
    assert duckdb_type in _translate(f"CREATE TABLE d.t (a {bq_type})")


def test_cast_keeps_nine_decimal_places() -> None:
    sql = _translate("SELECT CAST('1.123456789' AS NUMERIC)")
    assert duckdb.connect().execute(sql).fetchone() == (Decimal("1.123456789"),)
