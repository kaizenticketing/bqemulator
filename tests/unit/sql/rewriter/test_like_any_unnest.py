"""Tests for the ``x LIKE ANY UNNEST(patterns)`` rewrite, run on DuckDB."""

from __future__ import annotations

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit

_DATA = "FROM UNNEST(['apple', 'berry', 'cherry']) AS v"


def _values(predicate: str) -> list[str]:
    result = SQLTranslator().translate(f"SELECT v {_DATA} WHERE {predicate} ORDER BY v")
    assert isinstance(result, Ok), result
    return [row[0] for row in duckdb.connect().execute(result.value).fetchall()]


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("v LIKE ANY UNNEST(['a%', '%rry'])", ["apple", "berry", "cherry"]),
        (
            "v LIKE ANY UNNEST(ARRAY(SELECT CONCAT(p, '%') FROM UNNEST(['ch']) AS p))",
            ["cherry"],
        ),
        ("v LIKE ANY UNNEST(CAST([] AS ARRAY<STRING>))", []),
        ("NOT v LIKE ANY UNNEST(['a%'])", ["berry", "cherry"]),
        ("v LIKE ANY ('a%', 'b%')", ["apple", "berry"]),
    ],
)
def test_matches_any_pattern(predicate: str, expected: list[str]) -> None:
    assert _values(predicate) == expected
