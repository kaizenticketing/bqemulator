"""Rewrite for ``x LIKE ANY UNNEST(patterns)``.

BigQuery's quantified ``LIKE`` accepts an array of patterns. DuckDB's
``ANY`` accepts comparison operators only, and SQLGlot drops the
quantifier on transpile. The predicate becomes a search of the array::

    x LIKE ANY UNNEST(patterns)
    → EXISTS(SELECT 1 FROM UNNEST(patterns) AS bqemu_pattern
             WHERE x LIKE bqemu_pattern)

A list of patterns, ``x LIKE ANY ('a%', 'b%')``, is not touched: SQLGlot
expands it to one ``LIKE`` per pattern.
"""

from __future__ import annotations

from sqlglot import exp

_PATTERN_ALIAS = "bqemu_pattern"


def rewrite_like_any_unnest(statement: exp.Expr) -> exp.Expr:
    """Rewrite each ``LIKE ANY UNNEST(…)`` of *statement* in place and return it."""
    for like in reversed(list(statement.find_all(exp.Like))):
        quantifier = like.expression
        if not isinstance(quantifier, exp.Any) or not isinstance(quantifier.this, exp.Unnest):
            continue
        patterns = quantifier.this.copy()
        patterns.set("alias", exp.TableAlias(columns=[exp.to_identifier(_PATTERN_ALIAS)]))
        search = (
            exp.Select(expressions=[exp.Literal.number(1)])
            .from_(patterns)
            .where(exp.Like(this=like.this.copy(), expression=exp.column(_PATTERN_ALIAS)))
        )
        like.replace(exp.Exists(this=search))
    return statement


__all__ = ["rewrite_like_any_unnest"]
