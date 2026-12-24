"""Rewrite that gives ``NUMERIC`` and ``BIGNUMERIC`` types an explicit scale.

BigQuery's bare ``NUMERIC`` has 38 digits, 9 of them after the decimal
point. SQLGlot renders it as DuckDB's bare ``DECIMAL``, which is
``DECIMAL(18, 3)``, so a column or a cast would round to 3 decimal
places. Each bare type is written out:

* ``NUMERIC`` → ``DECIMAL(38, 9)``
* ``BIGNUMERIC`` → ``DECIMAL(38, 10)`` — DuckDB stops at 38 digits, and a
  scale above 9 marks the value as ``BIGNUMERIC`` on the wire (see
  :mod:`~bqemulator.sql.rewriter.numeric_literals`).

A type with its own parameters, ``NUMERIC(10, 2)``, is not touched.
"""

from __future__ import annotations

from sqlglot import exp

_PRECISION = 38
_SCALE_BY_TYPE = {exp.DType.DECIMAL: 9, exp.DType.BIGDECIMAL: 10}


def rewrite_numeric_types(statement: exp.Expr) -> exp.Expr:
    """Write out the scale of each bare decimal type of *statement* in place."""
    for data_type in statement.find_all(exp.DataType):
        scale = _SCALE_BY_TYPE.get(data_type.this)
        if scale is None or data_type.expressions:
            continue
        data_type.set("this", exp.DType.DECIMAL)
        data_type.set(
            "expressions",
            [exp.DataTypeParam(this=exp.Literal.number(n)) for n in (_PRECISION, scale)],
        )
    return statement


__all__ = ["rewrite_numeric_types"]
