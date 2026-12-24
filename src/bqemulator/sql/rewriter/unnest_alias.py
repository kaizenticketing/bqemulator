"""Rewrite for an ``UNNEST`` alias that is also a column of a joined table.

In BigQuery ``UNNEST(ids) AS organisation_id`` makes ``organisation_id``
a name for the element, and that name wins over a column of the same
name in a table joined to it::

    FROM UNNEST(ids) AS organisation_id
    INNER JOIN organisations AS o ON o.id = organisation_id

SQLGlot renders the element as a column, ``UNNEST(ids) AS
_t0(organisation_id)``, and DuckDB then reports an ambiguous reference
when ``o`` has a column ``organisation_id``. Giving the ``UNNEST`` a
table alias of its own, and qualifying each reference to the element
with it, keeps BigQuery's resolution.

Only references in the select that owns the ``UNNEST`` are qualified. A
nested select resolves a name in its own tables first, in both engines.
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlglot import exp

_ALIAS_PREFIX = "bqemu_unnest_"


def rewrite_unnest_aliases(statement: exp.Expr) -> exp.Expr:
    """Qualify the ``UNNEST`` element references of *statement* in place and return it."""
    for select in statement.find_all(exp.Select):
        if not select.args.get("joins"):
            continue
        aliases = _name_unnest_sources(select)
        for column in list(_own_columns(select)) if aliases else []:
            alias = aliases.get(column.name.lower())
            if alias is not None and not column.table:
                column.set("table", exp.to_identifier(alias))
    return statement


def _name_unnest_sources(select: exp.Select) -> dict[str, str]:
    """Give each ``UNNEST`` source of *select* a table alias; return them by element name."""
    from_ = select.args.get("from_")
    sources = [from_.this] if from_ is not None else []
    sources += [join.this for join in select.args["joins"]]
    aliases: dict[str, str] = {}
    for source in sources:
        alias = source.args.get("alias") if isinstance(source, exp.Unnest) else None
        if alias is None or alias.this is not None or len(alias.columns) != 1:
            continue
        element = alias.columns[0].name
        aliases[element.lower()] = f"{_ALIAS_PREFIX}{element}"
        alias.set("this", exp.to_identifier(aliases[element.lower()]))
    return aliases


def _own_columns(select: exp.Select) -> Iterator[exp.Column]:
    """Yield the column references of *select*, without those of a nested select."""
    for node in select.walk(prune=lambda n: isinstance(n, exp.Query) and n is not select):
        if isinstance(node, exp.Column):
            yield node


__all__ = ["rewrite_unnest_aliases"]
