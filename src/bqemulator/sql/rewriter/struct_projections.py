"""Rewrites for struct-valued projections: ``SELECT AS STRUCT`` and ``a.b.*``.

SQLGlot transpiles ``SELECT AS STRUCT <list>`` to a projection of one
DuckDB struct literal, ``SELECT {'name': value, …}``. Two shapes do not
survive that:

* **A star in the list** (``SELECT AS STRUCT t.*``, with or without
  ``EXCEPT``). A struct literal needs one name per value, so the star
  cannot be an entry.
* **An ``ORDER BY`` that names a field**
  (``SELECT DISTINCT AS STRUCT x AS value … ORDER BY value``). Once
  ``value`` is a key inside the literal, no column has that name.

Both are read from a derived table instead. DuckDB's reference to a
table alias is a struct of the table's columns, so the list keeps its
names, its stars, and its order::

    (SELECT AS STRUCT s.* FROM … AS s ORDER BY s.at LIMIT 1)
    → (SELECT bqemu_row FROM (SELECT s.* FROM … LIMIT 1) AS bqemu_row)

A select without a ``FROM`` clause reads a row of the enclosing query,
and DuckDB does not expand a star there. It collapses to a struct that
unpacks the star in place::

    (SELECT AS STRUCT t.* EXCEPT (a)) → {…: *COLUMNS(t.* EXCLUDE (a))}

``a.b.*`` expands the fields of the struct column ``b`` of ``a``.
DuckDB's parser accepts one qualifier before a star, so the projection
becomes ``UNNEST(a.b)``, which expands a struct into one column per
field.
"""

from __future__ import annotations

from sqlglot import exp

#: Alias of the derived table whose row becomes the struct.
_ROW_ALIAS = "bqemu_row"


def rewrite_struct_projections(statement: exp.Expr) -> exp.Expr:
    """Rewrite *statement*'s struct-valued projections in place and return it."""
    # Reversed pre-order visits a nested select before the one around it.
    for select in reversed(list(statement.find_all(exp.Select))):
        _rewrite_nested_struct_stars(select)
        if (select.args.get("kind") or "").upper() == "STRUCT":
            _rewrite_select_as_struct(select)
    return statement


def _rewrite_select_as_struct(select: exp.Select) -> None:
    """Rewrite one ``SELECT AS STRUCT`` when a struct literal cannot express it."""
    parent = select.parent
    if isinstance(parent, exp.Subquery) and isinstance(parent.parent, exp.From | exp.Join):
        # A table of structs: its fields are the columns of the derived table.
        select.set("kind", None)
        return
    if not isinstance(parent, exp.Subquery | exp.Array):
        # The outermost select of a query: its row is the result, not a value.
        return
    has_star = any(projection.is_star for projection in select.expressions)
    if select.args.get("from_") is None:
        if has_star and isinstance(parent, exp.Subquery):
            parent.replace(_struct_with_stars(select.expressions))
        return
    if has_star or _orders_by_projected_name(select):
        _read_from_derived_table(select)


def _struct_with_stars(projections: list[exp.Expression]) -> exp.Struct:
    """Return a struct of *projections* that unpacks each star into its columns."""
    fields: list[exp.Expression] = []
    for projection in projections:
        if projection.is_star:
            fields.append(exp.Columns(this=projection.copy(), unpack=True))
        elif isinstance(projection, exp.Alias):
            fields.append(
                exp.PropertyEQ(this=projection.args["alias"].copy(), expression=projection.this)
            )
        else:
            fields.append(projection.copy())
    return exp.Struct(expressions=fields)


def _orders_by_projected_name(select: exp.Select) -> bool:
    """Whether the ``ORDER BY`` reads a name that the projection list defines."""
    order = select.args.get("order")
    if order is None:
        return False
    names = {
        projection.alias.lower()
        for projection in select.expressions
        if isinstance(projection, exp.Alias)
    }
    return any(
        not column.table and column.name.lower() in names for column in order.find_all(exp.Column)
    )


def _read_from_derived_table(select: exp.Select) -> None:
    """Replace *select* with a select of the row of *select* as a derived table."""
    inner = select.copy()
    inner.set("kind", None)
    row = exp.Select(expressions=[exp.column(_ROW_ALIAS)])
    select.replace(row.from_(exp.alias_(inner.subquery(), _ROW_ALIAS, table=True)))


def _rewrite_nested_struct_stars(select: exp.Select) -> None:
    """Replace each ``a.b.*`` projection of *select* with ``UNNEST(a.b)``."""
    tables = {(table.db, table.name) for table in select.find_all(exp.Table)}
    for projection in list(select.expressions):
        if not _is_nested_struct_star(projection, tables):
            continue
        path = [part.copy() for part in projection.parts[:-1]]
        struct: exp.Expression = exp.Column(this=path[-1], table=path[-2])
        if len(path) > 2:  # noqa: PLR2004 — a struct inside a struct column
            struct = exp.Dot.build([exp.Column(this=path[1], table=path[0]), *path[2:]])
        projection.replace(exp.Anonymous(this="UNNEST", expressions=[struct]))


def _is_nested_struct_star(projection: exp.Expression, tables: set[tuple[str, str]]) -> bool:
    """Whether *projection* is ``a.b.*`` where ``a.b`` is not a ``dataset.table`` source."""
    if not isinstance(projection, exp.Column) or not projection.args.get("db"):
        return False
    star = projection.this
    if not isinstance(star, exp.Star) or star.args.get("except_") or star.args.get("replace"):
        return False
    return (projection.db, projection.table) not in tables


__all__ = ["rewrite_struct_projections"]
