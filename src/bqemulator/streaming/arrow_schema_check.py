"""Schema check for Arrow rows sent to the Storage Write API.

BigQuery accepts an Arrow append only when the writer schema fits the
table: every field exists in the table, and every field has an Arrow
type that BigQuery documents for the column's type
(https://cloud.google.com/bigquery/docs/supported-data-types). It never
creates a column, and it converts no other type.

The check compares the writer schema with the table's Arrow schema, in
which each field carries its BigQuery type as ``bq_type`` metadata. It
follows ``RECORD`` columns into their nested fields. A field the table
lacks raises :class:`ExtraFieldsError`, which the servicer reports as
``SCHEMA_MISMATCH_EXTRA_FIELDS``. Any other mismatch is a
:class:`ValueError`.

Google documents no Arrow type for ``TIME``. The check accepts Arrow's
time types for it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pyarrow as pa
import pyarrow.types as pat

_NUMERIC_SCALE = 9
_NUMERIC_INTEGER_DIGITS = 29
_UTC_NAMES = frozenset({"utc", "etc/utc", "+00:00"})


class ExtraFieldsError(ValueError):
    """The writer schema has fields that the table does not have."""

    def __init__(self, fields: list[str]) -> None:
        """Build the message from the dotted paths of the extra *fields*."""
        names = ", ".join(f"'{field}'" for field in fields)
        super().__init__(
            f"Input schema has more fields than BigQuery schema, extra fields: {names}",
        )
        self.fields = fields


def check_writer_schema(writer: pa.Schema, table: pa.Schema) -> None:
    """Raise unless rows of the *writer* schema fit *table*.

    Raises:
        ExtraFieldsError: If *writer* has a field, at any depth, that
            *table* lacks.
        ValueError: If a field's Arrow type is not one BigQuery accepts
            for the column.
    """
    extra: list[str] = []
    _check_fields(writer, {field.name: field for field in table}, "", extra)
    if extra:
        raise ExtraFieldsError(extra)


def check_rows(rows: pa.Table, table: pa.Schema) -> None:
    """Raise :class:`ValueError` for a ``NULL`` that a column of *table* cannot hold.

    A ``REQUIRED`` column takes no ``NULL``, whether it is sent or left
    out. A ``REPEATED`` column takes an empty list in its place.
    """
    for field in table:
        is_sent = field.name in rows.column_names
        nulls = rows.column(field.name).null_count if is_sent else rows.num_rows
        if not nulls:
            continue
        if not field.nullable:
            raise ValueError(f"Field '{field.name}' is REQUIRED and cannot be NULL")
        if is_sent and _is_list(field.type):
            raise ValueError(
                f"Field '{field.name}' is REPEATED: send an empty list in place of NULL",
            )


def _check_fields(
    writer: Iterable[pa.Field],
    columns: dict[str, pa.Field],
    prefix: str,
    extra: list[str],
) -> None:
    """Check the fields of one level, and append the paths of unknown ones to *extra*."""
    for field in writer:
        path = f"{prefix}{field.name}"
        column = columns.get(field.name)
        if column is None:
            extra.append(path)
        else:
            _check_field(field.type, column, path, extra)


def _check_field(sent: pa.DataType, column: pa.Field, path: str, extra: list[str]) -> None:
    """Check one field's Arrow type against the *column* it goes to."""
    bq_type = (column.metadata or {}).get(b"bq_type", b"").decode()
    expected = column.type
    if _is_list(expected):
        if not _is_list(sent):
            raise _type_error(path, sent, f"REPEATED {bq_type}")
        sent, expected = sent.value_type, expected.value_type
    if bq_type in ("RECORD", "STRUCT"):
        if not pat.is_struct(sent):
            raise _type_error(path, sent, bq_type)
        _check_fields(sent, {field.name: field for field in expected}, f"{path}.", extra)
        return
    accepts = _ACCEPTED_TYPES.get(bq_type)
    if accepts is not None and not accepts(sent):
        raise _type_error(path, sent, bq_type)


def _type_error(path: str, sent: pa.DataType, bq_type: str) -> ValueError:
    return ValueError(f"Field '{path}' has Arrow type {sent}, which BigQuery {bq_type} rejects")


def _is_list(data_type: pa.DataType) -> bool:
    return bool(pat.is_list(data_type) or pat.is_large_list(data_type))


def _is_text(data_type: pa.DataType) -> bool:
    return bool(
        pat.is_string(data_type) or pat.is_large_string(data_type) or pat.is_string_view(data_type)
    )


def _is_bytes(data_type: pa.DataType) -> bool:
    return bool(
        pat.is_binary(data_type) or pat.is_large_binary(data_type) or pat.is_binary_view(data_type)
    )


def _is_float(data_type: pa.DataType) -> bool:
    return bool(pat.is_float32(data_type) or pat.is_float64(data_type))


def _is_numeric(data_type: pa.DataType) -> bool:
    return bool(
        pat.is_decimal128(data_type)
        and data_type.scale <= _NUMERIC_SCALE
        and data_type.precision - data_type.scale <= _NUMERIC_INTEGER_DIGITS
    )


def _is_timestamp(data_type: pa.DataType) -> bool:
    return bool(
        pat.is_timestamp(data_type)
        and data_type.unit == "us"
        and (data_type.tz or "").lower() in _UTC_NAMES
    )


def _is_datetime(data_type: pa.DataType) -> bool:
    return bool(pat.is_timestamp(data_type) and data_type.unit == "us" and data_type.tz is None)


def _is_date(data_type: pa.DataType) -> bool:
    return bool(pat.is_date32(data_type) or pat.is_int32(data_type) or _is_text(data_type))


def _is_interval(data_type: pa.DataType) -> bool:
    return bool(pat.is_interval(data_type) or _is_text(data_type))


#: BigQuery type → whether BigQuery accepts an Arrow type for it. Both the
#: standard and the REST spelling of a type are listed, as the catalog holds
#: either.
_ACCEPTED_TYPES: dict[str, Callable[[pa.DataType], bool]] = {
    "BOOL": pat.is_boolean,
    "BOOLEAN": pat.is_boolean,
    "INT64": pat.is_integer,
    "INTEGER": pat.is_integer,
    "FLOAT64": _is_float,
    "FLOAT": _is_float,
    "NUMERIC": _is_numeric,
    "BIGNUMERIC": pat.is_decimal,
    "STRING": _is_text,
    "JSON": _is_text,
    "GEOGRAPHY": _is_text,
    "BYTES": _is_bytes,
    "DATE": _is_date,
    "TIME": pat.is_time,
    "DATETIME": _is_datetime,
    "TIMESTAMP": _is_timestamp,
    "INTERVAL": _is_interval,
    "RANGE": pat.is_struct,
}


__all__ = ["ExtraFieldsError", "check_rows", "check_writer_schema"]
