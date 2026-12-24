"""Unit tests for :mod:`bqemulator.streaming.arrow_schema_check`."""

from __future__ import annotations

import pyarrow as pa
import pytest

from bqemulator.streaming.arrow_schema_check import (
    ExtraFieldsError,
    check_rows,
    check_writer_schema,
)

pytestmark = pytest.mark.unit


def _column(name: str, arrow_type: pa.DataType, bq_type: str, *, nullable: bool = True) -> pa.Field:
    return pa.field(name, arrow_type, nullable=nullable, metadata={"bq_type": bq_type})


_ITEM = pa.struct([_column("code", pa.string(), "STRING"), _column("n", pa.int64(), "INT64")])
_TABLE = pa.schema(
    [
        _column("id", pa.string(), "STRING", nullable=False),
        _column("items", pa.list_(_ITEM), "RECORD"),
        _column("tags", pa.list_(pa.string()), "STRING"),
    ],
)


def _accepts(bq_type: str, arrow_type: pa.DataType) -> bool:
    try:
        check_writer_schema(
            pa.schema([pa.field("v", arrow_type)]),
            pa.schema([_column("v", pa.string(), bq_type)]),
        )
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    ("bq_type", "arrow_type"),
    [
        ("BOOL", pa.bool_()),
        ("INT64", pa.int64()),
        ("INTEGER", pa.int16()),
        ("FLOAT64", pa.float32()),
        ("FLOAT", pa.float64()),
        ("NUMERIC", pa.decimal128(38, 9)),
        ("NUMERIC", pa.decimal128(10, 2)),
        ("BIGNUMERIC", pa.decimal256(76, 38)),
        ("STRING", pa.string()),
        ("STRING", pa.large_string()),
        ("STRING", pa.string_view()),
        ("JSON", pa.string()),
        ("GEOGRAPHY", pa.string()),
        ("BYTES", pa.binary()),
        ("BYTES", pa.binary_view()),
        ("DATE", pa.date32()),
        ("DATE", pa.int32()),
        ("DATE", pa.string()),
        ("TIME", pa.time64("us")),
        ("DATETIME", pa.timestamp("us")),
        ("TIMESTAMP", pa.timestamp("us", tz="UTC")),
        ("INTERVAL", pa.month_day_nano_interval()),
        ("INTERVAL", pa.string()),
        ("RANGE", pa.struct([("start", pa.date32()), ("end", pa.date32())])),
    ],
)
def test_accepts_the_documented_types(bq_type: str, arrow_type: pa.DataType) -> None:
    assert _accepts(bq_type, arrow_type)


@pytest.mark.parametrize(
    ("bq_type", "arrow_type"),
    [
        ("BOOL", pa.int64()),
        ("INT64", pa.string()),
        ("INT64", pa.float64()),
        ("FLOAT64", pa.int64()),
        ("NUMERIC", pa.float64()),
        ("NUMERIC", pa.decimal128(38, 12)),
        ("NUMERIC", pa.decimal128(38, 2)),
        ("STRING", pa.int64()),
        ("BYTES", pa.string()),
        ("DATE", pa.timestamp("us")),
        ("DATETIME", pa.timestamp("us", tz="UTC")),
        ("DATETIME", pa.timestamp("ms")),
        ("TIMESTAMP", pa.timestamp("us")),
        ("TIMESTAMP", pa.timestamp("ns", tz="UTC")),
        ("TIMESTAMP", pa.timestamp("us", tz="Europe/London")),
        ("INTERVAL", pa.int64()),
        ("RANGE", pa.string()),
        ("RECORD", pa.string()),
    ],
)
def test_rejects_other_types(bq_type: str, arrow_type: pa.DataType) -> None:
    assert not _accepts(bq_type, arrow_type)


def test_names_every_extra_field_at_any_depth() -> None:
    writer = pa.schema(
        [
            ("id", pa.string()),
            ("extra", pa.int64()),
            ("items", pa.list_(pa.struct([("code", pa.string()), ("z", pa.int64())]))),
        ],
    )
    with pytest.raises(ExtraFieldsError, match=r"'extra', 'items\.z'") as error:
        check_writer_schema(writer, _TABLE)
    assert error.value.fields == ["extra", "items.z"]


def test_checks_the_type_of_a_nested_field() -> None:
    writer = pa.schema([("items", pa.list_(pa.struct([("n", pa.string())])))])
    with pytest.raises(ValueError, match=r"'items\.n' has Arrow type string"):
        check_writer_schema(writer, _TABLE)


def test_a_repeated_column_needs_a_list() -> None:
    with pytest.raises(ValueError, match="REPEATED STRING"):
        check_writer_schema(pa.schema([("tags", pa.string())]), _TABLE)


def test_fields_may_be_left_out() -> None:
    writer = pa.schema([("id", pa.string()), ("items", pa.list_(pa.struct([("n", pa.int64())])))])
    check_writer_schema(writer, _TABLE)


def test_a_required_column_takes_no_null() -> None:
    with pytest.raises(ValueError, match="'id' is REQUIRED"):
        check_rows(pa.table({"id": pa.array(["a", None])}), _TABLE)


def test_a_required_column_cannot_be_left_out() -> None:
    with pytest.raises(ValueError, match="'id' is REQUIRED"):
        check_rows(pa.table({"tags": pa.array([["x"]])}), _TABLE)


def test_a_repeated_column_takes_an_empty_list_and_no_null() -> None:
    check_rows(pa.table({"id": ["a"], "tags": pa.array([[]], pa.list_(pa.string()))}), _TABLE)
    with pytest.raises(ValueError, match="'tags' is REPEATED"):
        check_rows(pa.table({"id": ["a"], "tags": pa.array([None], pa.list_(pa.string()))}), _TABLE)
