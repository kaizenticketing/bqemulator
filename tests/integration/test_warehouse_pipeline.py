"""Integration tests: a warehouse that is migrated, appended to, compacted, and read.

Each test runs against a live server. The SQL has the shape a
warehouse pipeline uses: ``ALTER TABLE`` with several columns, table
functions made under a default dataset, Arrow appends on one long-lived
connection, and a ``MERGE`` from a staging table.
"""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
import io
from typing import Any

import grpc
import pyarrow as pa
import pyarrow.ipc
import pytest

from bqemulator.server import EmulatorServer

pytestmark = pytest.mark.integration

_PROJECT = "warehouse"
_DATASET = "dw"
_WRITE = "/google.cloud.bigquery.storage.v1.BigQueryWrite/AppendRows"
_STREAM = f"projects/{_PROJECT}/datasets/{_DATASET}/tables/orders_staging/streams/_default"

_TABLE = """
CREATE TABLE orders_staging (
  id STRING NOT NULL,
  tz STRING,
  value NUMERIC,
  lines ARRAY<STRUCT<code STRING, amount NUMERIC>>,
  at TIMESTAMP
)
"""
_LINE = pa.struct([("code", pa.string()), ("amount", pa.decimal128(38, 9))])
_FIELDS: dict[str, pa.DataType] = {
    "id": pa.string(),
    "tz": pa.string(),
    "value": pa.decimal128(38, 9),
    "lines": pa.list_(_LINE),
    "at": pa.timestamp("us", tz="UTC"),
}


@pytest.fixture
def client(bqemu_server: EmulatorServer) -> Iterator[Any]:
    """A client whose jobs all have the dataset as their default."""
    from google.api_core.client_options import ClientOptions
    from google.auth.credentials import AnonymousCredentials
    from google.cloud import bigquery

    dataset = f"{_PROJECT}.{_DATASET}"
    bq = bigquery.Client(
        project=_PROJECT,
        credentials=AnonymousCredentials(),
        client_options=ClientOptions(api_endpoint=bqemu_server.rest_url),
        default_query_job_config=bigquery.QueryJobConfig(default_dataset=dataset),
    )
    bq.create_dataset(_DATASET)
    try:
        yield bq
    finally:
        bq.delete_dataset(_DATASET, delete_contents=True, not_found_ok=True)


def _run(client: Any, sql: str) -> list[dict[str, Any]]:
    return [dict(row) for row in client.query(sql).result()]


def _message(rows: pa.Table, *, first: bool) -> Any:
    """An append request; only the first of a connection names the stream and the schema."""
    from google.cloud.bigquery_storage_v1 import types

    header = io.BytesIO()
    pa.ipc.new_stream(header, rows.schema).close()
    schema = header.getvalue()[:-8]
    body = io.BytesIO()
    with pa.ipc.new_stream(body, rows.schema) as writer:
        writer.write_table(rows)
    data = types.AppendRowsRequest.ArrowData(
        rows=types.ArrowRecordBatch(serialized_record_batch=body.getvalue()[len(schema) :]),
    )
    if not first:
        return types.AppendRowsRequest(arrow_rows=data)
    data.writer_schema = types.ArrowSchema(serialized_schema=schema)
    return types.AppendRowsRequest(write_stream=_STREAM, arrow_rows=data)


def _append(server: EmulatorServer, *tables: pa.Table) -> list[Any]:
    """Append each table with a request of its own, on one connection."""
    from google.cloud.bigquery_storage_v1 import types

    requests = [_message(table, first=index == 0) for index, table in enumerate(tables)]
    with grpc.insecure_channel(server.grpc_endpoint) as channel:
        call = channel.stream_stream(_WRITE)
        return [
            types.AppendRowsResponse.deserialize(response)
            for response in call(types.AppendRowsRequest.serialize(r) for r in requests)
        ]


def _rows(columns: dict[str, Any], **types_by_name: pa.DataType) -> pa.Table:
    fields = _FIELDS | types_by_name
    return pa.table({name: pa.array(values, fields[name]) for name, values in columns.items()})


def test_migrate_append_compact_and_read(client: Any, bqemu_server: EmulatorServer) -> None:
    _run(client, _TABLE)
    _run(client, "ALTER TABLE orders_staging ADD COLUMN a STRING, ADD COLUMN b NUMERIC")
    names = [field.name for field in client.get_table(f"{_DATASET}.orders_staging").schema]
    assert names == ["id", "tz", "value", "lines", "at", "a", "b"]

    first = _rows({"id": ["o1"], "value": [Decimal("1.123456789")], "lines": [[{"code": "x"}]]})
    second = _rows(
        {"id": ["o1"], "value": [Decimal("2.5")], "lines": [[{"code": "y"}, {"code": "x"}]]}
    )
    assert [r.error.code for r in _append(bqemu_server, first, second)] == [0, 0]

    _run(client, f"CREATE TABLE {_DATASET}.orders AS SELECT * FROM orders_staging WHERE FALSE")
    _run(
        client,
        "MERGE orders AS t USING (SELECT * FROM orders_staging WHERE value > 2) AS s "
        "ON t.id = s.id WHEN NOT MATCHED THEN "
        "INSERT (id, value, lines) VALUES (s.id, s.value, s.lines)",
    )
    _run(
        client,
        f"""
        CREATE OR REPLACE TABLE FUNCTION `{_DATASET}.read_orders`(codes ARRAY<STRING>) AS (
          -- it's the reader; one row per order
          SELECT
            o.id,
            ARRAY(SELECT DISTINCT AS STRUCT l.code AS value
              FROM UNNEST(o.lines) AS l ORDER BY value) AS found
          FROM `{_DATASET}.orders` AS o
          WHERE EXISTS(SELECT 1 FROM UNNEST(o.lines) AS l
            WHERE UPPER(l.code) LIKE ANY UNNEST(ARRAY(SELECT UPPER(c) FROM UNNEST(codes) AS c)))
          -- last
        )
        """,
    )
    rows = _run(client, f"SELECT * FROM {_DATASET}.read_orders(['X%'])")
    assert rows == [{"id": "o1", "found": [{"value": "x"}, {"value": "y"}]}]


@pytest.mark.parametrize(
    ("rows", "message", "is_extra_field"),
    [
        (_rows({"id": ["a"], "new": ["x"]}, new=pa.string()), "extra fields: 'new'", True),
        (
            _rows(
                {"id": ["a"], "lines": [[{"code": "x", "z": 1}]]},
                lines=pa.list_(pa.struct([("code", pa.string()), ("z", pa.int64())])),
            ),
            "extra fields: 'lines.z'",
            True,
        ),
        (_rows({"id": [1]}, id=pa.int64()), "'id' has Arrow type int64", False),
        (_rows({"id": ["a"], "value": [1.5]}, value=pa.float64()), "'value' has Arrow", False),
        (_rows({"id": ["a", None]}), "'id' is REQUIRED", False),
        (_rows({"tz": ["UTC"]}), "'id' is REQUIRED", False),
    ],
)
def test_append_that_does_not_fit_the_table_is_refused(
    client: Any,
    bqemu_server: EmulatorServer,
    rows: pa.Table,
    message: str,
    is_extra_field: bool,
) -> None:
    from google.cloud.bigquery_storage_v1 import types

    _run(client, _TABLE)
    (response,) = _append(bqemu_server, rows)

    assert response.error.code == grpc.StatusCode.INVALID_ARGUMENT.value[0]
    assert message in response.error.message
    codes = []
    for detail in response.error.details:
        storage_error = types.StorageError.pb()()
        detail.Unpack(storage_error)
        codes.append(storage_error.code)
    extra = types.StorageError.StorageErrorCode.SCHEMA_MISMATCH_EXTRA_FIELDS
    assert codes == ([extra] if is_extra_field else [])
    assert _run(client, "SELECT id FROM orders_staging") == []


def test_append_may_leave_out_nullable_columns(client: Any, bqemu_server: EmulatorServer) -> None:
    _run(client, _TABLE)
    (response,) = _append(bqemu_server, _rows({"id": ["a"]}))
    assert response.error.code == 0
    assert _run(client, "SELECT id, tz FROM orders_staging") == [{"id": "a", "tz": None}]


def test_synchronous_query_reads_the_default_dataset(
    client: Any, bqemu_server: EmulatorServer
) -> None:
    """``jobs.query`` carries ``defaultDataset`` at the top level of its body."""
    import requests

    _run(client, _TABLE)
    response = requests.post(
        f"{bqemu_server.rest_url}/bigquery/v2/projects/{_PROJECT}/queries",
        json={
            "query": "SELECT COUNT(*) AS n FROM orders_staging",
            "defaultDataset": {"datasetId": _DATASET},
            "useLegacySql": False,
        },
        timeout=10,
    )
    assert response.json().get("rows") == [{"f": [{"v": "0"}]}], response.text
