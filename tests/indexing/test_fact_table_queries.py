import sqlite3

import pytest

from indexing.fact_table import Fact, FactTableStore


@pytest.fixture
def store(tmp_path):
    s = FactTableStore(db_path=str(tmp_path / "test_facts.db"))
    s.ingest_facts("doc.pdf", None, "h1", [Fact(entity="total_assets", value="100")])
    return s


def _count(store) -> int:
    return store.query("SELECT COUNT(*) AS n FROM facts")[0]["n"]


def test_select_with_bound_params(store):
    rows = store.query("SELECT value FROM facts WHERE entity LIKE ?", ("%assets%",))
    assert rows == [{"value": "100"}]


@pytest.mark.parametrize("sql", [
    "UPDATE facts SET entity = 'Hacked'",
    "DROP TABLE facts",
    "INSERT INTO facts (entity) VALUES ('Malicious')",
    "SELECT 1; DROP TABLE facts",
])
def test_non_select_rejected(store, sql):
    with pytest.raises(ValueError, match="QueryRejectedError"):
        store.query(sql)
    assert _count(store) == 1


@pytest.mark.parametrize("action", [
    sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
    sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_PRAGMA,
])
def test_authorizer_denies_everything_but_reads(action):
    # Second layer: even if a write got past the SELECT shape check,
    # SQLite itself refuses to run it.
    assert FactTableStore._read_only_authorizer(action) == sqlite3.SQLITE_DENY
    assert FactTableStore._read_only_authorizer(sqlite3.SQLITE_SELECT) == sqlite3.SQLITE_OK
    assert FactTableStore._read_only_authorizer(sqlite3.SQLITE_READ) == sqlite3.SQLITE_OK


def test_pragma_via_select_is_denied(store):
    # Passes the shape check (single statement starting with SELECT), so this
    # is stopped by the authorizer.
    with pytest.raises(ValueError, match="QueryRejectedError"):
        store.query("SELECT * FROM pragma_table_info('facts')")


def test_store_still_writable_after_query(store):
    store.query("SELECT * FROM facts")
    store.ingest_facts("doc.pdf", None, "h2", [Fact(entity="equity", value="5")])
    assert _count(store) == 2
