"""
Test support: a real PostgreSQL for the database tests, and a few helpers. conftest.py makes the fixtures known.

The tests need TEST_DATABASE_URL. Without it they are skipped with a message, except in GitHub Actions, where they fail.
Each test file works in a schema of its own, with a random name, and deletes it at the end.
"""
import os
import uuid
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from case_store import CaseStore, connect
from case_tables import approval_limits, case_steps, metadata
from conftest import require_tag

HERE = Path(__file__).resolve().parent
NEWEST = "0009"                                 # the last migration
TABLES = {"alembic_version", *metadata.tables}


def _problem() -> str | None:
    """Why the database tests cannot run here, or None. The address is never repeated: it holds a password."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        return "the database tests need PostgreSQL: set TEST_DATABASE_URL to an empty test database"
    if sa.make_url(url).host not in ("localhost", "127.0.0.1", "::1"):
        return "TEST_DATABASE_URL must be on this computer"
    try:
        with connect(url).connect():
            return None
    except sa.exc.OperationalError:
        return "PostgreSQL did not answer at TEST_DATABASE_URL (is it running, and is the password right?)"


@pytest.fixture(scope="module")
def schema():
    require_tag(_problem(), os.environ)         # skips here, fails in CI
    name = f"test_{uuid.uuid4().hex[:12]}"
    admin = connect(os.environ["TEST_DATABASE_URL"])
    with admin.begin() as db:
        db.execute(sa.text(f"CREATE SCHEMA {name}"))
    yield name
    with admin.begin() as db:
        db.execute(sa.text(f"DROP SCHEMA {name} CASCADE"))
    admin.dispose()


def _alembic(database: sa.Engine, *steps: tuple[Any, str]) -> None:
    config = Config(str(HERE / "alembic.ini"))
    for step, target in steps:
        with database.connect() as connection:
            config.attributes["connection"] = connection
            step(config, target)
            connection.commit()


@pytest.fixture
def database(schema):
    """Empty tables, made by the migrations. They are made again only if the test before left them changed.
    The history of the approval limit cannot be emptied, and that rule is never switched off: after a test that changed
    the limit, the whole test schema is made again."""
    found = connect(os.environ["TEST_DATABASE_URL"], schema)
    whole = _tables(found) == TABLES
    with found.begin() as db:
        if (whole and db.scalar(sa.text("SELECT version_num FROM alembic_version")) == NEWEST
                and _first_limit_only(db)):
            emptied = ", ".join(name for name in metadata.tables if name != approval_limits.name)
            db.execute(sa.text(f"TRUNCATE {emptied} RESTART IDENTITY"))
        else:
            whole = False
            db.execute(sa.text(f"DROP SCHEMA {schema} CASCADE"))
            db.execute(sa.text(f"CREATE SCHEMA {schema}"))
    if not whole:
        _alembic(found, (command.upgrade, "head"))
    yield found
    found.dispose()


@pytest.fixture
def store(database):
    return CaseStore(database)


def _first_limit_only(db: sa.Connection) -> bool:
    """Whether the limit is as the migration made it, with its rule against changes."""
    kept = db.scalar(sa.text("SELECT count(*) FROM pg_trigger WHERE tgrelid = 'approval_limits'::regclass"
                             " AND tgname = 'approval_limits_are_kept' AND tgenabled = 'O'"))
    rows = db.execute(sa.select(approval_limits.c.id, approval_limits.c.old_rupees, approval_limits.c.new_rupees)).all()
    return kept == 1 and [tuple(row) for row in rows] == [(1, None, 5000)]


def _tables(database: sa.Engine) -> set[str]:
    return set(sa.inspect(database).get_table_names())


def _rows(database: sa.Engine, table: sa.Table = case_steps) -> list[dict[str, Any]]:
    with database.begin() as db:
        return [dict(r) for r in db.execute(sa.select(table).order_by(table.c.id)).mappings()]
