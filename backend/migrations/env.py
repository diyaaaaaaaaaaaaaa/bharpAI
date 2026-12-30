"""Connects Alembic to the database in DATABASE_URL. A test can hand over its own connection instead."""
from alembic import context
from dotenv import load_dotenv

from case_store import connect
from case_tables import metadata


def _migrate(connection) -> None:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()


given = context.config.attributes.get("connection")
if context.is_offline_mode():
    raise SystemExit("Only a real database is supported (no --sql).")
if given is not None:
    _migrate(given)
else:
    load_dotenv()
    with connect().connect() as connection:
        _migrate(connection)
