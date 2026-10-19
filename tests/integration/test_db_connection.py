from sqlalchemy import text

from app.db.engine import engine


def test_database_connection():
    # Guard against accidentally substituting SQLite for PostgreSQL.
    assert engine.dialect.name == "postgresql"

    # SELECT 1 proves authentication and connectivity without touching a table.
    with engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar_one() == 1
