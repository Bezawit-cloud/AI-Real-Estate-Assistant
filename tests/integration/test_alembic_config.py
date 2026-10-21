from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = ROOT / "alembic.ini"


def test_alembic_is_configured_and_can_connect():
    ini_text = ALEMBIC_INI.read_text()

    # Secrets and URLs belong in .env, never in committed Alembic config.
    assert "change-me" not in ini_text
    url_lines = [
        line
        for line in ini_text.splitlines()
        if line.strip().startswith("sqlalchemy.url")
    ]
    assert url_lines, "alembic.ini must define sqlalchemy.url"
    assert all("://" not in line for line in url_lines)

    config = Config(str(ALEMBIC_INI))
    script = ScriptDirectory.from_config(config)
    assert Path(script.dir).resolve() == (ROOT / "app/db/migrations").resolve()

    # current connects to PostgreSQL and reads Alembic's revision table.
    command.current(config)
