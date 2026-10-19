from sqlalchemy import create_engine

from app.config import get_database_url

# pool_pre_ping checks a pooled connection before use, so a restarted database
# does not hand the app a dead socket.
engine = create_engine(get_database_url(), pool_pre_ping=True)
