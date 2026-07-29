"""
db/database.py — SQLAlchemy engine, session factory, and schema bootstrap.

Uses SQLite by default for local single-user mode.  Override DATABASE_URL
for PostgreSQL in production multi-user deployments.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from ..config import AppConfig


_engine = None
_SessionFactory = None


def init_db(config: AppConfig) -> None:
    """Create the engine and session factory.  Must be called once at startup."""
    global _engine, _SessionFactory

    connect_args = {}
    if config.database.url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    _engine = create_engine(
        config.database.url,
        echo=config.database.echo,
        connect_args=connect_args,
        pool_pre_ping=True,
    )

    # Enable WAL mode for SQLite for better concurrent read performance
    if config.database.url.startswith("sqlite"):
        @event.listens_for(_engine, "connect")
        def _set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    _SessionFactory = sessionmaker(bind=_engine, expire_on_commit=False)


def create_tables() -> None:
    """Create all ORM-mapped tables (idempotent)."""
    from .models import Base
    if _engine is None:
        raise RuntimeError("call init_db() before create_tables()")
    Base.metadata.create_all(_engine)


def get_engine():
    if _engine is None:
        raise RuntimeError("call init_db() before get_engine()")
    return _engine


@contextmanager
def get_session() -> Iterator[Session]:
    """Provide a transactional session scope."""
    if _SessionFactory is None:
        raise RuntimeError("call init_db() before get_session()")
    session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
