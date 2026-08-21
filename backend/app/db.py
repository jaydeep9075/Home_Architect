"""Database engine/session plumbing.

Owns the SQLAlchemy engine and session factory for Postgres (with the
``pgvector`` extension enabled). Schema/model definitions live with the
modules that need them; this file only wires connectivity.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def get_engine() -> Engine:
	"""Return a cached SQLAlchemy engine for the configured database URL."""
	global _ENGINE
	if _ENGINE is None:
		settings = get_settings()
		_ENGINE = create_engine(settings.database_url, future=True, pool_pre_ping=True)
	return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
	"""Return a cached sessionmaker bound to the shared engine."""
	global _SESSION_FACTORY
	if _SESSION_FACTORY is None:
		_SESSION_FACTORY = sessionmaker(bind=get_engine(), autoflush=False, future=True)
	return _SESSION_FACTORY


@contextmanager
def session_scope() -> Iterator[Session]:
	"""Yield a database session and ensure it is closed afterwards."""
	session = get_session_factory()()
	try:
		yield session
	finally:
		session.close()
