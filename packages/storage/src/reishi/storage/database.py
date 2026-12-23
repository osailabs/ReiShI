"""Dual SQLite/PostgreSQL database manager with 3-tier (+ admin) runtime role isolation."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any

import sqlalchemy as sa
import sqlglot
from sqlalchemy.engine import URL, Connection, Engine, make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlglot import exp

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import resolve_path
from reishi.storage.models import ReishiBase, SealedAuditBase


class DatabaseRole(StrEnum):
    """Canonical DB access roles mirroring `schemas/postgres/001_research_archive.sql`."""

    ORCHESTRATOR = "orchestrator"
    MCP_OPERATOR = "mcp_operator"
    MCP_READONLY = "mcp_readonly"
    HUMAN_ADMIN = "human_admin"


class RolePermissionError(PermissionError):
    """Raised when an ORM flush or SQL statement violates the active `DatabaseRole` policy."""


_SEALED_SCHEMA = "sealed_audit"
_OPERATOR_NO_DELETE_TABLES: frozenset[str] = frozenset({"experiments", "runs"})
_OPERATOR_NO_WRITE_TABLES: frozenset[str] = frozenset(
    {"frontier_anchors", "multiplier_waterfall"}
)

_READONLY_ALLOWED_EXPRESSIONS = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
    exp.Values,
)

_MUTATING_EXPRESSIONS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
)

_DDL_EXPRESSIONS = (
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
)

_SQL_COMMENT_RE = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_SQL_SINGLE_QUOTED_RE = re.compile(r"'(?:''|[^'])*'")
_WRITE_OR_DDL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|REPLACE|MERGE|UPSERT|CREATE|ALTER|DROP|TRUNCATE|"
    r"ATTACH|DETACH|VACUUM|REINDEX|GRANT|REVOKE|COPY|PRAGMA)\b",
    re.IGNORECASE,
)
_DDL_RE = re.compile(
    r"\b(CREATE|ALTER|DROP|TRUNCATE|ATTACH|DETACH|GRANT|REVOKE|PRAGMA)\b",
    re.IGNORECASE,
)
_ATTACH_RE = re.compile(r"\b(ATTACH|DETACH)\b", re.IGNORECASE)
_SEALED_IDENT_RE = re.compile(r"\bsealed_audit\b", re.IGNORECASE)
_FALLBACK_DELETE_TABLE_RE = re.compile(
    r"\bDELETE\s+FROM\s+(?:[\w\"`]+\.)?[\"`]?(\w+)[\"`]?", re.IGNORECASE
)
_FALLBACK_WRITE_TABLE_RE = re.compile(
    r"\b(?:INSERT\s+(?:OR\s+\w+\s+)?INTO|REPLACE\s+INTO|UPDATE(?:\s+OR\s+\w+)?|"
    r"DELETE\s+FROM|MERGE\s+INTO)\s+(?:[\w\"`]+\.)?[\"`]?(\w+)[\"`]?",
    re.IGNORECASE,
)


def _strip_comments_and_literals(sql: str) -> str:
    no_comments = _SQL_COMMENT_RE.sub(" ", sql)
    return _SQL_SINGLE_QUOTED_RE.sub("''", no_comments)


def _is_sealed_table(table: exp.Table) -> bool:
    db_part = (table.db or "").strip('"`').lower()
    catalog_part = (table.catalog or "").strip('"`').lower()
    return db_part == _SEALED_SCHEMA or catalog_part == _SEALED_SCHEMA


def _enforce_sql_for_role(role: DatabaseRole, statement: str, dialect_name: str) -> None:
    """Validate a SQL statement string against `role` using `sqlglot` AST + conservative fallback."""
    if role == DatabaseRole.HUMAN_ADMIN:
        return

    stripped = statement.strip()
    if not stripped:
        return

    sanitized = _strip_comments_and_literals(stripped)

    # Always disallow ATTACH/DETACH for non-admin roles so SQLite cannot mount sealed DB files.
    if _ATTACH_RE.search(sanitized):
        raise RolePermissionError(
            f"Role '{role.value}' is not permitted to execute ATTACH/DETACH statements."
        )

    sqlglot_dialect = "postgres" if dialect_name == "postgresql" else "sqlite"
    try:
        parsed_list = sqlglot.parse(stripped, read=sqlglot_dialect)
    except Exception:
        parsed_list = []

    if not parsed_list or any(stmt is None for stmt in parsed_list):
        _enforce_sql_fallback(role, sanitized)
        return

    for stmt in parsed_list:
        if stmt is None:
            continue

        # 1. Hard `sealed_audit` isolation for every non-admin role.
        for tbl in stmt.find_all(exp.Table):
            if _is_sealed_table(tbl):
                raise RolePermissionError(
                    f"Role '{role.value}' is strictly forbidden from accessing '{_SEALED_SCHEMA}'."
                )

        # Also catch commands/opaque syntax referencing `sealed_audit`.
        if isinstance(stmt, exp.Command) and _SEALED_IDENT_RE.search(sanitized):
            raise RolePermissionError(
                f"Role '{role.value}' is strictly forbidden from accessing '{_SEALED_SCHEMA}'."
            )

        # 2. `MCP_READONLY`: allow pure read queries only; reject any nested mutation or PRAGMA.
        if role == DatabaseRole.MCP_READONLY:
            if not isinstance(stmt, _READONLY_ALLOWED_EXPRESSIONS):
                raise RolePermissionError(
                    f"Role '{role.value}' is read-only; statement blocked: {type(stmt).__name__}."
                )
            for node in stmt.walk():
                if isinstance(node, (*_MUTATING_EXPRESSIONS, exp.Pragma)):
                    raise RolePermissionError(
                        f"Role '{role.value}' is read-only; nested statement blocked: "
                        f"{type(node).__name__}."
                    )
            continue

        # 3. `MCP_OPERATOR`: inspect the entire AST (including writable CTEs) for forbidden ops.
        if role == DatabaseRole.MCP_OPERATOR:
            for node in stmt.walk():
                if isinstance(node, exp.Pragma):
                    raise RolePermissionError(
                        f"Role '{role.value}' is not permitted to execute PRAGMA statements."
                    )
                if isinstance(node, _DDL_EXPRESSIONS):
                    raise RolePermissionError(
                        f"Role '{role.value}' is not permitted to execute DDL: "
                        f"{type(node).__name__}."
                    )
                if isinstance(node, exp.Command) and _DDL_RE.search(sanitized):
                    raise RolePermissionError(
                        f"Role '{role.value}' is not permitted to execute DDL."
                    )
                if isinstance(node, exp.Delete):
                    for name in _extract_write_targets(node):
                        if name in _OPERATOR_NO_DELETE_TABLES:
                            raise RolePermissionError(
                                f"Role '{role.value}' cannot DELETE from immutable table '{name}'."
                            )
                        if name in _OPERATOR_NO_WRITE_TABLES:
                            raise RolePermissionError(
                                f"Role '{role.value}' cannot modify frontier table '{name}'."
                            )
                elif isinstance(node, (exp.Insert, exp.Update, exp.Merge)):
                    for name in _extract_write_targets(node):
                        if name in _OPERATOR_NO_WRITE_TABLES:
                            raise RolePermissionError(
                                f"Role '{role.value}' cannot mutate frontier table '{name}'."
                            )


def _extract_write_targets(stmt: exp.Expression) -> set[str]:
    targets: set[str] = set()
    this = stmt.args.get("this")
    if isinstance(this, exp.Table):
        targets.add(this.name.strip('"`').lower())
    elif isinstance(this, exp.Schema) and isinstance(this.this, exp.Table):
        targets.add(this.this.name.strip('"`').lower())
    if isinstance(stmt, exp.Delete):
        tables = stmt.args.get("tables") or []
        for t in tables:
            if isinstance(t, exp.Table):
                targets.add(t.name.strip('"`').lower())
    return targets


def _enforce_sql_fallback(role: DatabaseRole, sanitized: str) -> None:
    """Conservative regex guard used when `sqlglot` cannot parse a dialect-specific statement."""
    if _SEALED_IDENT_RE.search(sanitized):
        raise RolePermissionError(
            f"Role '{role.value}' is strictly forbidden from accessing '{_SEALED_SCHEMA}'."
        )
    if role == DatabaseRole.MCP_READONLY:
        if _WRITE_OR_DDL_RE.search(sanitized):
            raise RolePermissionError(
                f"Role '{role.value}' is read-only; write/DDL statement blocked."
            )
        first_tok = sanitized.lstrip().split(None, 1)[0].upper() if sanitized.strip() else ""
        if first_tok not in {"SELECT", "WITH", "VALUES", "EXPLAIN"}:
            raise RolePermissionError(
                f"Role '{role.value}' is read-only; statement starting with '{first_tok}' blocked."
            )
    elif role == DatabaseRole.MCP_OPERATOR:
        if _DDL_RE.search(sanitized):
            raise RolePermissionError(
                f"Role '{role.value}' is not permitted to execute DDL."
            )
        for m in _FALLBACK_DELETE_TABLE_RE.finditer(sanitized):
            name = m.group(1).lower()
            if name in _OPERATOR_NO_DELETE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot DELETE from immutable table '{name}'."
                )
            if name in _OPERATOR_NO_WRITE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot modify frontier table '{name}'."
                )
        for m in _FALLBACK_WRITE_TABLE_RE.finditer(sanitized):
            name = m.group(1).lower()
            if name in _OPERATOR_NO_WRITE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot mutate frontier table '{name}'."
                )


def _enforce_flush_for_role(role: DatabaseRole, session: Session) -> None:
    """ORM `before_flush` guard enforcing role isolation before any SQL is emitted."""
    if role == DatabaseRole.HUMAN_ADMIN:
        return

    for obj in (*session.new, *session.dirty, *session.deleted):
        table = getattr(obj, "__table__", None)
        schema = (getattr(table, "schema", None) or "").lower()
        if schema == _SEALED_SCHEMA:
            raise RolePermissionError(
                f"Role '{role.value}' is strictly forbidden from modifying '{_SEALED_SCHEMA}'."
            )

    if role == DatabaseRole.MCP_READONLY:
        if session.new or session.dirty or session.deleted:
            raise RolePermissionError(
                f"Role '{role.value}' is read-only; ORM mutations are forbidden."
            )
        return

    if role == DatabaseRole.MCP_OPERATOR:
        for obj in session.deleted:
            table = getattr(obj, "__table__", None)
            tname = (getattr(table, "name", "") or "").lower()
            if tname in _OPERATOR_NO_DELETE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot DELETE from immutable table '{tname}'."
                )
            if tname in _OPERATOR_NO_WRITE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot modify frontier table '{tname}'."
                )
        for obj in (*session.new, *session.dirty):
            table = getattr(obj, "__table__", None)
            tname = (getattr(table, "name", "") or "").lower()
            if tname in _OPERATOR_NO_WRITE_TABLES:
                raise RolePermissionError(
                    f"Role '{role.value}' cannot mutate frontier table '{tname}'."
                )


def _is_sqlite_memory(parsed: URL) -> bool:
    return parsed.drivername.startswith("sqlite") and parsed.database in (None, "", ":memory:")


def _normalize_sqlite_url(raw_url: str, base_dir: Path | None = None) -> tuple[URL, Path | None]:
    """Resolve relative SQLite paths cross-OS and ensure parent directories exist."""
    parsed = make_url(raw_url)
    if not parsed.drivername.startswith("sqlite"):
        return parsed, None
    if _is_sqlite_memory(parsed):
        return parsed, None

    assert parsed.database is not None
    db_path = resolve_path(parsed.database, base_dir=base_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return URL.create(drivername=parsed.drivername, database=db_path.as_posix()), db_path


def _derive_sealed_sqlite_url(main_url: URL, main_path: Path | None) -> URL:
    if main_path is None:
        return URL.create(drivername=main_url.drivername, database=":memory:")
    sealed_path = main_path.with_name(f"{main_path.stem}_sealed_audit{main_path.suffix or '.db'}")
    sealed_path.parent.mkdir(parents=True, exist_ok=True)
    return URL.create(drivername=main_url.drivername, database=sealed_path.as_posix())


def _create_configured_engine(
    url: URL,
    *,
    role: DatabaseRole | None,
    schema_translate_map: dict[str | None, str | None] | None = None,
) -> Engine:
    is_sqlite = url.drivername.startswith("sqlite")
    is_memory = _is_sqlite_memory(url)

    kwargs: dict[str, Any] = {"future": True}
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
        if is_memory:
            kwargs["poolclass"] = StaticPool

    engine = sa.create_engine(url, **kwargs)

    if is_sqlite:

        @sa.event.listens_for(engine, "connect")
        def _configure_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                if not is_memory:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=5000")
            finally:
                cursor.close()

    if role is not None and role != DatabaseRole.HUMAN_ADMIN:

        @sa.event.listens_for(engine, "before_cursor_execute")
        def _guard_cursor_execute(
            conn: Connection,
            _cursor: Any,
            statement: str,
            _parameters: Any,
            _context: Any,
            _executemany: bool,
        ) -> None:
            _enforce_sql_for_role(role, statement, conn.dialect.name)

    if schema_translate_map is not None:
        engine = engine.execution_options(schema_translate_map=schema_translate_map)

    return engine


def _role_env_var(cfg: ReishiConfig, role: DatabaseRole) -> str:
    if role == DatabaseRole.ORCHESTRATOR:
        return cfg.metadata_db.orchestrator_url_env
    if role == DatabaseRole.MCP_OPERATOR:
        return cfg.metadata_db.mcp_operator_url_env
    if role == DatabaseRole.MCP_READONLY:
        return cfg.metadata_db.mcp_readonly_url_env
    return cfg.metadata_db.human_admin_url_env


class DatabaseManager:
    """Manages engine lifecycle, schema bootstrap, and role-enforced ORM sessions."""

    def __init__(
        self,
        *,
        engine: Engine,
        role: DatabaseRole,
        sealed_audit_engine: Engine | None = None,
    ) -> None:
        self._engine = engine
        self._role = role
        self._is_sqlite = engine.dialect.name == "sqlite"
        self._sealed_audit_engine = sealed_audit_engine if role == DatabaseRole.HUMAN_ADMIN else None
        self._owns_sealed_engine = (
            self._sealed_audit_engine is not None and self._sealed_audit_engine is not self._engine
        )
        self._session_factory = sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            class_=Session,
        )
        self._sealed_session_factory = (
            sessionmaker(
                bind=self._sealed_audit_engine,
                expire_on_commit=False,
                class_=Session,
            )
            if self._sealed_audit_engine is not None
            else None
        )

    @property
    def role(self) -> DatabaseRole:
        return self._role

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def sealed_audit_engine(self) -> Engine:
        if self._role != DatabaseRole.HUMAN_ADMIN or self._sealed_audit_engine is None:
            raise RolePermissionError(
                f"Role '{self._role.value}' is strictly forbidden from accessing '{_SEALED_SCHEMA}'."
            )
        return self._sealed_audit_engine

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        role: DatabaseRole = DatabaseRole.ORCHESTRATOR,
        sealed_audit_url: str | None = None,
        base_dir: Path | None = None,
    ) -> DatabaseManager:
        """Create a `DatabaseManager` directly from a SQLAlchemy database URL."""
        parsed_url, main_path = _normalize_sqlite_url(url, base_dir=base_dir)
        is_sqlite = parsed_url.drivername.startswith("sqlite")

        main_translate: dict[str | None, str | None] | None = {"reishi": None} if is_sqlite else None
        engine = _create_configured_engine(
            parsed_url,
            role=role,
            schema_translate_map=main_translate,
        )

        sealed_engine: Engine | None = None
        if role == DatabaseRole.HUMAN_ADMIN:
            if sealed_audit_url is not None:
                parsed_sealed, _ = _normalize_sqlite_url(sealed_audit_url, base_dir=base_dir)
                sealed_is_sqlite = parsed_sealed.drivername.startswith("sqlite")
                sealed_translate: dict[str | None, str | None] | None = (
                    {"sealed_audit": None} if sealed_is_sqlite else None
                )
                sealed_engine = _create_configured_engine(
                    parsed_sealed,
                    role=role,
                    schema_translate_map=sealed_translate,
                )
            elif is_sqlite:
                derived_sealed = _derive_sealed_sqlite_url(parsed_url, main_path)
                sealed_engine = _create_configured_engine(
                    derived_sealed,
                    role=role,
                    schema_translate_map={"sealed_audit": None},
                )
            else:
                # PostgreSQL isolates `sealed_audit` via schema privileges on the same DB.
                sealed_engine = engine

        return cls(engine=engine, role=role, sealed_audit_engine=sealed_engine)

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        *,
        role: DatabaseRole = DatabaseRole.ORCHESTRATOR,
        base_dir: Path | None = None,
    ) -> DatabaseManager:
        """Create a `DatabaseManager` from `ReishiConfig` for either local or remote mode."""
        if cfg.profile.mode == StorageMode.LOCAL:
            return cls.from_url(cfg.metadata_db.local_url, role=role, base_dir=base_dir)

        env_var = _role_env_var(cfg, role)
        raw_url = (cfg.resolve_secret(env_var, base_dir=base_dir) or "").strip()
        if not raw_url:
            raise ValueError(
                f"Missing remote database URL for role '{role.value}': "
                f"environment variable '{env_var}' is unset or empty."
            )
        return cls.from_url(raw_url, role=role, base_dir=base_dir)

    def create_schema(self) -> None:
        """Create `reishi` tables (and `sealed_audit` tables only for `HUMAN_ADMIN`)."""
        if self._role not in (DatabaseRole.ORCHESTRATOR, DatabaseRole.HUMAN_ADMIN):
            raise RolePermissionError(
                f"Role '{self._role.value}' is not permitted to create or modify database schema."
            )

        with self._engine.begin() as conn:
            if not self._is_sqlite:
                conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS reishi"))
            ReishiBase.metadata.create_all(bind=conn)

        if self._role == DatabaseRole.HUMAN_ADMIN and self._sealed_audit_engine is not None:
            with self._sealed_audit_engine.begin() as conn:
                if conn.dialect.name != "sqlite":
                    conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS sealed_audit"))
                SealedAuditBase.metadata.create_all(bind=conn)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a role-enforced SQLAlchemy ORM session with automatic commit/rollback."""
        sess = self._session_factory()

        @sa.event.listens_for(sess, "before_flush")
        def _guard_flush(
            target_session: Session, _flush_context: Any, _instances: Any
        ) -> None:
            _enforce_flush_for_role(self._role, target_session)

        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sa.event.remove(sess, "before_flush", _guard_flush)
            sess.close()

    @contextmanager
    def sealed_session(self) -> Iterator[Session]:
        """Yield a session bound to `sealed_audit` (strictly `HUMAN_ADMIN` only)."""
        if self._role != DatabaseRole.HUMAN_ADMIN or self._sealed_session_factory is None:
            raise RolePermissionError(
                f"Role '{self._role.value}' is strictly forbidden from opening a "
                f"'{_SEALED_SCHEMA}' session."
            )
        sess = self._sealed_session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def dispose(self) -> None:
        """Dispose underlying SQLAlchemy engine pools."""
        self._engine.dispose()
        if self._owns_sealed_engine and self._sealed_audit_engine is not None:
            self._sealed_audit_engine.dispose()

    def __enter__(self) -> DatabaseManager:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.dispose()


__all__ = [
    "DatabaseManager",
    "DatabaseRole",
    "RolePermissionError",
]
