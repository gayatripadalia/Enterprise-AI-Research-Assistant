from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import ProcessingStatus


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Repository:
    """Small SQLite repository with explicit transactions and no global connection."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    name TEXT NOT NULL,
                    storage_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    category TEXT,
                    category_confidence REAL,
                    classifier_provider TEXT,
                    error_message TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_documents_status
                    ON documents(status);

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    position INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document
                    ON chunks(document_id, page_number, position);

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS query_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    session_id TEXT,
                    query TEXT NOT NULL,
                    search_mode TEXT NOT NULL,
                    answer_available INTEGER NOT NULL,
                    top_score REAL NOT NULL DEFAULT 0,
                    document_ids TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    password_salt TEXT NOT NULL,
                    is_guest INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_login_at TEXT
                );

                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_auth_sessions_user
                    ON auth_sessions(user_id);
                """
            )
            self._ensure_column(connection, "documents", "user_id", "TEXT")
            self._ensure_column(connection, "sessions", "user_id", "TEXT")
            self._ensure_column(connection, "query_events", "user_id", "TEXT")
            self._ensure_column(
                connection,
                "users",
                "is_guest",
                "INTEGER NOT NULL DEFAULT 0",
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_query_events_user ON query_events(user_id)"
            )

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        columns = {
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
        }
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def create_document(
        self,
        *,
        document_id: str,
        name: str,
        storage_path: str,
        sha256: str,
        size_bytes: int,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, user_id, name, storage_path, sha256, size_bytes,
                    uploaded_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    user_id,
                    name,
                    storage_path,
                    sha256,
                    size_bytes,
                    now,
                    ProcessingStatus.PENDING.value,
                ),
            )
        return self.get_document(document_id)

    def get_document(
        self, document_id: str, user_id: str | None = None
    ) -> dict[str, Any] | None:
        query = "SELECT * FROM documents WHERE id = ?"
        parameters: list[Any] = [document_id]
        if user_id is not None:
            query += " AND user_id = ?"
            parameters.append(user_id)
        with self.connection() as connection:
            row = connection.execute(query, parameters).fetchone()
        return dict(row) if row else None

    def find_document_by_hash(
        self, sha256: str, user_id: str | None = None
    ) -> dict[str, Any] | None:
        query = "SELECT * FROM documents WHERE sha256 = ?"
        parameters: list[Any] = [sha256]
        if user_id is not None:
            query += " AND user_id = ?"
            parameters.append(user_id)
        query += " ORDER BY uploaded_at DESC LIMIT 1"
        with self.connection() as connection:
            row = connection.execute(query, parameters).fetchone()
        return dict(row) if row else None

    def list_documents(self, user_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM documents"
        parameters: list[Any] = []
        if user_id is not None:
            query += " WHERE user_id = ?"
            parameters.append(user_id)
        query += " ORDER BY uploaded_at DESC"
        with self.connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def update_document_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        *,
        error_message: str | None = None,
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE documents SET status = ?, error_message = ? WHERE id = ?",
                (status.value, error_message, document_id),
            )

    def complete_document(
        self,
        document_id: str,
        *,
        total_pages: int,
        total_chunks: int,
        category: str,
        category_confidence: float,
        classifier_provider: str,
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = ?, total_pages = ?, total_chunks = ?, category = ?,
                    category_confidence = ?, classifier_provider = ?, error_message = NULL
                WHERE id = ?
                """,
                (
                    ProcessingStatus.PROCESSED.value,
                    total_pages,
                    total_chunks,
                    category,
                    category_confidence,
                    classifier_provider,
                    document_id,
                ),
            )

    def replace_chunks(
        self, document_id: str, chunks: Sequence[dict[str, Any]]
    ) -> None:
        now = utc_now()
        with self.connection() as connection:
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, page_number, position, text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["id"],
                        document_id,
                        chunk["page_number"],
                        chunk["position"],
                        chunk["text"],
                        now,
                    )
                    for chunk in chunks
                ],
            )

    def delete_document(self, document_id: str) -> dict[str, Any] | None:
        document = self.get_document(document_id)
        if document:
            with self.connection() as connection:
                connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return document

    def get_chunks(
        self, document_ids: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        ids = list(document_ids or [])
        query = """
            SELECT c.*, d.name AS document_name
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = ?
        """
        parameters: list[Any] = [ProcessingStatus.PROCESSED.value]
        if ids:
            placeholders = ",".join("?" for _ in ids)
            query += f" AND c.document_id IN ({placeholders})"
            parameters.extend(ids)
        query += " ORDER BY d.uploaded_at, c.page_number, c.position"
        with self.connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return self.get_chunks([document_id])

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        user_id: str | None = None,
    ) -> None:
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions(id, user_id, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    user_id = COALESCE(sessions.user_id, excluded.user_id)
                """,
                (session_id, user_id, now, now),
            )
            connection.execute(
                """
                INSERT INTO messages(session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, now),
            )

    def get_messages(
        self,
        session_id: str,
        limit: int = 12,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        owner_filter = ""
        parameters: list[Any] = [session_id]
        if user_id is not None:
            owner_filter = "AND user_id = ?"
            parameters.append(user_id)
        parameters.append(limit)
        with self.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT role, content, created_at
                FROM (
                    SELECT id, role, content, created_at
                    FROM messages
                    WHERE session_id = ? AND session_id IN (
                        SELECT id FROM sessions
                        WHERE id = ? {owner_filter}
                    )
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id
                """,
                [session_id, *parameters],
            ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def record_query(
        self,
        *,
        query: str,
        search_mode: str,
        answer_available: bool,
        top_score: float,
        document_ids: Sequence[str],
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO query_events(
                    user_id, session_id, query, search_mode, answer_available,
                    top_score, document_ids, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    session_id,
                    query,
                    search_mode,
                    int(answer_available),
                    top_score,
                    ",".join(dict.fromkeys(document_ids)),
                    utc_now(),
                ),
            )

    def analytics(self, user_id: str | None = None) -> dict[str, Any]:
        document_where = " WHERE user_id = ?" if user_id is not None else ""
        query_where = " WHERE user_id = ?" if user_id is not None else ""
        parameters = [user_id] if user_id is not None else []
        with self.connection() as connection:
            document_stats = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total_documents,
                    SUM(CASE WHEN status = 'PROCESSED' THEN 1 ELSE 0 END)
                        AS processed_documents,
                    SUM(CASE WHEN status IN ('PENDING', 'PROCESSING') THEN 1 ELSE 0 END)
                        AS processing_documents,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END)
                        AS failed_documents,
                    COALESCE(SUM(total_chunks), 0) AS total_chunks
                FROM documents
                {document_where}
                """,
                parameters,
            ).fetchone()
            categories = connection.execute(
                f"""
                SELECT COALESCE(category, 'Unclassified') AS category, COUNT(*) AS count
                FROM documents
                {document_where}
                GROUP BY COALESCE(category, 'Unclassified')
                ORDER BY count DESC, category
                """,
                parameters,
            ).fetchall()
            question_stats = connection.execute(
                f"""
                SELECT COUNT(*) AS total_questions,
                    COALESCE(SUM(answer_available), 0) AS answered_questions
                FROM query_events
                {query_where}
                """,
                parameters,
            ).fetchone()
            top_where = (
                "WHERE d.user_id = ? AND q.user_id = ?"
                if user_id is not None
                else ""
            )
            top_parameters = [user_id, user_id] if user_id is not None else []
            top_documents = connection.execute(
                f"""
                SELECT d.id, d.name, COUNT(q.id) AS query_count
                FROM documents d
                JOIN query_events q
                    ON ',' || q.document_ids || ',' LIKE '%,' || d.id || ',%'
                {top_where}
                GROUP BY d.id, d.name
                ORDER BY query_count DESC, d.name
                LIMIT 5
                """,
                top_parameters,
            ).fetchall()

        total_documents = int(document_stats["total_documents"] or 0)
        processed_documents = int(document_stats["processed_documents"] or 0)
        processing_documents = int(document_stats["processing_documents"] or 0)
        failed_documents = int(document_stats["failed_documents"] or 0)
        total_chunks = int(document_stats["total_chunks"] or 0)
        return {
            "total_documents": total_documents,
            "processed_documents": processed_documents,
            "processing_documents": processing_documents,
            "failed_documents": failed_documents,
            "total_chunks": total_chunks,
            "total_embeddings": total_chunks,
            "total_questions": int(question_stats["total_questions"] or 0),
            "answered_questions": int(question_stats["answered_questions"] or 0),
            "category_distribution": [dict(row) for row in categories],
            "top_queried_documents": [dict(row) for row in top_documents],
        }

    def create_user(
        self,
        *,
        user_id: str,
        name: str,
        email: str,
        password_hash: str,
        password_salt: str,
        is_guest: bool = False,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO users(
                    id, name, email, password_hash, password_salt,
                    is_guest, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    name,
                    email,
                    password_hash,
                    password_salt,
                    int(is_guest),
                    now,
                    now,
                ),
            )
        return self.get_user(user_id)

    def count_users(self) -> int:
        with self.connection() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM users").fetchone()
        return int(row["count"])

    def claim_unowned_documents(self, user_id: str) -> int:
        with self.connection() as connection:
            result = connection.execute(
                "UPDATE documents SET user_id = ? WHERE user_id IS NULL",
                (user_id,),
            )
        return result.rowcount

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return dict(row) if row else None

    def find_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM users WHERE email = ? COLLATE NOCASE", (email,)
            ).fetchone()
        return dict(row) if row else None

    def update_user_profile(self, user_id: str, *, name: str, email: str) -> dict[str, Any]:
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE users
                SET name = ?, email = ?, updated_at = ?
                WHERE id = ?
                """,
                (name, email, utc_now(), user_id),
            )
        return self.get_user(user_id)

    def update_user_password(
        self,
        user_id: str,
        *,
        password_hash: str,
        password_salt: str,
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE users
                SET password_hash = ?, password_salt = ?, updated_at = ?
                WHERE id = ?
                """,
                (password_hash, password_salt, utc_now(), user_id),
            )

    def convert_guest_account(
        self,
        user_id: str,
        *,
        name: str,
        email: str,
        password_hash: str,
        password_salt: str,
    ) -> dict[str, Any]:
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE users
                SET name = ?, email = ?, password_hash = ?, password_salt = ?,
                    is_guest = 0, updated_at = ?
                WHERE id = ? AND is_guest = 1
                """,
                (
                    name,
                    email,
                    password_hash,
                    password_salt,
                    utc_now(),
                    user_id,
                ),
            )
        return self.get_user(user_id)

    def mark_user_login(self, user_id: str) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE users SET last_login_at = ? WHERE id = ?",
                (utc_now(), user_id),
            )

    def create_auth_session(
        self,
        *,
        token_hash: str,
        user_id: str,
        expires_at: str,
    ) -> None:
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO auth_sessions(
                    token_hash, user_id, created_at, expires_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (token_hash, user_id, now, expires_at, now),
            )

    def get_user_by_session(
        self, token_hash: str, now: str
    ) -> dict[str, Any] | None:
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT u.*
                FROM auth_sessions a
                JOIN users u ON u.id = a.user_id
                WHERE a.token_hash = ? AND a.expires_at > ?
                """,
                (token_hash, now),
            ).fetchone()
            if row:
                connection.execute(
                    "UPDATE auth_sessions SET last_seen_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
            else:
                connection.execute(
                    "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,)
                )
        return dict(row) if row else None

    def delete_auth_session(self, token_hash: str) -> None:
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?", (token_hash,)
            )

    def delete_user_sessions(self, user_id: str) -> None:
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM auth_sessions WHERE user_id = ?", (user_id,)
            )
