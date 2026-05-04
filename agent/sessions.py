import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional


@dataclass
class Session:
    id: str
    created_at: str
    preview: Optional[str]


class SessionManager:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    preview TEXT
                )
            """)

    def create_session(self) -> Session:
        session = Session(
            id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
            preview=None,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, created_at, preview) VALUES (?, ?, ?)",
                (session.id, session.created_at, session.preview),
            )
        return session

    def list_sessions(self) -> list[Session]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, preview FROM sessions ORDER BY created_at DESC"
            ).fetchall()
        return [Session(id=r[0], created_at=r[1], preview=r[2]) for r in rows]

    def set_preview(self, session_id: str, preview: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET preview = ? WHERE id = ?",
                (preview[:120], session_id),
            )

    def get_session(self, session_id: str) -> Optional[Session]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, created_at, preview FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return None if row is None else Session(id=row[0], created_at=row[1], preview=row[2])
