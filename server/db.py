"""SQLite persistence and the task state machine.

Task lifecycle::

    pending --claim--> processing --result--> refining --done--> ready
        ^                  |                                     |
        +---- lease expired+          any state --explicit failure--> failed
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    token TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    status TEXT NOT NULL DEFAULT 'pending',
    original_filename TEXT NOT NULL,
    audio_ext TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    duration_sec REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    claimed_by TEXT,
    lease_until TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    transcript_text TEXT,
    segments_json TEXT,
    worker_meta TEXT,
    summary_json TEXT,
    speaker_names TEXT,
    error TEXT,
    progress_json TEXT,
    display_name TEXT,
    auto_title INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_user ON tasks(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    meta_json TEXT,
    tasks_done INTEGER NOT NULL DEFAULT 0,
    tasks_failed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS shares (
    task_id INTEGER PRIMARY KEY,
    token TEXT UNIQUE NOT NULL,
    include_transcript INTEGER NOT NULL DEFAULT 0,
    views INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS live_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    status TEXT NOT NULL DEFAULT 'recording',
    original_filename TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    transcript_version INTEGER NOT NULL DEFAULT 0,
    summary_text TEXT,
    summary_version INTEGER NOT NULL DEFAULT 0,
    summary_through_chunk INTEGER NOT NULL DEFAULT 0,
    summary_next_at TEXT,
    summary_queued INTEGER NOT NULL DEFAULT 0,
    summary_in_progress INTEGER NOT NULL DEFAULT 0,
    summary_updated_at TEXT,
    summary_error TEXT,
    summary_model TEXT,
    final_task_id INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    audio_bytes INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS live_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES live_sessions(id),
    seq INTEGER NOT NULL,
    started_sec REAL NOT NULL DEFAULT 0,
    duration_sec REAL,
    audio_bytes INTEGER NOT NULL DEFAULT 0,
    audio_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    claimed_by TEXT,
    lease_until TEXT,
    attempts INTEGER NOT NULL DEFAULT 1,
    transcript_json TEXT,
    worker_meta TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(session_id, seq)
);

CREATE TABLE IF NOT EXISTS live_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL,
    chunk_seq INTEGER NOT NULL,
    start_sec REAL NOT NULL DEFAULT 0,
    end_sec REAL NOT NULL DEFAULT 0,
    speaker TEXT NOT NULL DEFAULT '?',
    text TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_live_segments_session ON live_segments(session_id, start_sec, id);
"""

# Statuses visible to clients and workers.
PENDING = "pending"
PREPARING = "preparing"
PROCESSING = "processing"
REFINING = "refining"
READY = "ready"
FAILED = "failed"

TASK_COLUMNS = (
    "id, user_id, status, original_filename, audio_ext, size_bytes, duration_sec, "
    "created_at, updated_at, claimed_by, lease_until, attempts, transcript_text, "
    "segments_json, worker_meta, summary_json, speaker_names, error, progress_json, display_name"
)


def utcnow() -> str:
    # Microsecond precision keeps lexicographic comparisons of ISO strings exact.
    return datetime.now(timezone.utc).isoformat()


def _local_date(iso_text: str) -> str:
    """Render a stored UTC timestamp as the China-local calendar date (YYYY-MM-DD)."""
    try:
        dt = datetime.fromisoformat(iso_text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return (iso_text or "")[:10]


class Database:
    """Thread-safe wrapper around a single SQLite connection (WAL mode)."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Lightweight column migrations: CREATE TABLE IF NOT EXISTS cannot add
        columns to an existing table, so patch old databases in place."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(tasks)")}
        if "speaker_names" not in cols:
            self._conn.execute("ALTER TABLE tasks ADD COLUMN speaker_names TEXT")
        # 转写进度（v1.4）：worker 每完成一个分块上报一次，前端进度条读取
        if "progress_json" not in cols:
            self._conn.execute("ALTER TABLE tasks ADD COLUMN progress_json TEXT")
        # 会议标题（v1.5）：用户自定义显示名，空 = 沿用上传时的 original_filename
        if "display_name" not in cols:
            self._conn.execute("ALTER TABLE tasks ADD COLUMN display_name TEXT")
        # 自动标题开关（v1.6）：1 = 尚未手动改名，纪要实现后可由 LLM 自动更新标题
        if "auto_title" not in cols:
            self._conn.execute(
                "ALTER TABLE tasks ADD COLUMN auto_title INTEGER NOT NULL DEFAULT 1"
            )
            # 迁移前已有的自定义标题都是用户手改的，不能被后续重跑纪要覆盖
            self._conn.execute(
                "UPDATE tasks SET auto_title = 0 WHERE display_name IS NOT NULL AND display_name != ''"
            )
        # 管理界面（v1.2）：角色 + 管理员会话有效期 + 管理员禁用开关
        ucols = {r[1] for r in self._conn.execute("PRAGMA table_info(users)")}
        if "role" not in ucols:
            self._conn.execute("ALTER TABLE users ADD COLUMN role TEXT")
        if "admin_until" not in ucols:
            self._conn.execute("ALTER TABLE users ADD COLUMN admin_until TEXT")
        if "disabled" not in ucols:
            self._conn.execute("ALTER TABLE users ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------- users

    def create_user(self, username: str, password_hash: str, token: str) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO users (username, password_hash, token, created_at) VALUES (?, ?, ?, ?)",
                (username, password_hash, token, utcnow()),
            )
            return int(cur.lastrowid)

    def get_user_by_username(self, username: str) -> sqlite3.Row | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()
        return row

    def get_user_by_token(self, token: str) -> sqlite3.Row | None:
        """Resolve a bearer token. Disabled users are invisible here, which is the
        single choke-point every surface (REST / web / MCP / skill) goes through —
        so a disable takes effect on the very next request, everywhere."""
        if not token:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE token = ? AND disabled = 0", (token,)
            ).fetchone()
        return row

    # ------------------------------------------------------------- tasks

    def create_task(
        self,
        user_id: int,
        original_filename: str,
        audio_ext: str,
        size_bytes: int,
        duration_sec: float | None,
        status: str = PENDING,
    ) -> int:
        now = utcnow()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO tasks (user_id, status, original_filename, audio_ext, size_bytes,"
                " duration_sec, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, status, original_filename, audio_ext, size_bytes, duration_sec, now, now),
            )
            return int(cur.lastrowid)

    def finish_preparing_task(self, task_id: int, size_bytes: int, duration_sec: float | None) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET status = ?, size_bytes = ?, duration_sec = ?, updated_at = ?"
                " WHERE id = ? AND status = ?",
                (PENDING, size_bytes, duration_sec, utcnow(), task_id, PREPARING),
            )
            return cur.rowcount > 0

    def get_task(self, task_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                f"SELECT {TASK_COLUMNS} FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()

    def list_tasks(self, user_id: int, limit: int = 50, search: str | None = None) -> list[sqlite3.Row]:
        """List a user's tasks. ``search`` matches keyword across the original
        filename, the LLM minutes text (inside summary_json) and speaker names."""
        with self._lock:
            if search:
                like = f"%{search}%"
                rows = self._conn.execute(
                    f"SELECT {TASK_COLUMNS} FROM tasks WHERE user_id = ?"
                    " AND (original_filename LIKE ? OR display_name LIKE ? OR summary_json LIKE ? OR speaker_names LIKE ?)"
                    " ORDER BY id DESC LIMIT ?",
                    (user_id, like, like, like, like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {TASK_COLUMNS} FROM tasks WHERE user_id = ?"
                    " ORDER BY id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
        return list(rows)

    def claim_task(self, worker_id: str, lease_seconds: int) -> sqlite3.Row | None:
        """Atomically hand the oldest runnable task to a worker.

        ``processing`` tasks whose lease has expired are reclaimable, so a
        crashed worker cannot stall the queue forever.
        """
        now = datetime.now(timezone.utc)
        lease_until = (now + timedelta(seconds=lease_seconds)).isoformat()
        now_iso = now.isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET status = ?, claimed_by = ?, lease_until = ?,"
                " attempts = attempts + 1, progress_json = NULL, updated_at = ?"
                " WHERE id = ("
                "   SELECT id FROM tasks"
                "   WHERE status = ? OR (status = ? AND lease_until < ?)"
                "   ORDER BY created_at LIMIT 1)"
                " RETURNING " + TASK_COLUMNS,
                (PROCESSING, worker_id, lease_until, now_iso, PENDING, PROCESSING, now_iso),
            )
            row = cur.fetchone()
            self._conn.commit()
        return row

    def renew_lease(self, task_id: int, worker_id: str, lease_seconds: int) -> bool:
        lease_until = (
            datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
        ).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET lease_until = ?, updated_at = ?"
                " WHERE id = ? AND status = ? AND claimed_by = ?",
                (lease_until, utcnow(), task_id, PROCESSING, worker_id),
            )
            return cur.rowcount > 0

    def set_progress(self, task_id: int, progress: dict | None) -> bool:
        """Worker-reported transcription progress (chunk i/n). Stored as JSON on
        the processing task; cleared on next claim / terminal state."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET progress_json = ?, updated_at = ? WHERE id = ? AND status = ?",
                (json_dumps(progress) if progress is not None else None, utcnow(), task_id, PROCESSING),
            )
            return cur.rowcount > 0

    def store_result(
        self,
        task_id: int,
        transcript_text: str,
        segments: list[dict],
        duration_sec: float | None,
        worker_meta: dict | None,
    ) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET status = ?, transcript_text = ?, segments_json = ?,"
                " duration_sec = COALESCE(?, duration_sec), worker_meta = ?, progress_json = NULL,"
                " updated_at = ?"
                " WHERE id = ? AND status = ?",
                (
                    REFINING,
                    transcript_text,
                    json_dumps(segments),
                    duration_sec,
                    json_dumps(worker_meta) if worker_meta else None,
                    utcnow(),
                    task_id,
                    PROCESSING,
                ),
            )
            return cur.rowcount > 0

    def update_size(self, task_id: int, size_bytes: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET size_bytes = ?, updated_at = ? WHERE id = ?",
                (size_bytes, utcnow(), task_id),
            )

    def delete_task(self, task_id: int, user_id: int) -> bool:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM shares WHERE task_id = ?", (task_id,))
            cur = self._conn.execute(
                "DELETE FROM tasks WHERE id = ? AND user_id = ?", (task_id, user_id)
            )
            return cur.rowcount > 0

    def delete_finished(self, user_id: int) -> int:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM shares WHERE task_id IN (SELECT id FROM tasks WHERE user_id = ? AND status IN ('ready', 'failed'))",
                (user_id,),
            )
            cur = self._conn.execute(
                "DELETE FROM tasks WHERE user_id = ? AND status IN ('ready', 'failed')",
                (user_id,),
            )
            return cur.rowcount

    def delete_all(self, user_id: int) -> int:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM shares WHERE task_id IN (SELECT id FROM tasks WHERE user_id = ?)",
                (user_id,),
            )
            cur = self._conn.execute(
                "DELETE FROM tasks WHERE user_id = ?", (user_id,)
            )
            return cur.rowcount

    def requeue(self, task_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET status = ?, claimed_by = NULL, lease_until = NULL,"
                " error = NULL, progress_json = NULL, updated_at = ? WHERE id = ? AND status = ?",
                (PENDING, utcnow(), task_id, FAILED),
            )
            return cur.rowcount > 0

    def mark_ready(self, task_id: int, summary: dict) -> None:
        auto_title = str(summary.get("auto_title") or "").strip()
        stored = {k: v for k, v in summary.items() if k not in ("auto_title", "title_error")}
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE tasks SET status = ?, summary_json = ?, error = NULL, updated_at = ? WHERE id = ?",
                (READY, json_dumps(stored), utcnow(), task_id),
            )
            if auto_title:
                # 只在用户没有手动改名时写入/刷新自动标题：YYYY-MM-DD + 内容
                row = self._conn.execute(
                    "SELECT created_at FROM tasks WHERE id = ?", (task_id,)
                ).fetchone()
                date = _local_date(row["created_at"]) if row else ""
                title = f"{date} {auto_title}".strip()[:120]
                self._conn.execute(
                    "UPDATE tasks SET display_name = ? WHERE id = ? AND auto_title = 1",
                    (title, task_id),
                )

    def mark_refining(self, task_id: int) -> bool:
        """Flip a ready task back to refining (re-run of LLM minutes).

        The status guard doubles as a lock: concurrent callers race on the
        UPDATE and only the first one wins.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                (REFINING, utcnow(), task_id, READY),
            )
            return cur.rowcount > 0

    def set_speaker_names(self, task_id: int, names: dict[str, str]) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET speaker_names = ?, updated_at = ? WHERE id = ?",
                (json_dumps(names), utcnow(), task_id),
            )
            return cur.rowcount > 0

    def set_display_name(self, task_id: int, display_name: str | None) -> bool:
        """Manually set the meeting title. ``None``/empty clears it (falls back
        to the uploaded original_filename). Manual edits disable future
        automatic title updates for this task."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE tasks SET display_name = ?, auto_title = 0, updated_at = ? WHERE id = ?",
                (display_name or None, utcnow(), task_id),
            )
            return cur.rowcount > 0

    def mark_failed(self, task_id: int, error: str, from_statuses: tuple[str, ...] = (PENDING, PROCESSING)) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"UPDATE tasks SET status = ?, error = ?, progress_json = NULL, updated_at = ?"
                f" WHERE id = ? AND status IN ({','.join('?' * len(from_statuses))})",
                (FAILED, error[:2000], utcnow(), task_id, *from_statuses),
            )
            return cur.rowcount > 0

    # ------------------------------------------------- admin / workers (v1.2)
    def set_login_role(self, user_id: int, role: str, admin_until: str | None) -> None:
        """Record the role seen at login. ``admin_until`` bounds how long admin
        endpoints accept this user without a fresh login (platform tokens live
        24h; a demotion on the platform therefore expires here within a day)."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET role = ?, admin_until = ? WHERE id = ?",
                (role, admin_until, user_id),
            )

    def get_user(self, user_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

    def set_disabled(self, user_id: int, disabled: bool) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE users SET disabled = ? WHERE id = ?", (1 if disabled else 0, user_id)
            )

    def list_users_admin(self) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT u.id, u.username, u.role, u.admin_until, u.disabled, u.created_at,"
                " COUNT(t.id) AS task_count, COALESCE(SUM(t.size_bytes), 0) AS bytes,"
                " MAX(t.created_at) AS last_active"
                " FROM users u LEFT JOIN tasks t ON t.user_id = u.id"
                " GROUP BY u.id ORDER BY u.id"
            ).fetchall()

    def list_all_tasks(
        self,
        user_id: int | None = None,
        status: str | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> list[sqlite3.Row]:
        """Cross-user task list for the admin console (owner name attached)."""
        clauses, params = [], []
        if user_id is not None:
            clauses.append("t.user_id = ?")
            params.append(user_id)
        if status:
            clauses.append("t.status = ?")
            params.append(status)
        if search:
            like = f"%{search}%"
            clauses.append("(t.original_filename LIKE ? OR t.display_name LIKE ? OR t.summary_json LIKE ? OR t.speaker_names LIKE ? OR u.username LIKE ?)")
            params += [like] * 5
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        cols = ", ".join(f"t.{c}" for c in TASK_COLUMNS.split(", "))   # 全部限定：users 表也有 created_at
        with self._lock:
            return self._conn.execute(
                f"SELECT {cols}, u.username AS owner FROM tasks t JOIN users u ON u.id = t.user_id"
                f"{where} ORDER BY t.id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()

    def count_by_status(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS n FROM tasks GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    def oldest_pending_age(self) -> float | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM tasks WHERE status = ? ORDER BY created_at LIMIT 1", (PENDING,)
            ).fetchone()
        if row is None:
            return None
        created = datetime.fromisoformat(row["created_at"])
        return (datetime.now(timezone.utc) - created).total_seconds()

    def storage_bytes(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(SUM(size_bytes), 0) AS n FROM tasks").fetchone()
        return int(row["n"])

    def delete_task_any(self, task_id: int) -> bool:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM shares WHERE task_id = ?", (task_id,))
            cur = self._conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    def touch_worker(self, worker_id: str) -> None:
        """Register a poll/heartbeat from a worker (no-op cost: one upsert)."""
        if not worker_id:
            return
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO workers (worker_id, first_seen, last_seen) VALUES (?, ?, ?)"
                " ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen",
                (worker_id, now, now),
            )

    def finish_worker(self, worker_id: str, ok: bool, meta: dict | None) -> None:
        if not worker_id:
            return
        now = utcnow()
        col = "tasks_done" if ok else "tasks_failed"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO workers (worker_id, first_seen, last_seen, meta_json) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen,"
                f" {col} = {col} + 1,"
                " meta_json = COALESCE(excluded.meta_json, workers.meta_json)",
                (worker_id, now, now, json_dumps(meta) if meta else None),
            )

    def list_workers(self) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute("SELECT * FROM workers ORDER BY worker_id").fetchall()

    # ----------------------------------------------------------- share links
    def upsert_share(self, task_id: int, token: str, include_transcript: bool) -> sqlite3.Row:
        """One share link per task. Re-POSTing updates the transcript toggle
        only — the token stays, so already-copied links keep working."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO shares (task_id, token, include_transcript, created_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(task_id) DO UPDATE SET include_transcript = excluded.include_transcript",
                (task_id, token, 1 if include_transcript else 0, utcnow()),
            )
            return self._conn.execute("SELECT * FROM shares WHERE task_id = ?", (task_id,)).fetchone()

    def delete_share(self, task_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM shares WHERE task_id = ?", (task_id,))
            return cur.rowcount > 0

    def get_share_by_token(self, token: str) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute("SELECT * FROM shares WHERE token = ?", (token,)).fetchone()

    def get_share_by_task(self, task_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute("SELECT * FROM shares WHERE task_id = ?", (task_id,)).fetchone()

    def bump_share_views(self, task_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE shares SET views = views + 1 WHERE task_id = ?", (task_id,))

    # ------------------------------------------------------ live recording (v2.0)
    def create_live_session(
        self,
        user_id: int,
        original_filename: str,
        next_summary_at: str,
    ) -> int:
        now = utcnow()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO live_sessions (user_id, status, original_filename, created_at,"
                " updated_at, started_at, summary_next_at) VALUES (?, 'recording', ?, ?, ?, ?, ?)",
                (user_id, original_filename, now, now, now, next_summary_at),
            )
            return int(cur.lastrowid)

    def get_live_session(self, session_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM live_sessions WHERE id = ?", (session_id,)
            ).fetchone()

    def list_live_segments(self, session_id: int, after_chunk_seq: int = 0) -> list[sqlite3.Row]:
        with self._lock:
            if after_chunk_seq:
                return self._conn.execute(
                    "SELECT * FROM live_segments WHERE session_id = ? AND chunk_seq > ?"
                    " ORDER BY start_sec, id",
                    (session_id, after_chunk_seq),
                ).fetchall()
            return self._conn.execute(
                "SELECT * FROM live_segments WHERE session_id = ? ORDER BY start_sec, id",
                (session_id,),
            ).fetchall()

    def get_live_chunks(self, session_id: int) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM live_chunks WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()

    def list_live_chunks(self, session_id: int, after_seq: int = 0, limit: int = 200) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM live_chunks WHERE session_id = ? AND seq > ?"
                " ORDER BY seq LIMIT ?",
                (session_id, after_seq, limit),
            ).fetchall()

    def get_live_segments_range(
        self, session_id: int, after_chunk_seq: int = 0, upto_chunk_seq: int | None = None
    ) -> list[sqlite3.Row]:
        clauses = ["session_id = ?", "chunk_seq > ?"]
        params: list = [session_id, after_chunk_seq]
        if upto_chunk_seq is not None:
            clauses.append("chunk_seq <= ?")
            params.append(upto_chunk_seq)
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM live_segments WHERE " + " AND ".join(clauses)
                + " ORDER BY start_sec, id",
                params,
            ).fetchall()

    def count_live_segments(self, session_id: int) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM live_segments WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row["n"]) if row else 0

    def cleanup_live_sessions(self, older_than_seconds: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM live_segments WHERE session_id IN (SELECT id FROM live_sessions"
                " WHERE status = 'stopped' AND ended_at < ?)",
                (cutoff,),
            )
            cur = self._conn.execute(
                "DELETE FROM live_sessions WHERE status = 'stopped' AND ended_at < ?",
                (cutoff,),
            )
            self._conn.execute(
                "DELETE FROM live_chunks WHERE session_id NOT IN (SELECT id FROM live_sessions)"
            )
            return cur.rowcount

    def delete_live_session(self, session_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM live_segments WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM live_chunks WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM live_sessions WHERE id = ?", (session_id,))

    def add_live_chunk(
        self,
        session_id: int,
        seq: int,
        started_sec: float,
        duration_sec: float | None,
        audio_bytes: int,
        audio_path: str,
    ) -> sqlite3.Row:
        """Idempotent chunk insert (client retries reuse the same seq)."""
        now = utcnow()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO live_chunks (session_id, seq, started_sec, duration_sec,"
                " audio_bytes, audio_path, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (session_id, seq, started_sec, duration_sec, audio_bytes, audio_path, now, now),
            )
            row = self._conn.execute(
                "SELECT * FROM live_chunks WHERE session_id = ? AND seq = ?",
                (session_id, seq),
            ).fetchone()
            self._conn.execute(
                "UPDATE live_sessions SET chunk_count = (SELECT COUNT(*) FROM live_chunks"
                " WHERE session_id = ?), audio_bytes = (SELECT COALESCE(SUM(audio_bytes), 0)"
                " FROM live_chunks WHERE session_id = ?), updated_at = ? WHERE id = ?",
                (session_id, session_id, now, session_id),
            )
            return row

    def stop_live_session(self, session_id: int, final_task_id: int | None = None) -> bool:
        now = utcnow()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE live_sessions SET status = 'stopped', ended_at = COALESCE(ended_at, ?),"
                " final_task_id = COALESCE(?, final_task_id), summary_in_progress = 0,"
                " updated_at = ? WHERE id = ? AND status = 'recording'",
                (now, final_task_id, now, session_id),
            )
            return cur.rowcount > 0

    def set_live_final_task(self, session_id: int, task_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE live_sessions SET final_task_id = ?, updated_at = ? WHERE id = ?",
                (task_id, utcnow(), session_id),
            )

    def claim_live_chunk(self, worker_id: str, lease_seconds: int) -> sqlite3.Row | None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        lease_until = (now + timedelta(seconds=lease_seconds)).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE live_chunks SET status = 'processing', claimed_by = ?, lease_until = ?,"
                " attempts = attempts + 1, updated_at = ?"
                " WHERE id = ("
                "   SELECT c.id FROM live_chunks c"
                "   JOIN live_sessions s ON s.id = c.session_id"
                "   WHERE s.status = 'recording' AND (c.status = 'pending'"
                "      OR (c.status = 'processing' AND c.lease_until < ?))"
                "   ORDER BY c.session_id, c.seq LIMIT 1)"
                " RETURNING id, session_id, seq, started_sec, duration_sec, audio_bytes,"
                " audio_path, status, attempts",
                (worker_id, lease_until, now_iso, now_iso),
            )
            row = cur.fetchone()
            self._conn.commit()
        return row

    def has_active_live_session(self) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM live_sessions WHERE status = 'recording' LIMIT 1"
            ).fetchone()
        return row is not None

    def get_live_chunk(self, chunk_id: int) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM live_chunks WHERE id = ?", (chunk_id,)
            ).fetchone()

    def store_live_chunk_result(
        self,
        chunk_id: int,
        segments: list[dict],
        transcript_json: dict | None,
        worker_meta: dict | None,
    ) -> bool:
        now = utcnow()
        with self._lock, self._conn:
            chunk = self._conn.execute(
                "SELECT * FROM live_chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            if chunk is None or chunk["status"] != "processing":
                return False
            self._conn.execute(
                "UPDATE live_chunks SET status = 'done', transcript_json = ?, worker_meta = ?,"
                " error = NULL, updated_at = ? WHERE id = ?",
                (json_dumps(transcript_json) if transcript_json else None,
                 json_dumps(worker_meta) if worker_meta else None, now, chunk_id),
            )
            self._conn.execute("DELETE FROM live_segments WHERE chunk_id = ?", (chunk_id,))
            for seg in segments:
                self._conn.execute(
                    "INSERT INTO live_segments (session_id, chunk_id, chunk_seq, start_sec,"
                    " end_sec, speaker, text) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        chunk["session_id"], chunk_id, chunk["seq"],
                        float(seg.get("start", 0)), float(seg.get("end", 0)),
                        str(seg.get("speaker", "?")), str(seg.get("text", "")),
                    ),
                )
            self._conn.execute(
                "UPDATE live_sessions SET transcript_version = transcript_version + 1,"
                " updated_at = ? WHERE id = ?",
                (now, chunk["session_id"]),
            )
            self._conn.commit()
        return True

    def fail_live_chunk(self, chunk_id: int, error: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE live_chunks SET status = 'failed', error = ?, updated_at = ?"
                " WHERE id = ? AND status = 'processing'",
                (error[:2000], utcnow(), chunk_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def claim_due_live_summary(self) -> sqlite3.Row | None:
        """Pick one recording session whose rolling-summary checkpoint is due.
        The single scheduler thread is the queue; summary_in_progress is its lock."""
        now = utcnow()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE live_sessions SET summary_in_progress = 1, updated_at = ?"
                " WHERE id = ("
                "   SELECT id FROM live_sessions WHERE status = 'recording'"
                "   AND summary_in_progress = 0 AND summary_next_at IS NOT NULL"
                "   AND summary_next_at <= ? ORDER BY summary_next_at LIMIT 1)"
                " RETURNING *",
                (now, now),
            )
            row = cur.fetchone()
            self._conn.commit()
        return row

    def finish_live_summary(
        self,
        session_id: int,
        *,
        version: int,
        through_chunk: int,
        next_at: str,
        summary_text: str | None = None,
        error: str | None = None,
        model: str | None = None,
        clear_error: bool = False,
    ) -> None:
        now = utcnow()
        with self._lock, self._conn:
            if summary_text is not None:
                self._conn.execute(
                    "UPDATE live_sessions SET summary_text = ?, summary_version = ?,"
                    " summary_through_chunk = ?, summary_updated_at = ?, summary_next_at = ?,"
                    " summary_in_progress = 0, summary_error = NULL, summary_model = ?,"
                    " updated_at = ? WHERE id = ?",
                    (summary_text, version, through_chunk, now, next_at, model, now, session_id),
                )
            else:
                self._conn.execute(
                    "UPDATE live_sessions SET summary_through_chunk = ?, summary_next_at = ?,"
                    " summary_in_progress = 0, summary_error = CASE WHEN ? THEN NULL ELSE COALESCE(?, summary_error) END,"
                    " updated_at = ? WHERE id = ?",
                    (through_chunk, next_at, 1 if clear_error else 0, error, now, session_id),
                )

    def latest_live_chunk_seq(self, session_id: int) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(chunk_seq), 0) AS n FROM live_segments WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["n"]) if row else 0


def json_dumps(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)
