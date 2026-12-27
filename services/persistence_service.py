from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from config import BASE_DIR, SAMPLE_DATA_PATH
from services.data_service import load_sales_csv, load_sales_upload, validate_sales_data


PASSWORD_ITERATIONS = 310_000
DEFAULT_APP_DB_PATH = BASE_DIR / "data" / "app_state" / "app.db"
DEFAULT_USER_DATASET_ROOT = BASE_DIR / "data" / "user_datasets"


class PersistenceError(RuntimeError):
    """Raised when persisted application state cannot be accessed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str, *, iterations: int = PASSWORD_ITERATIONS) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations_text, salt_hex, digest_hex = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _parse_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


class AppRepository:
    """SQLite registry for users, datasets, sessions, messages and agent runs.

    Every read/write for user-owned resources carries user_id in its WHERE clause.
    Dataset files are stored separately under dataset_root/<user_id>/<dataset_id>.csv.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        dataset_root: Path | str | None = None,
    ) -> None:
        configured_db = os.getenv("APP_DB_PATH")
        configured_dataset_root = os.getenv("APP_DATASET_DIR")
        self.db_path = Path(db_path or configured_db or DEFAULT_APP_DB_PATH).resolve()
        self.dataset_root = Path(
            dataset_root or configured_dataset_root or DEFAULT_USER_DATASET_ROOT
        ).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_schema(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            storage_path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            columns_json TEXT NOT NULL,
            uploaded_at TEXT NOT NULL,
            status TEXT NOT NULL,
            source_filename TEXT,
            source_format TEXT NOT NULL DEFAULT 'csv',
            column_mapping_json TEXT,
            cleaning_report_json TEXT,
            UNIQUE(user_id, content_hash),
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            dataset_id TEXT NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id) ON DELETE RESTRICT
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS agent_runs (
            run_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            dataset_id TEXT NOT NULL,
            user_question TEXT NOT NULL,
            model TEXT,
            status TEXT NOT NULL,
            error_message TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            api_elapsed_seconds REAL,
            elapsed_seconds REAL,
            llm_turns INTEGER,
            final_answer TEXT,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id) ON DELETE RESTRICT
        );
        CREATE TABLE IF NOT EXISTS agent_run_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            turn_index INTEGER NOT NULL,
            model TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            elapsed_seconds REAL,
            stop_reason TEXT,
            content_summary_json TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES agent_runs(run_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS agent_tool_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            round_index INTEGER NOT NULL,
            tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            status TEXT NOT NULL,
            result_summary_json TEXT,
            result_json TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES agent_runs(run_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_datasets_user ON datasets(user_id, uploaded_at);
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, updated_at);
        CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
        CREATE INDEX IF NOT EXISTS idx_agent_runs_user ON agent_runs(user_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_agent_runs_session ON agent_runs(session_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_agent_runs_dataset ON agent_runs(dataset_id, created_at);
        CREATE TABLE IF NOT EXISTS knowledge_document_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            action TEXT NOT NULL,
            record_json TEXT,
            actor_user_id INTEGER,
            actor_username TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(document_id, version)
        );
        CREATE INDEX IF NOT EXISTS idx_agent_turns_run ON agent_run_turns(run_id, turn_index);
        CREATE INDEX IF NOT EXISTS idx_agent_tool_calls_run ON agent_tool_calls(run_id, id);
        CREATE TABLE IF NOT EXISTS knowledge_change_requests (
            request_id TEXT PRIMARY KEY,
            action TEXT NOT NULL CHECK(action IN ('upsert', 'delete', 'rollback')),
            document_id TEXT NOT NULL,
            proposed_record_json TEXT,
            target_version INTEGER,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN ('pending', 'approved', 'rejected')),
            submitted_by_user_id INTEGER NOT NULL,
            submitted_by_username TEXT NOT NULL,
            submitted_at TEXT NOT NULL,
            reviewed_by_user_id INTEGER,
            reviewed_by_username TEXT,
            reviewed_at TEXT,
            review_note TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_knowledge_versions_document
            ON knowledge_document_versions(document_id, version DESC);
        CREATE INDEX IF NOT EXISTS idx_knowledge_requests_status
            ON knowledge_change_requests(status, submitted_at DESC);
        """
        with self._connect() as connection:
            connection.executescript(schema)
            existing_user_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(users)").fetchall()
            }
            if "role" not in existing_user_columns:
                connection.execute(
                    "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
                )
            existing_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(datasets)").fetchall()
            }
            for column_name, column_definition in (
                ("source_filename", "TEXT"),
                ("source_format", "TEXT NOT NULL DEFAULT 'csv'"),
                ("column_mapping_json", "TEXT"),
                ("cleaning_report_json", "TEXT"),
            ):
                if column_name not in existing_columns:
                    connection.execute(
                        f"ALTER TABLE datasets ADD COLUMN {column_name} {column_definition}"
                    )

    # Users

    def register_user(self, username: str, password: str) -> dict[str, Any]:
        cleaned = username.strip()
        if len(cleaned) < 3 or len(cleaned) > 32 or any(ch.isspace() for ch in cleaned):
            raise PersistenceError("用户名需为 3—32 个字符且不能包含空白")
        if len(password) < 8:
            raise PersistenceError("密码至少需要 8 个字符")
        created_at = _utc_now()
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                    (cleaned, _hash_password(password), created_at),
                )
                user_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise PersistenceError("用户名已存在") from exc
        return {
            "id": user_id,
            "username": cleaned,
            "role": "user",
            "created_at": created_at,
        }

    def ensure_bootstrap_admin_user(
        self, username: str, password_hash: str
    ) -> dict[str, Any]:
        """Create a cloud administrator without storing plaintext credentials."""
        cleaned = username.strip()
        if len(cleaned) < 3 or len(cleaned) > 32 or any(ch.isspace() for ch in cleaned):
            raise PersistenceError("管理员用户名需为 3—32 个字符且不能包含空白")
        encoded = password_hash.strip()
        parts = encoded.split("$", 3)
        try:
            algorithm, iterations_text, salt_hex, digest_hex = parts
            iterations = int(iterations_text)
            bytes.fromhex(salt_hex)
            bytes.fromhex(digest_hex)
        except (ValueError, TypeError) as exc:
            raise PersistenceError("管理员密码哈希格式无效") from exc
        if algorithm != "pbkdf2_sha256" or iterations <= 0:
            raise PersistenceError("管理员密码哈希格式无效")

        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id, username, role FROM users WHERE username = ? COLLATE NOCASE",
                (cleaned,),
            ).fetchone()
            created_at = _utc_now()
            connection.execute(
                "INSERT OR IGNORE INTO users(username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (cleaned, encoded, created_at),
            )
            row = connection.execute(
                "SELECT id, username, role, created_at FROM users WHERE username = ? COLLATE NOCASE",
                (cleaned,),
            ).fetchone()
            if row is None:
                raise PersistenceError("管理员账号初始化失败")
            if row["role"] != "admin":
                connection.execute(
                    "UPDATE users SET role = 'admin' WHERE id = ?",
                    (int(row["id"]),),
                )
                row = connection.execute(
                    "SELECT id, username, role, created_at FROM users WHERE id = ?",
                    (int(row["id"]),),
                ).fetchone()
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def authenticate_user(self, username: str, password: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, password_hash, role, created_at FROM users WHERE username = ? COLLATE NOCASE",
                (username.strip(),),
            ).fetchone()
        if row is None or not _verify_password(password, row["password_hash"]):
            return None
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "role": row["role"] or "user",
            "created_at": row["created_at"],
        }

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, username, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "role": row["role"] or "user",
            "created_at": row["created_at"],
        }

    def set_user_role(self, username: str, role: str) -> dict[str, Any]:
        """Set a user's role for local operations; the web UI never exposes this action."""
        cleaned_role = role.strip().lower()
        if cleaned_role not in {"user", "editor", "admin"}:
            raise PersistenceError("用户角色只能是 user、editor 或 admin")
        cleaned_username = username.strip()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE users SET role = ? WHERE username = ? COLLATE NOCASE",
                (cleaned_role, cleaned_username),
            )
            if cursor.rowcount == 0:
                raise PersistenceError("用户不存在")
            row = connection.execute(
                "SELECT id, username, role, created_at FROM users WHERE username = ? COLLATE NOCASE",
                (cleaned_username,),
            ).fetchone()
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    # Datasets

    def _dataset_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "dataset_id": row["dataset_id"],
            "user_id": int(row["user_id"]),
            "name": row["name"],
            "storage_path": row["storage_path"],
            "content_hash": row["content_hash"],
            "row_count": int(row["row_count"]),
            "columns": _parse_json(row["columns_json"], []),
            "uploaded_at": row["uploaded_at"],
            "status": row["status"],
            "source_filename": row["source_filename"],
            "source_format": row["source_format"] or "csv",
            "column_mapping": _parse_json(row["column_mapping_json"], {}),
            "cleaning_report": _parse_json(row["cleaning_report_json"], None),
        }

    def ensure_sample_dataset(
        self, user_id: int, name: str = "内置模拟销售数据（非真实经营数据）"
    ) -> dict[str, Any]:
        content = SAMPLE_DATA_PATH.read_bytes()
        frame, cleaning_report = load_sales_upload(
            BytesIO(content), filename=SAMPLE_DATA_PATH.name
        )
        normalized_content = frame.to_csv(index=False).encode("utf-8")
        return self.register_dataset(
            user_id,
            name=name,
            content_bytes=normalized_content,
            sales_data=frame,
            source_filename=SAMPLE_DATA_PATH.name,
            source_format="csv",
            column_mapping=cleaning_report.get("column_mapping"),
            cleaning_report=cleaning_report,
        )

    def register_dataset(
        self,
        user_id: int,
        *,
        name: str,
        content_bytes: bytes,
        sales_data=None,
        source_filename: str | None = None,
        source_format: str = "csv",
        column_mapping: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.get_user(user_id) is None:
            raise PersistenceError("用户不存在")
        cleaned_name = name.strip() or "未命名数据集"
        content_hash = hashlib.sha256(content_bytes).hexdigest()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM datasets WHERE user_id = ? AND content_hash = ?",
                (user_id, content_hash),
            ).fetchone()
        if existing is not None:
            return self._dataset_dict(existing)

        if sales_data is None:
            sales_data = load_sales_csv(BytesIO(content_bytes))
        frame = validate_sales_data(sales_data)
        dataset_id = "dataset-" + hashlib.sha256(
            f"{user_id}:{content_hash}".encode("utf-8")
        ).hexdigest()[:16]
        relative_storage = Path(str(user_id)) / f"{dataset_id}.csv"
        target_path = (self.dataset_root / relative_storage).resolve()
        if not target_path.is_relative_to(self.dataset_root):
            raise PersistenceError("数据集存储路径无效")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target_path, index=False, encoding="utf-8")
        columns = [
            {"name": str(column), "dtype": str(frame[column].dtype)}
            for column in frame.columns
        ]
        uploaded_at = _utc_now()
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO datasets(
                        dataset_id, user_id, name, storage_path, content_hash,
                        row_count, columns_json, uploaded_at, status, source_filename,
                        source_format, column_mapping_json, cleaning_report_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
                    """,
                    (
                        dataset_id,
                        user_id,
                        cleaned_name,
                        relative_storage.as_posix(),
                        content_hash,
                        int(len(frame)),
                        _json(columns),
                        uploaded_at,
                        source_filename,
                        source_format,
                        _json(column_mapping or {}),
                        _json(cleaning_report) if cleaning_report is not None else None,
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM datasets WHERE dataset_id = ? AND user_id = ?",
                    (dataset_id, user_id),
                ).fetchone()
        except sqlite3.IntegrityError:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM datasets WHERE user_id = ? AND content_hash = ?",
                    (user_id, content_hash),
                ).fetchone()
        if row is None:
            raise PersistenceError("数据集注册失败")
        return self._dataset_dict(row)

    def list_datasets(self, user_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM datasets WHERE user_id = ? ORDER BY uploaded_at DESC, dataset_id",
                (user_id,),
            ).fetchall()
        return [self._dataset_dict(row) for row in rows]

    def get_dataset(self, user_id: int, dataset_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM datasets WHERE dataset_id = ? AND user_id = ?",
                (dataset_id, user_id),
            ).fetchone()
        if row is None:
            raise PersistenceError("数据集不存在或无访问权限")
        return self._dataset_dict(row)

    def load_dataset_dataframe(self, user_id: int, dataset_id: str):
        dataset = self.get_dataset(user_id, dataset_id)
        relative_path = Path(dataset["storage_path"])
        target_path = (self.dataset_root / relative_path).resolve()
        if not target_path.is_relative_to(self.dataset_root) or not target_path.is_file():
            raise PersistenceError("数据集文件不存在或存储路径无效")
        return load_sales_csv(target_path)

    # Sessions and messages

    def create_session(
        self, user_id: int, dataset_id: str, title: str = "新会话"
    ) -> dict[str, Any]:
        self.get_dataset(user_id, dataset_id)
        session_id = f"session-{uuid.uuid4().hex}"
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sessions(session_id, user_id, dataset_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, user_id, dataset_id, title.strip() or "新会话", now, now),
            )
        return self.get_session(user_id, session_id)

    def get_session(self, user_id: int, session_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT s.*, d.name AS dataset_name
                FROM sessions s
                JOIN datasets d ON d.dataset_id = s.dataset_id AND d.user_id = s.user_id
                WHERE s.session_id = ? AND s.user_id = ?
                """,
                (session_id, user_id),
            ).fetchone()
        if row is None:
            raise PersistenceError("会话不存在或无访问权限")
        return {
            "session_id": row["session_id"],
            "user_id": int(row["user_id"]),
            "dataset_id": row["dataset_id"],
            "dataset_name": row["dataset_name"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_sessions(
        self, user_id: int, dataset_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT s.*, d.name AS dataset_name,
                   (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS message_count
            FROM sessions s
            JOIN datasets d ON d.dataset_id = s.dataset_id AND d.user_id = s.user_id
            WHERE s.user_id = ?
        """
        params: list[Any] = [user_id]
        if dataset_id:
            query += " AND s.dataset_id = ?"
            params.append(dataset_id)
        query += " ORDER BY s.updated_at DESC, s.session_id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "user_id": int(row["user_id"]),
                "dataset_id": row["dataset_id"],
                "dataset_name": row["dataset_name"],
                "title": row["title"],
                "message_count": int(row["message_count"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def add_message(
        self, user_id: int, session_id: str, role: str, content: str
    ) -> dict[str, Any]:
        if role not in {"user", "assistant"}:
            raise PersistenceError("消息角色无效")
        session = self.get_session(user_id, session_id)
        now = _utc_now()
        cleaned = content.strip()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO messages(session_id, user_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, user_id, role, cleaned, now),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ? AND user_id = ?",
                (now, session_id, user_id),
            )
            if role == "user" and session["title"] == "新会话":
                title = " ".join(cleaned.split())[:40] or "新会话"
                connection.execute(
                    "UPDATE sessions SET title = ? WHERE session_id = ? AND user_id = ?",
                    (title, session_id, user_id),
                )
        return {
            "id": int(cursor.lastrowid),
            "session_id": session_id,
            "role": role,
            "content": cleaned,
            "created_at": now,
        }

    def get_recent_messages(
        self, user_id: int, session_id: str, limit: int = 8
    ) -> list[dict[str, Any]]:
        self.get_session(user_id, session_id)
        if limit <= 0:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, created_at, id
                FROM messages
                WHERE session_id = ? AND user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, user_id, limit),
            ).fetchall()
        return [
            {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            for row in reversed(rows)
        ]

    # Agent runs and traces

    def start_agent_run(
        self, user_id: int, session_id: str, dataset_id: str, question: str
    ) -> str:
        session = self.get_session(user_id, session_id)
        if session["dataset_id"] != dataset_id:
            raise PersistenceError("会话绑定的数据集与当前运行数据集不一致")
        self.get_dataset(user_id, dataset_id)
        run_id = f"run-{uuid.uuid4().hex}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO agent_runs(run_id, session_id, user_id, dataset_id, user_question, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'running', ?)
                """,
                (run_id, session_id, user_id, dataset_id, question.strip(), _utc_now()),
            )
        return run_id

    def add_agent_turn(
        self,
        run_id: str,
        user_id: int,
        *,
        turn_index: int,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
        elapsed_seconds: float,
        stop_reason: str | None,
        content_summary: Any,
    ) -> None:
        self._assert_run_owner(run_id, user_id)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO agent_run_turns(
                    run_id, turn_index, model, input_tokens, output_tokens,
                    elapsed_seconds, stop_reason, content_summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    turn_index,
                    model,
                    input_tokens,
                    output_tokens,
                    elapsed_seconds,
                    stop_reason,
                    _json(content_summary),
                    _utc_now(),
                ),
            )

    def add_agent_tool_call(
        self,
        run_id: str,
        user_id: int,
        *,
        round_index: int,
        tool_name: str,
        arguments: Any,
        status: str,
        result_summary: Any,
        result_json: str | None,
        error_message: str | None,
    ) -> None:
        self._assert_run_owner(run_id, user_id)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO agent_tool_calls(
                    run_id, round_index, tool_name, arguments_json, status,
                    result_summary_json, result_json, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    round_index,
                    tool_name,
                    _json(arguments),
                    status,
                    _json(result_summary),
                    result_json,
                    error_message,
                    _utc_now(),
                ),
            )

    def finish_agent_run(
        self,
        run_id: str,
        user_id: int,
        *,
        status: str,
        result: Any | None = None,
        error_message: str | None = None,
    ) -> None:
        self._assert_run_owner(run_id, user_id)
        values: dict[str, Any] = {
            "status": status,
            "error_message": error_message,
            "completed_at": _utc_now(),
        }
        if result is not None:
            values.update(
                {
                    "model": result.model,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "api_elapsed_seconds": result.api_elapsed_seconds,
                    "elapsed_seconds": result.elapsed_seconds,
                    "llm_turns": result.llm_turns,
                    "final_answer": result.answer,
                }
            )
        assignments = ", ".join(f"{column} = ?" for column in values)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE agent_runs SET {assignments} WHERE run_id = ? AND user_id = ?",
                [*values.values(), run_id, user_id],
            )

    def _assert_run_owner(self, run_id: str, user_id: int) -> None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM agent_runs WHERE run_id = ? AND user_id = ?",
                (run_id, user_id),
            ).fetchone()
        if row is None:
            raise PersistenceError("Agent 运行记录不存在或无访问权限")

    def list_agent_runs(
        self,
        user_id: int,
        *,
        session_id: str | None = None,
        dataset_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT r.*,
                   (SELECT COUNT(*) FROM agent_tool_calls c WHERE c.run_id = r.run_id) AS tool_call_count
            FROM agent_runs r
            WHERE r.user_id = ?
        """
        params: list[Any] = [user_id]
        if session_id:
            query += " AND r.session_id = ?"
            params.append(session_id)
        if dataset_id:
            query += " AND r.dataset_id = ?"
            params.append(dataset_id)
        if start_time:
            query += " AND r.created_at >= ?"
            params.append(start_time)
        if end_time:
            query += " AND r.created_at <= ?"
            params.append(end_time)
        query += " ORDER BY r.created_at DESC, r.run_id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_agent_run(self, user_id: int, run_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            run_row = connection.execute(
                "SELECT * FROM agent_runs WHERE run_id = ? AND user_id = ?",
                (run_id, user_id),
            ).fetchone()
            if run_row is None:
                raise PersistenceError("Agent 运行记录不存在或无访问权限")
            turn_rows = connection.execute(
                "SELECT * FROM agent_run_turns WHERE run_id = ? ORDER BY turn_index, id",
                (run_id,),
            ).fetchall()
            tool_rows = connection.execute(
                "SELECT * FROM agent_tool_calls WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        result = dict(run_row)
        result["turns"] = [
            {
                **dict(row),
                "content_summary": _parse_json(row["content_summary_json"], None),
            }
            for row in turn_rows
        ]
        result["tool_calls"] = [
            {
                **dict(row),
                "arguments": _parse_json(row["arguments_json"], {}),
                "result_summary": _parse_json(row["result_summary_json"], None),
                "result_json": row["result_json"],
            }
            for row in tool_rows
        ]
        return result

    def add_knowledge_version(
        self,
        document_id: str,
        *,
        version: int,
        action: str,
        record: dict[str, Any] | None,
        actor_user_id: int | None = None,
        actor_username: str | None = None,
    ) -> dict[str, Any]:
        if version <= 0:
            raise PersistenceError("知识文档版本必须为正整数")
        created_at = _utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO knowledge_document_versions("
                "document_id, version, action, record_json, actor_user_id, actor_username, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    int(version),
                    action,
                    _json(record) if record is not None else None,
                    actor_user_id,
                    actor_username,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM knowledge_document_versions WHERE document_id = ? AND version = ?",
                (document_id, int(version)),
            ).fetchone()
        return {
            **dict(row),
            "record": _parse_json(row["record_json"], None),
        }

    def list_knowledge_versions(self, document_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_document_versions WHERE document_id = ? ORDER BY version DESC",
                (document_id,),
            ).fetchall()
        return [
            {
                **dict(row),
                "record": _parse_json(row["record_json"], None),
            }
            for row in rows
        ]

    def get_latest_knowledge_version(self, document_id: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT MAX(version) AS max_version FROM knowledge_document_versions WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return int(row["max_version"] or 0) if row else 0

    def get_knowledge_version(self, document_id: str, version: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM knowledge_document_versions WHERE document_id = ? AND version = ?",
                (document_id, int(version)),
            ).fetchone()
        if row is None:
            return None
        return {**dict(row), "record": _parse_json(row["record_json"], None)}

    def create_knowledge_change_request(
        self,
        *,
        action: str,
        document_id: str,
        submitted_by_user_id: int,
        submitted_by_username: str,
        proposed_record: dict[str, Any] | None = None,
        target_version: int | None = None,
    ) -> dict[str, Any]:
        if action not in {"upsert", "delete", "rollback"}:
            raise PersistenceError("知识变更动作无效")
        request_id = f"kreq-{uuid.uuid4().hex[:16]}"
        submitted_at = _utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO knowledge_change_requests("
                "request_id, action, document_id, proposed_record_json, target_version, "
                "status, submitted_by_user_id, submitted_by_username, submitted_at"
                ") VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    request_id,
                    action,
                    document_id,
                    _json(proposed_record) if proposed_record is not None else None,
                    target_version,
                    submitted_by_user_id,
                    submitted_by_username,
                    submitted_at,
                ),
            )
        return self.get_knowledge_change_request(request_id) or {}

    def _knowledge_request_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            **dict(row),
            "proposed_record": _parse_json(row["proposed_record_json"], None),
        }

    def get_knowledge_change_request(self, request_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM knowledge_change_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return self._knowledge_request_dict(row) if row is not None else None

    def list_knowledge_change_requests(
        self,
        *,
        status: str | None = None,
        submitted_by_user_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM knowledge_change_requests WHERE 1 = 1"
        params: list[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if submitted_by_user_id is not None:
            query += " AND submitted_by_user_id = ?"
            params.append(int(submitted_by_user_id))
        query += " ORDER BY submitted_at DESC, request_id DESC LIMIT ?"
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._knowledge_request_dict(row) for row in rows]

    def review_knowledge_change_request(
        self,
        request_id: str,
        *,
        reviewer_user_id: int,
        reviewer_username: str,
        decision: str,
        review_note: str | None = None,
    ) -> dict[str, Any]:
        if decision not in {"approved", "rejected"}:
            raise PersistenceError("审批结果只能是 approved 或 rejected")
        request = self.get_knowledge_change_request(request_id)
        if request is None:
            raise PersistenceError("知识变更申请不存在")
        if request["status"] != "pending":
            raise PersistenceError("该知识变更申请已经处理")
        if int(request["submitted_by_user_id"]) == int(reviewer_user_id):
            raise PersistenceError("提交人与审批人不能是同一用户")
        reviewed_at = _utc_now()
        with self._connect() as connection:
            connection.execute(
                "UPDATE knowledge_change_requests SET status = ?, reviewed_by_user_id = ?, "
                "reviewed_by_username = ?, reviewed_at = ?, review_note = ? "
                "WHERE request_id = ? AND status = 'pending'",
                (
                    decision,
                    int(reviewer_user_id),
                    reviewer_username,
                    reviewed_at,
                    review_note,
                    request_id,
                ),
            )
        return self.get_knowledge_change_request(request_id) or {}
