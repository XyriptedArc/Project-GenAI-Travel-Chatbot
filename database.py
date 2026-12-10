"""
SQLite persistence layer for the Personal Travel Chatbot.
Handles user authentication, first-time Puter.js onboarding gate, theme preference,
saved conversations (auto-resuming latest chat), account deletion, and ML feedback logs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "travel_chatbot.db"

PBKDF2_ITERATIONS = 160_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all tables if they do not exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                puter_linked INTEGER NOT NULL DEFAULT 0,
                puter_username TEXT NOT NULL DEFAULT '',
                theme TEXT NOT NULL DEFAULT 'dark',
                last_conversation_id INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                intent TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.0,
                attachments_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                corrected_intent TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                helpful INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_user
                ON conversations(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_conv
                ON messages(conversation_id, id ASC);
            """
        )


def _hash_password(password: str, salt: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _row_to_user(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "username": str(row["username"]),
        "puter_linked": bool(row["puter_linked"]),
        "puter_username": str(row["puter_username"] or ""),
        "theme": str(row["theme"] or "dark"),
        "last_conversation_id": row["last_conversation_id"],
        "created_at": str(row["created_at"]),
    }


def register_user(username: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Register a new user. Newly registered users start with puter_linked=0."""
    clean_user = username.strip()
    if len(clean_user) < 3 or len(clean_user) > 32:
        return False, "Username must be between 3 and 32 characters.", None
    if not all(ch.isalnum() or ch in "_-." for ch in clean_user):
        return False, "Username may only contain letters, numbers, '_', '-', or '.'.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None

    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    now = _utc_now()

    try:
        with _connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, password_hash, salt, puter_linked, theme, created_at)
                VALUES (?, ?, ?, 0, 'dark', ?)
                """,
                (clean_user, pw_hash, salt, now),
            )
            user_id = cur.lastrowid
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    except sqlite3.IntegrityError:
        return False, "That username is already registered. Please log in or pick another.", None

    return (
        True,
        "Account registered! Please sign in to your Puter.js account to unlock the Travel Chatbot.",
        _row_to_user(row),
    )


def authenticate_user(username: str, password: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify username and password."""
    clean_user = username.strip()
    if not clean_user or not password:
        return False, "Please enter both username and password.", None

    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? COLLATE NOCASE", (clean_user,)
        ).fetchone()

    if row is None:
        return False, "Invalid username or password.", None

    candidate_hash = _hash_password(password, str(row["salt"]))
    if not hmac.compare_digest(candidate_hash, str(row["password_hash"])):
        return False, "Invalid username or password.", None

    return True, "Signed in successfully.", _row_to_user(row)


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row)


def set_puter_linked(user_id: int, linked: bool = True, puter_username: str = "") -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET puter_linked = ?, puter_username = ? WHERE id = ?",
            (1 if linked else 0, puter_username.strip(), user_id),
        )


def set_user_theme(user_id: int, theme: str) -> None:
    safe_theme = "light" if theme == "light" else "dark"
    with _connect() as conn:
        conn.execute("UPDATE users SET theme = ? WHERE id = ?", (safe_theme, user_id))


def delete_user_account(user_id: int, password: str) -> Tuple[bool, str]:
    """Permanently delete a user account and all their conversations/messages after verifying password."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            return False, "Account not found."

        candidate_hash = _hash_password(password, str(row["salt"]))
        if not hmac.compare_digest(candidate_hash, str(row["password_hash"])):
            return False, "Incorrect password. Account deletion cancelled."

        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

    return True, "Your account and all saved conversations have been permanently deleted."


def create_conversation(user_id: int, title: str = "New Travel Chat") -> Dict[str, Any]:
    now = _utc_now()
    clean_title = (title.strip() or "New Travel Chat")[:80]
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO conversations (user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, clean_title, now, now),
        )
        conv_id = int(cur.lastrowid)
        conn.execute(
            "UPDATE users SET last_conversation_id = ? WHERE id = ?", (conv_id, user_id)
        )
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    return dict(row)


def get_user_conversations(user_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT c.*, COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            WHERE c.user_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.id DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation_by_id(user_id: int, conversation_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def get_latest_or_create_conversation(user_id: int) -> Dict[str, Any]:
    """Return the user's most recent conversation so they continue right where they left off."""
    user = get_user_by_id(user_id)
    if user and user.get("last_conversation_id"):
        conv = get_conversation_by_id(user_id, int(user["last_conversation_id"]))
        if conv:
            return conv

    convs = get_user_conversations(user_id)
    if convs:
        latest = convs[0]
        set_last_conversation(user_id, int(latest["id"]))
        return latest

    return create_conversation(user_id, "Travel Planning Session")


def set_last_conversation(user_id: int, conversation_id: int) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET last_conversation_id = ? WHERE id = ?",
            (conversation_id, user_id),
        )


def rename_conversation(user_id: int, conversation_id: int, new_title: str) -> None:
    clean = (new_title.strip() or "Travel Chat")[:80]
    with _connect() as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (clean, _utc_now(), conversation_id, user_id),
        )


def delete_conversation(user_id: int, conversation_id: int) -> None:
    with _connect() as conn:
        conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        # Re-point last_conversation_id to newest remaining chat if needed
        row = conn.execute(
            "SELECT id FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        next_id = int(row["id"]) if row else None
        conn.execute(
            "UPDATE users SET last_conversation_id = ? WHERE id = ?", (next_id, user_id)
        )


def add_message(
    user_id: int,
    conversation_id: int,
    role: str,
    content: str,
    model: str = "",
    intent: str = "",
    confidence: float = 0.0,
    attachments: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Append a message to a conversation, auto-title from first user message, and update recency."""
    now = _utc_now()
    attachments_json = json.dumps(attachments or [], ensure_ascii=False)

    with _connect() as conn:
        conv = conn.execute(
            "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conv is None:
            raise ValueError("Conversation not found or unauthorized.")

        cur = conn.execute(
            """
            INSERT INTO messages
                (conversation_id, role, content, model, intent, confidence, attachments_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                role,
                content,
                model,
                intent,
                float(confidence),
                attachments_json,
                now,
            ),
        )
        msg_id = int(cur.lastrowid)

        # Auto-title new conversations from the first meaningful user prompt
        if role == "user" and str(conv["title"]) in (
            "New Travel Chat",
            "Travel Planning Session",
        ):
            snippet = " ".join(content.strip().split())
            if snippet:
                auto_title = snippet[:52] + ("..." if len(snippet) > 52 else "")
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (auto_title, now, conversation_id),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )
        else:
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

        conn.execute(
            "UPDATE users SET last_conversation_id = ? WHERE id = ?",
            (conversation_id, user_id),
        )
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()

    item = dict(row)
    item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
    return item


def get_messages(user_id: int, conversation_id: int) -> List[Dict[str, Any]]:
    with _connect() as conn:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ).fetchone()
        if conv is None:
            return []

        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["attachments"] = json.loads(item.pop("attachments_json", "[]") or "[]")
        except json.JSONDecodeError:
            item["attachments"] = []
        results.append(item)
    return results


def add_feedback(
    user_id: int,
    query: str,
    predicted_intent: str,
    corrected_intent: str,
    confidence: float,
    helpful: bool,
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO feedback_log
                (user_id, query, predicted_intent, corrected_intent, confidence, helpful, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                query.strip(),
                predicted_intent.strip(),
                corrected_intent.strip(),
                float(confidence),
                1 if helpful else 0,
                _utc_now(),
            ),
        )


def get_feedback_rows(limit: int = 300) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM feedback_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


init_db()
