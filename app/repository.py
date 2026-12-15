"""SQLite repository for multi-tenant recruiters and scoped candidate records."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash

logger = logging.getLogger(__name__)


def _db_path() -> str:
    from app.config import settings

    return settings.db_path


def get_connection() -> Optional[sqlite3.Connection]:
    """Open a SQLite connection with dictionary-like row access and FK enforcement."""
    try:
        path = _db_path()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn
    except Exception as exc:
        logger.error("DB connection error: %s", exc)
        return None


def init_db() -> None:
    """Create recruiters and candidates tables (and migrate legacy schemas safely)."""
    conn = get_connection()
    if not conn:
        return
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recruiters (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recruiter_id INTEGER NOT NULL DEFAULT 1,
                filename TEXT NOT NULL,
                content TEXT NOT NULL,
                extracted_skills TEXT,
                upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(recruiter_id, filename),
                FOREIGN KEY(recruiter_id) REFERENCES recruiters(id) ON DELETE CASCADE
            )
            """
        )
        # Migrate legacy DBs missing recruiter_id column
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(candidates)").fetchall()}
        if "recruiter_id" not in cols:
            conn.execute("ALTER TABLE candidates ADD COLUMN recruiter_id INTEGER NOT NULL DEFAULT 1")
        conn.commit()
        logger.info("SQLite database initialised.")
    except Exception as exc:
        logger.error("DB init error: %s", exc)
    finally:
        conn.close()


def create_recruiter(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Register a new recruiter account; returns user dict or None if username exists."""
    username_clean = username.strip().lower()
    if not username_clean or not password:
        return None
    conn = get_connection()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        pw_hash = generate_password_hash(password)
        cur.execute(
            "INSERT INTO recruiters (username, password_hash) VALUES (?, ?)",
            (username_clean, pw_hash),
        )
        conn.commit()
        return {"id": cur.lastrowid, "username": username_clean}
    except sqlite3.IntegrityError:
        return None
    except Exception as exc:
        logger.error("Error creating recruiter: %s", exc)
        return None
    finally:
        conn.close()


def authenticate_recruiter(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify recruiter credentials and return {id, username} on success."""
    username_clean = username.strip().lower()
    conn = get_connection()
    if not conn:
        return None
    try:
        row = conn.execute(
            "SELECT id, username, password_hash FROM recruiters WHERE username = ?",
            (username_clean,),
        ).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            return {"id": row["id"], "username": row["username"]}
        return None
    except Exception as exc:
        logger.error("Auth error: %s", exc)
        return None
    finally:
        conn.close()


def get_recruiter_by_id(recruiter_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a recruiter profile by ID."""
    conn = get_connection()
    if not conn:
        return None
    try:
        row = conn.execute(
            "SELECT id, username FROM recruiters WHERE id = ?",
            (recruiter_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def add_candidate(recruiter_id: int, filename: str, content: str, extracted_skills) -> Optional[int]:
    """Insert a candidate scoped to a specific recruiter, preventing duplicates per tenant."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM candidates WHERE recruiter_id = ? AND filename = ?",
            (recruiter_id, filename),
        )
        if cur.fetchone():
            logger.info("Candidate '%s' already exists for recruiter %s — skipped.", filename, recruiter_id)
            return None
        cur.execute(
            "INSERT INTO candidates (recruiter_id, filename, content, extracted_skills) VALUES (?, ?, ?, ?)",
            (recruiter_id, filename, content, json.dumps(list(extracted_skills))),
        )
        conn.commit()
        return cur.lastrowid
    except Exception as exc:
        logger.error("DB insert error: %s", exc)
        return None
    finally:
        conn.close()


def get_all_candidates(recruiter_id: int) -> List[Dict[str, Any]]:
    """Return all candidates belonging strictly to the given recruiter."""
    conn = get_connection()
    if not conn:
        return []
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, recruiter_id, filename, content, extracted_skills "
            "FROM candidates WHERE recruiter_id = ? ORDER BY upload_date DESC",
            (recruiter_id,),
        )
        return [dict(row) for row in cur.fetchall()]
    except Exception as exc:
        logger.error("DB fetch error: %s", exc)
        return []
    finally:
        conn.close()


def check_db_health() -> Dict[str, Any]:
    """Verify database connectivity and return aggregate counts for /health."""
    conn = get_connection()
    if not conn:
        return {"healthy": False, "candidates_count": 0, "recruiters_count": 0}
    try:
        cand_row = conn.execute("SELECT COUNT(*) AS cnt FROM candidates").fetchone()
        rec_row = conn.execute("SELECT COUNT(*) AS cnt FROM recruiters").fetchone()
        return {
            "healthy": True,
            "candidates_count": int(cand_row["cnt"]) if cand_row else 0,
            "recruiters_count": int(rec_row["cnt"]) if rec_row else 0,
        }
    except Exception as exc:
        logger.error("DB health check failed: %s", exc)
        return {"healthy": False, "candidates_count": 0, "recruiters_count": 0}
    finally:
        conn.close()
