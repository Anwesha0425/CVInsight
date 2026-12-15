"""LangChain tool definitions with strict per-recruiter tenant isolation and path containment."""
from __future__ import annotations

import contextvars
import json
import logging
import os
from typing import List, Optional

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")

# Thread/task-local recruiter tenant scope set during run_recruiter_agent()
_active_recruiter_id: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "cvinsight_active_recruiter_id", default=None
)


def set_active_recruiter_id(recruiter_id: Optional[int]) -> contextvars.Token:
    return _active_recruiter_id.set(recruiter_id)


def reset_active_recruiter_id(token: contextvars.Token) -> None:
    _active_recruiter_id.reset(token)


def get_active_recruiter_id() -> Optional[int]:
    return _active_recruiter_id.get()


def _is_allowed_document_path(file_path: str, recruiter_id: Optional[int] = None) -> bool:
    """
    Strict path-traversal & tenant-isolation check:
      1. Only allow .pdf, .docx, .txt files (no hidden dotfiles).
      2. Resolve symlinks via os.path.realpath() and reject any path outside
         examples/ or the active recruiter's uploads directory.
    """
    if not file_path or not file_path.lower().endswith(_ALLOWED_EXTENSIONS):
        return False

    basename = os.path.basename(file_path)
    if not basename or basename.startswith("."):
        return False

    from app.config import settings

    resolved_target = os.path.realpath(file_path)
    allowed_roots = [os.path.realpath("examples")]
    if recruiter_id is not None:
        allowed_roots.append(os.path.realpath(os.path.join(settings.upload_folder, f"recruiter_{recruiter_id}")))
    else:
        allowed_roots.append(os.path.realpath(settings.upload_folder))

    for resolved_root in allowed_roots:
        try:
            if os.path.commonpath([resolved_root, resolved_target]) == resolved_root:
                return True
        except ValueError:
            continue
    return False


@tool
def search_candidates_vector_db(query: str, top_k: int = 3) -> str:
    """
    Search candidate resumes belonging to the signed-in recruiter using hybrid
    section-split FAISS semantic similarity + BM25 keyword search.

    Args:
        query: The semantic search query or job description snippet.
        top_k: Number of top matches to retrieve (default 3).
    """
    recruiter_id = get_active_recruiter_id()
    if recruiter_id is None:
        return "Authentication error: recruiter session scope is missing."

    from app.repository import get_all_candidates
    from app.services.retrieval_service import search_candidates

    candidates = get_all_candidates(recruiter_id)
    if not candidates:
        return "No candidates found in your workspace. Please upload resumes first."

    try:
        docs = search_candidates(query, candidates, top_k=max(1, int(top_k)), recruiter_id=recruiter_id)
        return "\n".join(
            f"--- Result {i + 1} [section={doc.metadata.get('section', 'general')}] ---\n{doc.page_content[:600]}...\n"
            for i, doc in enumerate(docs)
        )
    except Exception as exc:
        logger.error("Vector search error: %s", exc)
        return f"Error executing vector search: {exc}"


@tool
def parse_candidate_document(file_path: str) -> str:
    """
    Parse and extract raw text from a candidate resume (PDF, DOCX, or TXT).
    Only files inside examples/ or the recruiter's upload folder are permitted.

    Args:
        file_path: Path to the resume file inside an allowed resume directory.
    """
    from app.services.document_parser import extract_text

    recruiter_id = get_active_recruiter_id()
    if not _is_allowed_document_path(file_path, recruiter_id=recruiter_id):
        return (
            "Access denied: file path must have a supported extension (.pdf, .docx, .txt) "
            "and reside strictly inside an allowed resume directory."
        )

    if not os.path.exists(file_path):
        return f"File not found: {file_path}"

    try:
        text = extract_text(file_path)
        if not text:
            return f"No text extracted from {file_path}."
        return f"Parsed {file_path} ({len(text)} chars):\n\n{text[:1200]}..."
    except Exception as exc:
        logger.error("Document parse error: %s", exc)
        return f"Error parsing {file_path}: {exc}"


@tool
def filter_candidates_by_skill(skill_name: str) -> str:
    """
    Filter the signed-in recruiter's candidates by exact skill metadata tag stored in SQLite.
    Use for specific skill lookups: 'python', 'docker', 'kubernetes', 'aws', etc.

    Args:
        skill_name: The skill to filter by.
    """
    recruiter_id = get_active_recruiter_id()
    if recruiter_id is None:
        return "Authentication error: recruiter session scope is missing."

    from app.repository import get_all_candidates

    candidates = get_all_candidates(recruiter_id)
    if not candidates:
        return "No candidates found in your workspace."

    target = skill_name.strip().lower()
    matched = []
    for c in candidates:
        raw = c.get("extracted_skills", "[]")
        try:
            skills = [s.lower() for s in (json.loads(raw) if isinstance(raw, str) else raw)]
        except Exception:
            skills = []
        if target in skills:
            matched.append({"filename": c["filename"], "skills": skills[:12]})

    if not matched:
        return f"No candidates with skill '{skill_name}'."
    lines = [f"Found {len(matched)} candidate(s) with skill '{skill_name}':"]
    lines += [f"- {m['filename']} (skills: {', '.join(m['skills'])})" for m in matched]
    return "\n".join(lines)


@tool
def ask_recruiter_clarification(question: str) -> str:
    """
    Ask the recruiter a clarifying question when the request is too vague or missing constraints.

    Args:
        question: The specific clarifying question to ask.
    """
    return f"CLARIFICATION_NEEDED: {question}"


TOOLS: List = [
    search_candidates_vector_db,
    filter_candidates_by_skill,
    parse_candidate_document,
    ask_recruiter_clarification,
]
