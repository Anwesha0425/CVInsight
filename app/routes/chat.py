"""Chat and agentic routing endpoints — /ask and /agent (tenant-scoped)."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.agent.recruiter_agent import run_recruiter_agent
from app.repository import get_all_candidates
from app.routes.auth import get_current_recruiter_id
from app.services.retrieval_service import ask_candidates_question

chat_bp = Blueprint("chat", __name__)


@chat_bp.route("/ask", methods=["POST"])
def ask():
    recruiter_id = get_current_recruiter_id()
    if recruiter_id is None:
        return jsonify({"error": "Authentication required. Please log in."}), 401

    data = request.get_json() or {}
    query = data.get("query", "").strip()
    mode = data.get("mode", "rag")

    if not query:
        return jsonify({"answer": "Please ask a valid question."}), 400

    if mode == "agent":
        result = run_recruiter_agent(query, recruiter_id=recruiter_id)
        return jsonify(
            {
                "answer": result.get("answer", "No response generated."),
                "tool_calls": result.get("tool_calls", []),
                "mode": "agent",
            }
        )

    all_candidates = get_all_candidates(recruiter_id)
    answer = ask_candidates_question(query, all_candidates, recruiter_id=recruiter_id)
    return jsonify({"answer": answer, "mode": "rag"})


@chat_bp.route("/agent", methods=["POST"])
def agent_endpoint():
    recruiter_id = get_current_recruiter_id()
    if recruiter_id is None:
        return jsonify({"error": "Authentication required. Please log in."}), 401

    data = request.get_json() or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"answer": "Please provide a query for the recruiter agent."}), 400
    return jsonify(run_recruiter_agent(query, recruiter_id=recruiter_id))
