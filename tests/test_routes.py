"""Integration tests for auth, multi-tenant recruiter isolation, routes, and evidence UI."""
import io
from unittest.mock import patch

import pytest


@pytest.fixture()
def app_instance(tmp_path, monkeypatch):
    """Create an isolated Flask app backed by temporary DB, uploads, and vector index."""
    from app.config import settings

    monkeypatch.setattr(settings, "db_path", str(tmp_path / "test_candidates.db"))
    monkeypatch.setattr(settings, "upload_folder", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "vector_index_dir", str(tmp_path / "vector_index"))

    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    return app


def _register_and_login(client, username: str, password: str = "secret123"):
    resp = client.post("/register", json={"username": username, "password": password})
    assert resp.status_code == 201
    return resp.get_json()["recruiter"]


def test_index_and_health_endpoints(app_instance):
    client = app_instance.test_client()
    assert client.get("/").status_code == 200

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json() == {
        "status": "ok",
        "database": "ok",
        "candidates_count": 0,
        "recruiters_count": 0,
    }


def test_protected_routes_require_login(app_instance):
    client = app_instance.test_client()
    assert client.post("/matcher", data={"job_description": "Python"}).status_code == 401
    assert client.post("/ask", json={"query": "Python"}).status_code == 401
    assert client.post("/agent", json={"query": "Python"}).status_code == 401
    assert client.get("/me").status_code == 401


def test_matcher_displays_verified_evidence_quotes(app_instance):
    client = app_instance.test_client()
    _register_and_login(client, "recruiter_a")

    resume_bytes = io.BytesIO(b"Projects:\nBuilt 4 APIs for a college portal using Flask and PostgreSQL.")
    mock_insight = {
        "match_score": 92,
        "matched_skills": ["Flask"],
        "skill_evidence": [
            {"skill": "Flask", "quote": "Built 4 APIs for a college portal using Flask", "verified": True}
        ],
        "missing_skills": ["kubernetes"],
        "reasoning": "Strong backend Python/Flask fit.",
        "extracted_skills": ["Flask"],
        "match_reasoning": "Strong backend Python/Flask fit.",
    }

    with (
        patch("app.routes.matcher.get_similarity_scores", return_value=[0.88]),
        patch("app.routes.matcher.generate_resume_insights", return_value=mock_insight),
        patch("app.routes.matcher.add_candidate_to_index"),
    ):
        resp = client.post(
            "/matcher",
            data={
                "job_description": "Looking for Flask backend developer",
                "resumes": (resume_bytes, "alice_resume.txt"),
            },
            content_type="multipart/form-data",
        )

    assert resp.status_code == 200
    assert b"alice_resume.txt" in resp.data
    assert b"Verified quote" in resp.data
    assert b"Built 4 APIs for a college portal using Flask" in resp.data


def test_recruiter_tenant_isolation(app_instance):
    """Recruiter B must never see candidates uploaded by Recruiter A."""
    client_a = app_instance.test_client()
    client_b = app_instance.test_client()

    _register_and_login(client_a, "tenant_a")
    _register_and_login(client_b, "tenant_b")

    with (
        patch("app.routes.matcher.get_similarity_scores", return_value=[0.9]),
        patch(
            "app.routes.matcher.generate_resume_insights",
            return_value={
                "match_score": 90,
                "matched_skills": ["python"],
                "skill_evidence": [],
                "missing_skills": [],
                "reasoning": "Match.",
            },
        ),
        patch("app.routes.matcher.add_candidate_to_index"),
    ):
        resp_a = client_a.post(
            "/matcher",
            data={
                "job_description": "Python role",
                "resumes": (io.BytesIO(b"Tenant A private candidate Python"), "secret_alice.txt"),
            },
            content_type="multipart/form-data",
        )
    assert resp_a.status_code == 200
    assert b"secret_alice.txt" in resp_a.data

    # Tenant B should see an empty workspace on both /matcher and /ask
    resp_b = client_b.post("/matcher", data={"job_description": "Python role"})
    assert resp_b.status_code == 200
    assert b"No candidates in your workspace" in resp_b.data
    assert b"secret_alice.txt" not in resp_b.data

    ask_b = client_b.post("/ask", json={"query": "Who knows Python?", "mode": "rag"})
    assert ask_b.status_code == 200
    assert "No candidates available in your workspace" in ask_b.get_json()["answer"]


def test_ask_validation_and_agent_mode(app_instance):
    client = app_instance.test_client()
    rec = _register_and_login(client, "recruiter_c")

    assert client.post("/ask", json={"query": ""}).status_code == 400
    assert client.post("/agent", json={}).status_code == 400

    mock_agent_out = {
        "query": "Find docker devs",
        "answer": "Found 1 candidate with Docker.",
        "tool_calls": [{"tool": "filter_candidates_by_skill", "args": {"skill_name": "docker"}}],
    }
    with patch("app.routes.chat.run_recruiter_agent", return_value=mock_agent_out) as agent_mock:
        agent_resp = client.post("/ask", json={"query": "Find docker devs", "mode": "agent"})
    assert agent_resp.status_code == 200
    assert agent_mock.call_args.kwargs["recruiter_id"] == rec["id"]
    assert agent_resp.get_json()["tool_calls"][0]["tool"] == "filter_candidates_by_skill"
