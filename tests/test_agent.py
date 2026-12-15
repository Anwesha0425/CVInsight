"""Unit tests for LangGraph agent tools and ReAct execution runner."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document


def test_parse_candidate_document_allows_sample_in_examples():
    from app.agent.tools import parse_candidate_document, reset_active_recruiter_id, set_active_recruiter_id

    token = set_active_recruiter_id(1)
    try:
        result = parse_candidate_document.invoke({"file_path": "examples/sample_resume.pdf"})
        assert "Parsed examples/sample_resume.pdf" in result
    finally:
        reset_active_recruiter_id(token)


def test_search_candidates_vector_db_uses_hybrid_search():
    from app.agent.tools import reset_active_recruiter_id, search_candidates_vector_db, set_active_recruiter_id

    mock_candidates = [{"id": 1, "filename": "alice.pdf", "content": "Python", "extracted_skills": '["python"]'}]
    mock_doc = Document(
        page_content="Candidate: alice.pdf\nSkills: ['python']\n\nBuilt 4 APIs in Flask.",
        metadata={"filename": "alice.pdf", "section": "projects"},
    )

    token = set_active_recruiter_id(3)
    try:
        with (
            patch("app.repository.get_all_candidates", return_value=mock_candidates) as repo_mock,
            patch("app.services.retrieval_service.search_candidates", return_value=[mock_doc]) as search_mock,
        ):
            out = search_candidates_vector_db.invoke({"query": "Flask APIs", "top_k": 2})

        repo_mock.assert_called_once_with(3)
        search_mock.assert_called_once_with("Flask APIs", mock_candidates, top_k=2, recruiter_id=3)
        assert "section=projects" in out
        assert "alice.pdf" in out
    finally:
        reset_active_recruiter_id(token)


def test_filter_candidates_by_skill():
    from app.agent.tools import filter_candidates_by_skill, reset_active_recruiter_id, set_active_recruiter_id

    mock_candidates = [
        {"filename": "alice.pdf", "extracted_skills": '["python", "docker", "fastapi"]'},
        {"filename": "bob.pdf", "extracted_skills": '["java", "spring"]'},
    ]
    token = set_active_recruiter_id(1)
    try:
        with patch("app.repository.get_all_candidates", return_value=mock_candidates):
            output = filter_candidates_by_skill.invoke({"skill_name": "Docker"})
        assert "alice.pdf" in output
        assert "bob.pdf" not in output
    finally:
        reset_active_recruiter_id(token)


def test_run_recruiter_agent_extracts_tool_calls():
    from app.agent import recruiter_agent

    tool_msg = SimpleNamespace(
        content="",
        tool_calls=[{"name": "filter_candidates_by_skill", "args": {"skill_name": "python"}}],
    )
    final_msg = SimpleNamespace(content="Alice is a match for Python.", tool_calls=[])

    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {"messages": [tool_msg, final_msg]}

    with patch.object(recruiter_agent, "get_recruiter_agent", return_value=mock_graph):
        result = recruiter_agent.run_recruiter_agent("Who knows Python?", recruiter_id=1)

    assert result["answer"] == "Alice is a match for Python."
    assert result["tool_calls"] == [{"tool": "filter_candidates_by_skill", "args": {"skill_name": "python"}}]
    assert result["total_messages"] == 2
