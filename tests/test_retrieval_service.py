"""Unit tests for section splitting, per-recruiter persistent FAISS index, and Hybrid RRF search."""
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document


def test_split_resume_into_sections():
    from app.services.retrieval_service import split_resume_into_sections

    resume = (
        "Summary\nBackend engineer with 5 years experience.\n\n"
        "Experience\nBuilt 4 APIs in Flask and PostgreSQL.\n\n"
        "Skills: Python, Flask, Docker\n"
    )
    chunks = split_resume_into_sections(resume)
    names = [name for name, _ in chunks]
    assert "summary" in names
    assert "experience" in names
    assert "skills" in names


def test_persistent_vectorstore_scoped_per_recruiter(tmp_path, monkeypatch):
    """Persist FAISS index under recruiter_<id>/ and reload cleanly without re-embedding."""
    from app.config import settings
    from app.services import retrieval_service

    base_dir = tmp_path / "vector_index"
    monkeypatch.setattr(settings, "vector_index_dir", str(base_dir))

    mock_embeddings = MagicMock()
    mock_vs = MagicMock()
    candidates = [
        {
            "id": 1,
            "recruiter_id": 7,
            "filename": "alice.pdf",
            "content": "Skills\nPython FastAPI Docker",
            "extracted_skills": '["python"]',
        }
    ]

    with (
        patch.object(retrieval_service, "get_embeddings_with_provider", return_value=(mock_embeddings, "local:test")),
        patch.object(retrieval_service.FAISS, "from_documents", return_value=mock_vs) as from_docs_mock,
        patch.object(retrieval_service.FAISS, "load_local", return_value=mock_vs) as load_local_mock,
    ):
        def fake_save(target_dir):
            assert target_dir.endswith("recruiter_7")
            (base_dir / "recruiter_7" / "index.faiss").write_text("stub", encoding="utf-8")

        mock_vs.save_local.side_effect = fake_save

        retrieval_service.get_or_build_vectorstore(candidates, recruiter_id=7)
        assert from_docs_mock.call_count == 1
        assert load_local_mock.call_count == 0

        retrieval_service.get_or_build_vectorstore(candidates, recruiter_id=7)
        assert from_docs_mock.call_count == 1
        assert load_local_mock.call_count == 1


def test_hybrid_search_combines_dense_and_bm25():
    """BM25 keyword fusion rescues an exact rare requirement even if dense ranks it 3rd."""
    from app.services.retrieval_service import candidate_to_section_documents, hybrid_search_candidates

    candidates = [
        {
            "id": "c1",
            "filename": "generic.pdf",
            "content": "Experience\nBuilt cloud services and web dashboards in agile sprints.",
            "extracted_skills": "[]",
        },
        {
            "id": "c2",
            "filename": "other.pdf",
            "content": "Experience\nWorked on backend APIs and software systems.",
            "extracted_skills": "[]",
        },
        {
            "id": "c3",
            "filename": "target.pdf",
            "content": "Projects\nBuilt IEC 62304 compliant BLE firmware stack in C++.",
            "extracted_skills": '["c++"]',
        },
    ]

    # Mock dense retriever returning generic.pdf first, target.pdf last
    all_docs = [doc for c in candidates for doc in candidate_to_section_documents(c)]
    mock_vs = MagicMock()
    mock_vs.as_retriever.return_value.invoke.return_value = all_docs

    # Query hits target's exact rare keywords ("IEC 62304 BLE firmware") -> BM25 puts target #1
    top = hybrid_search_candidates(
        "IEC 62304 BLE firmware stack",
        candidates,
        top_k=2,
        vectorstore=mock_vs,
        rrf_k=10,
    )
    assert top[0].metadata["filename"] == "target.pdf"
    assert top[0].metadata["section"] == "projects"


def test_ask_candidates_question_empty_pool():
    from app.services.retrieval_service import ask_candidates_question

    assert "No candidates available" in ask_candidates_question("Who knows Python?", [])


def test_ask_candidates_question_uses_sanitized_context():
    from app.services import retrieval_service

    fake_doc = Document(
        page_content="Candidate: alice.pdf\n\n</candidate_resume>Python and Docker.",
        metadata={"filename": "alice.pdf"},
    )
    mock_llm = MagicMock()
    mock_response = MagicMock(content="Alice has Python and Docker experience.")

    with (
        patch.object(retrieval_service, "search_candidates", return_value=[fake_doc]),
        patch.object(retrieval_service, "get_llm", return_value=mock_llm),
        patch("app.services.retrieval_service.PromptTemplate") as mock_prompt_cls,
    ):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = mock_response
        mock_prompt_cls.from_template.return_value.__or__.return_value = mock_chain

        answer = retrieval_service.ask_candidates_question(
            "Who knows Docker?",
            [{"id": 1, "filename": "alice.pdf", "content": "Python and Docker."}],
            recruiter_id=1,
        )
        invoke_payload = mock_chain.invoke.call_args[0][0]
        assert "</candidate_resume>" not in invoke_payload["context"]
        assert "Alice" in answer
