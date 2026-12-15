"""Unit tests for the shared embedding_service and similarity scoring."""
import sys
from unittest.mock import MagicMock, patch


def test_empty_inputs_return_empty():
    from app.services.embedding_service import get_similarity_scores

    assert get_similarity_scores("", []) == []
    assert get_similarity_scores("some jd", []) == []


def test_similarity_scores_with_mocked_st():
    """Verify cosine similarity returns expected list without downloading weights."""
    from app.services import embedding_service

    mock_model = MagicMock()
    mock_model.encode.return_value = MagicMock()

    mock_tensor = MagicMock()
    mock_tensor.tolist.return_value = [0.85, 0.42]
    mock_util = MagicMock()
    mock_util.cos_sim.return_value = [mock_tensor]

    with (
        patch.object(embedding_service, "_get_st_model", return_value=mock_model),
        patch.dict(
            sys.modules,
            {"sentence_transformers.util": mock_util, "sentence_transformers": MagicMock(util=mock_util)},
        ),
    ):
        scores = embedding_service.get_similarity_scores("Job description", ["Resume 1", "Resume 2"])
        assert scores == [0.85, 0.42]


def test_get_embeddings_falls_back_to_local(monkeypatch):
    """Ensure get_embeddings returns local wrapper cleanly when API keys are absent."""
    from app.config import settings
    from app.services.embedding_service import LocalSentenceTransformerEmbeddings, get_embeddings_with_provider

    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "google_api_key", "")

    emb, provider = get_embeddings_with_provider()
    assert isinstance(emb, LocalSentenceTransformerEmbeddings)
    assert provider.startswith("local:")
