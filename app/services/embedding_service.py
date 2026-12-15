"""Shared embedding provider and semantic cosine-similarity scoring."""
from __future__ import annotations

import logging
import os
from typing import List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from langchain_core.embeddings import Embeddings

from app.tracing import TraceSpan, observe

logger = logging.getLogger(__name__)

# Single shared SentenceTransformer instance reused across similarity scoring & FAISS fallback
_st_model = None


def _get_st_model():
    """Lazy-load and cache the local SentenceTransformer model once per process."""
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer

        from app.config import settings

        logger.info("Loading SentenceTransformer model '%s'...", settings.st_model_name)
        _st_model = SentenceTransformer(settings.st_model_name)
        logger.info("SentenceTransformer model loaded.")
    return _st_model


class LocalSentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible embeddings wrapper backed by the shared SentenceTransformer model."""

    def __init__(self, st_model=None):
        self._st_model = st_model

    @property
    def st_model(self):
        return self._st_model if self._st_model is not None else _get_st_model()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.st_model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.st_model.encode([text], convert_to_numpy=True)[0].tolist()


def get_embeddings_with_provider() -> Tuple[Embeddings, str]:
    """
    Return the active Embeddings instance along with a stable provider key
    (used by the persistent FAISS index to avoid mixing vector spaces).
    """
    from app.config import settings

    api_key = settings.gemini_api_key or settings.google_api_key
    if api_key:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            emb = GoogleGenerativeAIEmbeddings(
                model=settings.embedding_model,
                api_key=api_key,
            )
            return emb, f"google:{settings.embedding_model}"
        except Exception as exc:
            logger.warning("Google embeddings unavailable, falling back to local: %s", exc)

    return LocalSentenceTransformerEmbeddings(), f"local:{settings.st_model_name}"


def get_embeddings() -> Embeddings:
    """Return GoogleGenerativeAIEmbeddings when configured, or cached local fallback."""
    emb, _ = get_embeddings_with_provider()
    return emb


@observe(name="stage1_semantic_retrieval", as_type="retrieval")
def get_similarity_scores(job_description: str, resumes_text: List[str]) -> List[float]:
    """
    Stage 1 retrieval: compute cosine similarity between a job description and each resume.
    Returns a list of float scores aligned with resumes_text.
    """
    if not job_description or not resumes_text:
        return []

    from sentence_transformers import util

    model = _get_st_model()
    with TraceSpan("sentence_transformer_encode", extra={"num_resumes": len(resumes_text)}):
        job_emb = model.encode(job_description, convert_to_tensor=True)
        resume_embs = model.encode(resumes_text, convert_to_tensor=True)
        cosine_scores = util.cos_sim(job_emb, resume_embs)[0]

    return cosine_scores.tolist()
