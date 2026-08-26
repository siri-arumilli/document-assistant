from __future__ import annotations

"""Local embedding model wrapper (sentence-transformers, no external API needed).

Reused from the Level 2/3 RAG pipeline (rag-document-assistant/embeddings.py)
so the model, dimensionality, and normalization stay consistent with that
prior work.
"""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings, returning normalized vectors (cosine-ready)."""
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()
