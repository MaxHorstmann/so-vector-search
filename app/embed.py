"""Text cleaning and embedding, shared by the ingest job and the API."""
import html
import os
import re

import numpy as np

MODEL_NAME = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DIM = 384
# The model truncates at 256 word pieces (~1000 chars); don't embed more than that.
EMBED_BODY_CHARS = int(os.environ.get("EMBED_BODY_CHARS", "1000"))

_TAG_RE = re.compile(r"<[^>]*>")
_WS_RE = re.compile(r"\s+")
_model = None


def strip_html(raw: str) -> str:
    """Remove tags, decode entities and collapse whitespace."""
    text = _TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def embed_text(title: str, body_text: str) -> str:
    """The string that gets embedded: title plus the start of the body."""
    return f"{title}. {body_text[:EMBED_BODY_CHARS]}".strip()


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return L2-normalised float32 embeddings, shape (len(texts), 384)."""
    vecs = get_model().encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return vecs.astype(np.float32)
