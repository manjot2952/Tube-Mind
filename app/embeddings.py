"""Step 3: Gemini embeddings prepared for cosine-similarity retrieval."""
import math

from langchain_core.embeddings import Embeddings


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class CosineGeminiEmbeddings(Embeddings):
    """Adds the task prefixes gemini-embedding-2 expects and L2-normalises,
    so that an inner-product search equals cosine similarity."""

    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.inner.embed_documents([f"title: none | text: {t}" for t in texts])
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        return [_unit(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return _unit(self.inner.embed_query(f"task: question answering | query: {text}"))
