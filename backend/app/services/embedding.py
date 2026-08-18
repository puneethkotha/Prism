import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings


class EmbeddingService:
    def __init__(self):
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(settings.embedding_model)
        return self._model

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def embed_batch(self, texts: list[str], batch_size: int = 256) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vectors.tolist()

    def text_for_embedding(self, title: str, raw_text: str) -> str:
        """Build the text we embed: the real product text (title + description +
        features + categories), not the synthesized tag string.

        Phase-0 fix: the original pipeline embedded the tagger's output
        (title + category + subcategory + key_features + use_case), which
        capped retrieval quality at whatever the rule tagger captured. We now
        embed the product's own text so semantic search runs over the source,
        not over a lossy summary of it.
        """
        raw = (raw_text or "").strip()
        title = (title or "").strip()
        if raw.lower().startswith(title.lower()):
            return raw[:2000]
        return f"{title}. {raw}".strip()[:2000]


embedding_service = EmbeddingService()
