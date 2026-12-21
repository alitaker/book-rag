"""Embedding locali con fallback deterministico per ambienti senza torch."""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

from .config import Config
from .utils import configure_hf_offline

log = logging.getLogger(__name__)


class Embedder:
    """Wrapper su sentence-transformers, con fallback hashing (test/offline)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.provider = str(cfg.get_path("embeddings.provider", "sentence_transformers")).lower()
        self.model_name = str(cfg.get_path("embeddings.model", "BAAI/bge-m3"))
        self.device = str(cfg.get_path("embeddings.device", "cpu"))
        self.batch_size = int(cfg.get_path("embeddings.batch_size", 16))
        self.normalize = bool(cfg.get_path("embeddings.normalize", True))
        self.query_prefix = str(cfg.get_path("embeddings.query_prefix", "") or "")
        self.passage_prefix = str(cfg.get_path("embeddings.passage_prefix", "") or "")
        self.fallback_dim = int(cfg.get_path("embeddings.fallback_dim", 512))
        self._model = None
        self._fallback = None
        self._dim: Optional[int] = None

    # ------------------------------------------------------------------
    @property
    def dim(self) -> int:
        if self._dim is None:
            self._load()
        assert self._dim is not None
        return self._dim

    def _load(self) -> None:
        if self.provider == "hashing":
            self._init_fallback()
            return
        configure_hf_offline(bool(self.cfg.get_path("embeddings.offline", False)))
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            log.info("Carico embedder %s su %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
            get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension"
            )
            self._dim = int(get_dim())
            log.info("Embedder pronto, dimensione=%d", self._dim)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "sentence-transformers non disponibile (%s). Uso fallback hashing: "
                "qualita' ridotta, adatto solo a test. Installa torch + sentence-transformers.",
                exc,
            )
            self.provider = "hashing"
            self._init_fallback()

    def _init_fallback(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        log.info("Embedder fallback hashing, dimensione=%d", self.fallback_dim)
        self._fallback = HashingVectorizer(
            n_features=self.fallback_dim,
            alternate_sign=False,
            norm="l2",
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=True,
            token_pattern=r"(?u)\b\w\w+\b",
        )
        self._dim = self.fallback_dim

    # ------------------------------------------------------------------
    def encode(self, texts: Sequence[str], is_query: bool = False, batch_size: Optional[int] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._model is None and self._fallback is None:
            self._load()
        prefix = self.query_prefix if is_query else self.passage_prefix
        prepared = [prefix + t for t in texts] if prefix else list(texts)

        if self._model is not None:
            vecs = self._model.encode(
                prepared,
                batch_size=batch_size or self.batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.asarray(vecs, dtype=np.float32)

        assert self._fallback is not None
        vecs = self._fallback.transform(prepared).astype(np.float32).toarray()
        if self.normalize:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vecs = vecs / norms
        return vecs

    def encode_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode([text], is_query=is_query)[0]

    def info(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model_name if self._model is not None else f"hashing-{self.fallback_dim}",
            "dim": self.dim,
            "device": self.device,
        }
