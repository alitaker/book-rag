"""Reranker locale: cross-encoder, fallback su similarita' embedding o nessuno."""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np

from .config import Config
from .embeddings import Embedder
from .utils import configure_hf_offline

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, cfg: Config, embedder: Optional[Embedder] = None):
        self.cfg = cfg
        self.enabled = bool(cfg.get_path("reranker.enabled", True))
        self.provider = str(cfg.get_path("reranker.provider", "cross_encoder")).lower()
        self.model_name = str(cfg.get_path("reranker.model", "BAAI/bge-reranker-v2-m3"))
        self.device = str(cfg.get_path("reranker.device", "cpu"))
        self.batch_size = int(cfg.get_path("reranker.batch_size", 16))
        self.max_length = int(cfg.get_path("reranker.max_length", 512))
        self.embedder = embedder
        self._model = None
        if self.enabled and self.provider == "cross_encoder":
            self._load()

    def _load(self) -> None:
        configure_hf_offline(bool(self.cfg.get_path("reranker.offline", False)))
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            log.info("Carico reranker %s su %s", self.model_name, self.device)
            self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
            log.info("Reranker pronto")
        except Exception as exc:  # noqa: BLE001
            log.warning("Cross-encoder non disponibile (%s). Fallback su similarita' embedding.", exc)
            self.provider = "embedding"

    @property
    def active_provider(self) -> str:
        if not self.enabled:
            return "none"
        if self.provider == "cross_encoder" and self._model is None:
            return "embedding" if self.embedder is not None else "none"
        return self.provider

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        provider = self.active_provider
        if provider == "none" or not texts:
            return [0.0] * len(texts)

        if provider == "cross_encoder" and self._model is not None:
            pairs = [(query, t) for t in texts]
            scores = self._model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False, apply_softmax=False
            )
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
            # normalizza in 0..1 con sigmoide (logit -> probabilita')
            return [float(1.0 / (1.0 + np.exp(-s))) for s in scores]

        if self.embedder is None:
            return [0.0] * len(texts)
        q = self.embedder.encode_one(query, is_query=True)
        d = self.embedder.encode(list(texts))
        sims = d @ q
        return [float(x) for x in sims]

    def rerank(self, query: str, items: List[dict], text_key: str = "retrieval_text",
               top_n: Optional[int] = None) -> List[dict]:
        """Aggiunge `rerank_score` e ordina. `items` deve contenere `text_key`."""
        if not items:
            return items
        texts = [str(it.get(text_key) or it.get("text") or "") for it in items]
        scores = self.score(query, texts)
        for it, s in zip(items, scores):
            it["rerank_score"] = s
        ranked = sorted(items, key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        limit = top_n if top_n is not None else int(self.cfg.get_path("reranker.top_n", 8))
        return ranked[:limit]
