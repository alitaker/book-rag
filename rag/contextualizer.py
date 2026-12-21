"""Contextual Retrieval: ogni chunk riceve un contesto generato dall'LLM locale.

Il contesto viene anteposto al chunk sia per l'embedding sia per BM25, come
descritto nella tecnica "Contextual Retrieval" di Anthropic. I risultati sono
memoizzati su disco per non rigenerarli a ogni re-ingestion.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .chunking import Chunk
from .config import Config
from .extract import Document
from .llm import LLM, LLMError
from .utils import append_jsonl, clean_context, iter_jsonl, sha256_text, truncate

log = logging.getLogger(__name__)


def _fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class Contextualizer:
    def __init__(self, cfg: Config, llm: LLM):
        self.cfg = cfg
        self.llm = llm
        self.enabled = bool(cfg.get_path("contextual.enabled", True))
        self.max_doc_chars = int(cfg.get_path("contextual.max_doc_chars", 6000))
        self.max_context_chars = int(cfg.get_path("contextual.max_context_chars", 600))
        self.skip_short = int(cfg.get_path("contextual.skip_short_chunks", 200))
        self.use_cache = bool(cfg.get_path("contextual.cache", True))
        self.concurrency = max(1, int(cfg.get_path("llm.concurrency", 2)))
        self.language = str(cfg.get_path("llm.language", "it"))
        self.model = str(cfg.get_path("llm.model", "qwen3:4b"))
        self.cache_path = Path(cfg.get_path("paths.cache_dir")) / "context_cache.jsonl"
        self._cache: Dict[str, str] = {}
        if self.use_cache:
            self._load_cache()

    def _load_cache(self) -> None:
        for rec in iter_jsonl(self.cache_path):
            if rec.get("key") and rec.get("context"):
                self._cache[str(rec["key"])] = str(rec["context"])
        if self._cache:
            log.info("Context cache: %d voci", len(self._cache))

    def _key(self, doc: Document, chunk: Chunk) -> str:
        return sha256_text(f"{self.model}|{doc.title}|{chunk.text}")

    def _fallback(self, doc: Document, chunk: Chunk) -> str:
        where = []
        if chunk.chapter:
            where.append(f"capitolo «{chunk.chapter}»")
        if chunk.page:
            where.append(f"pagina {chunk.page}")
        loc = f" ({', '.join(where)})" if where else ""
        return f"Estratto da «{doc.title}»{loc}."

    def _prompt(self, doc: Document, chunk: Chunk, doc_excerpt: str) -> str:
        where = []
        if chunk.chapter:
            where.append(f"capitolo: {chunk.chapter}")
        if chunk.page:
            where.append(f"pagina: {chunk.page}")
        location = "; ".join(where) or "n/d"
        return (
            "CONTEXT_SENTENCE\n"
            "Sei un assistente che migliora un indice di ricerca documentale.\n"
            f"Documento: «{doc.title}»" + (f" di {doc.author}" if doc.author else "") + "\n"
            f"Posizione del chunk: {location}\n\n"
            "Inizio del documento (per il contesto generale):\n"
            f"{doc_excerpt}\n\n"
            "Chunk da contestualizzare:\n"
            f"{truncate(chunk.text, 2000)}\n\n"
            f"Scrivi 1-2 frasi in {self.language} (massimo 60 parole) che spieghino di cosa parla "
            "questo chunk e come si colloca nel documento. Non ripetere il testo del chunk, non "
            "aggiungere informazioni non presenti. Rispondi solo con le frasi."
        )

    def contextualize_one(self, doc: Document, chunk: Chunk, doc_excerpt: Optional[str] = None) -> str:
        if not self.enabled:
            return ""
        if len(chunk.text) < self.skip_short:
            return self._fallback(doc, chunk)

        key = self._key(doc, chunk)
        if self.use_cache and key in self._cache:
            return self._cache[key]

        excerpt = doc_excerpt if doc_excerpt is not None else truncate(doc.text, self.max_doc_chars)
        try:
            raw = self.llm.complete(
                self._prompt(doc, chunk, excerpt),
                temperature=0.0,
                max_tokens=120,
            )
            context = clean_context(raw, max_chars=self.max_context_chars)
            if len(context) < 15:
                context = self._fallback(doc, chunk)
        except LLMError as exc:
            log.warning("Contextualization fallita (%s), uso fallback", exc)
            context = self._fallback(doc, chunk)

        if self.use_cache:
            self._cache[key] = context
            append_jsonl(self.cache_path, {"key": key, "context": context, "doc_id": doc.doc_id})
        return context

    def contextualize(self, doc: Document, chunks: Sequence[Chunk], progress: bool = True) -> int:
        """Applica il contesto a tutti i chunk (in parallelo, ordine preservato)."""
        if not self.enabled or not chunks:
            for c in chunks:
                c.context = ""
                c.contextual_text = c.text
            return 0

        excerpt = truncate(doc.text, self.max_doc_chars)
        done = 0
        started = time.monotonic()
        total = len(chunks)
        step = max(1, min(50, total // 20))
        if self.concurrency <= 1:
            for chunk in chunks:
                chunk.context = self.contextualize_one(doc, chunk, excerpt)
                chunk.contextual_text = chunk.retrieval_text()
                done += 1
                if progress and (done % step == 0 or done == total):
                    rate = done / max(1e-9, time.monotonic() - started)
                    log.info(
                        "Contextual retrieval: %d/%d (%.1f chunk/s, ETA %s)",
                        done, total, rate, _fmt_eta((total - done) / max(1e-9, rate)),
                    )
            return done

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = {
                pool.submit(self.contextualize_one, doc, chunk, excerpt): chunk for chunk in chunks
            }
            for fut in as_completed(futures):
                chunk = futures[fut]
                try:
                    chunk.context = fut.result()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Contesto fallito per chunk %s: %s", chunk.id, exc)
                    chunk.context = self._fallback(doc, chunk)
                chunk.contextual_text = chunk.retrieval_text()
                done += 1
                if progress and (done % step == 0 or done == total):
                    elapsed = max(1e-9, time.monotonic() - started)
                    rate = done / elapsed
                    log.info(
                        "Contextual retrieval: %d/%d (%.1f chunk/s, ETA %s)",
                        done, total, rate, _fmt_eta((total - done) / max(1e-9, rate)),
                    )
        return done
