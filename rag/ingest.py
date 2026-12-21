"""Pipeline di ingestion progressiva, idempotente e con deduplicazione.

Flusso per ogni file:
  hash file -> dedup file -> estrazione -> dedup contenuto -> chunking
  -> Contextual Retrieval (LLM locale) -> embedding -> topic assignment
  -> upsert Qdrant -> indice BM25 -> catalogo
Al termine: aggiornamento LDA (partial_fit o rebuild) e, se il modello cambia,
riassegnazione dei topic a tutti i chunk esistenti.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from .bm25 import BM25Index
from .chunking import Chunk, chunk_document
from .config import Config
from .contextualizer import Contextualizer
from .embeddings import Embedder
from .extract import Document, discover_files, extract_document
from .llm import LLM
from .store import Catalog, VectorStore, utcnow
from .topics import TopicModel
from .utils import human_size, sha256_file

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    files_seen: int = 0
    files_ingested: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    chunks_new: int = 0
    chunks_existing: int = 0
    contexts_generated: int = 0
    seconds: float = 0.0
    errors: List[str] = field(default_factory=list)
    skipped: List[dict] = field(default_factory=list)
    documents: List[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "files_seen": self.files_seen,
            "files_ingested": self.files_ingested,
            "files_skipped": self.files_skipped,
            "files_failed": self.files_failed,
            "chunks_new": self.chunks_new,
            "chunks_existing": self.chunks_existing,
            "contexts_generated": self.contexts_generated,
            "seconds": round(self.seconds, 1),
            "errors": self.errors,
            "skipped": self.skipped,
            "documents": self.documents,
        }


class Ingestor:
    def __init__(
        self,
        cfg: Config,
        *,
        llm: Optional[LLM] = None,
        embedder: Optional[Embedder] = None,
        store: Optional[VectorStore] = None,
        topics: Optional[TopicModel] = None,
        bm25: Optional[BM25Index] = None,
        catalog: Optional[Catalog] = None,
    ):
        self.cfg = cfg
        self.llm = llm or LLM(cfg)
        self.embedder = embedder or Embedder(cfg)
        self.store = store or VectorStore(cfg, self.embedder.dim)
        self.topics = topics or TopicModel(cfg, self.llm)
        self.bm25 = bm25 or BM25Index(cfg)
        self.catalog = catalog or Catalog(cfg.get_path("paths.catalog"))
        self.contextualizer = Contextualizer(cfg, self.llm)

    # ------------------------------------------------------------------
    def ingest(
        self,
        paths: Sequence[str],
        *,
        recursive: bool = True,
        force: bool = False,
        contextual: Optional[bool] = None,
        topics_mode: str = "auto",   # auto | always | never
        dry_run: bool = False,
        progress: bool = True,
    ) -> IngestResult:
        started = time.time()
        result = IngestResult()
        files = discover_files(paths, recursive=recursive)
        result.files_seen = len(files)
        if not files:
            log.warning("Nessun file supportato trovato in %s", list(paths))
            result.seconds = time.time() - started
            return result

        if contextual is not None:
            self.contextualizer.enabled = bool(contextual)

        for path in files:
            try:
                self._ingest_file(path, result, force=force, dry_run=dry_run)
            except Exception as exc:  # noqa: BLE001
                log.exception("Errore su %s", path)
                result.files_failed += 1
                result.errors.append(f"{path.name}: {exc}")

        if not dry_run and topics_mode != "never":
            self._refresh_topics(force=(topics_mode == "always"))

        if not dry_run:
            self.bm25.flush()
            self.catalog.save()

        result.seconds = time.time() - started
        return result

    # ------------------------------------------------------------------
    def _ingest_file(self, path: Path, result: IngestResult, *, force: bool, dry_run: bool) -> None:
        file_hash = sha256_file(path)
        existing = self.catalog.by_file_hash(file_hash)
        if existing and not force:
            log.info("Skip (file gia' ingerito): %s -> «%s»", path.name, existing.get("title"))
            result.files_skipped += 1
            result.skipped.append({"file": str(path), "reason": "file_hash", "doc_id": existing.get("doc_id")})
            return

        doc = extract_document(path)
        dup_content = self.catalog.by_content_hash(doc.content_hash)
        if dup_content and not force and dup_content.get("doc_id") != doc.doc_id:
            log.info("Skip (contenuto duplicato): %s ~ «%s»", path.name, dup_content.get("title"))
            result.files_skipped += 1
            result.skipped.append(
                {"file": str(path), "reason": "content_hash", "doc_id": dup_content.get("doc_id")}
            )
            return

        if doc.warnings:
            for w in doc.warnings:
                log.warning("%s: %s", path.name, w)

        chunks = chunk_document(
            doc,
            size=int(self.cfg.get_path("chunking.size", 1200)),
            overlap=int(self.cfg.get_path("chunking.overlap", 200)),
            min_chars=int(self.cfg.get_path("chunking.min_chars", 80)),
            respect_sentences=bool(self.cfg.get_path("chunking.respect_sentences", True)),
        )
        if not chunks:
            raise ValueError("nessun chunk prodotto")

        log.info(
            "«%s»: %s, %d sezioni, %d chunk",
            doc.title, human_size(path.stat().st_size), len(doc.sections), len(chunks),
        )
        if dry_run:
            result.files_ingested += 1
            result.chunks_new += len(chunks)
            return

        # --- dedup a livello di chunk: contestualizzo/embedo solo i nuovi ---
        ids = [c.id for c in chunks]
        already = set() if force else self.store.existing_ids(ids)
        new_chunks = [c for c in chunks if c.id not in already]
        result.chunks_existing += len(chunks) - len(new_chunks)

        points = []
        bm25_records = []
        if new_chunks:
            # --- Contextual Retrieval ---------------------------------
            if self.contextualizer.enabled:
                self.contextualizer.contextualize(doc, new_chunks, progress=True)
                result.contexts_generated += sum(1 for c in new_chunks if c.context)

            # --- embedding --------------------------------------------
            log.info(
                "Embedding di %d chunk con %s (%s)...",
                len(new_chunks), self.embedder.model_name, self.embedder.device,
            )
            t0 = time.monotonic()
            vectors = self.embedder.encode([c.retrieval_text() for c in new_chunks])
            log.info("Embedding completato in %.1fs", time.monotonic() - t0)

            # --- topic assignment con il modello corrente --------------
            topic_version = None
            if self.topics.current_meta():
                self.topics.assign(new_chunks)
                topic_version = self.topics.current_meta().get("version")

            for chunk, vec in zip(new_chunks, vectors):
                points.append(
                    {"id": chunk.id, "vector": vec.tolist(), "payload": self._payload(doc, chunk, topic_version)}
                )
                bm25_records.append(
                    {
                        "id": chunk.id,
                        "text": chunk.retrieval_text(),
                        "doc_id": doc.doc_id,
                        "doc_title": doc.title,
                        "topics": chunk.topics,
                        "kind": "source",
                    }
                )

            self.store.upsert(points)
            self.bm25.add(bm25_records)
        else:
            log.info("«%s»: tutti i chunk sono gia' presenti, nessun nuovo punto", doc.title)

        result.chunks_new += len(points)

        # --- corpus LDA (sempre, anche se i chunk esistevano) ----------
        self.topics.add_to_corpus(
            {
                "chunk_id": c.id,
                "doc_id": doc.doc_id,
                "doc_title": doc.title,
                "text": f"{doc.title}. {c.text}",
            }
            for c in chunks
        )

        self.catalog.upsert(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "author": doc.author,
                "doc_type": doc.doc_type,
                "source_path": str(path),
                "file_hash": doc.file_hash,
                "content_hash": doc.content_hash,
                "n_chunks": len(chunks),
                "n_chars": doc.n_chars,
                "sections": len(doc.sections),
                "metadata": doc.metadata,
                "topics_version": topic_version,
                "status": "indexed",
            }
        )
        result.files_ingested += 1
        result.documents.append(
            {"doc_id": doc.doc_id, "title": doc.title, "chunks": len(chunks), "type": doc.doc_type}
        )
        log.info("Indicizzato «%s»: %d nuovi chunk", doc.title, len(points))

    # ------------------------------------------------------------------
    def _payload(self, doc: Document, chunk: Chunk, topic_version: Optional[str]) -> dict:
        return {
            "doc_id": doc.doc_id,
            "doc_title": doc.title,
            "doc_author": doc.author,
            "doc_type": doc.doc_type,
            "source_path": doc.source_path,
            "file_hash": doc.file_hash,
            "chunk_index": chunk.index,
            "page": chunk.page,
            "chapter": chunk.chapter,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "text": chunk.text,
            "context": chunk.context or "",
            "topics": list(chunk.topics),
            "topic_weights": chunk.topic_weights,
            "topic_model_version": topic_version,
            "kind": "source",
            "created_at": utcnow(),
        }

    # ------------------------------------------------------------------
    def _refresh_topics(self, force: bool = False) -> None:
        if not self.topics.enabled:
            return
        before = (self.topics.current_meta() or {}).get("version")
        meta = self.topics.update(force_rebuild=force)
        after = (meta or {}).get("version")
        if not meta:
            return
        if before != after:
            log.info("Topic model aggiornato %s -> %s: riassegno i topic ai chunk", before, after)
            self.reassign_all_topics()
            self.catalog.data["topics_version"] = after
            self.catalog.save()
        else:
            log.info("Topic model invariato (%s)", after)

    def reassign_all_topics(self, batch_size: int = 256) -> int:
        """Ricalcola i topic di tutti i punti dopo un rebuild del modello LDA."""
        meta = self.topics.current_meta()
        if not meta:
            return 0
        version = meta.get("version")
        updated = 0
        offset = None
        while True:
            records, offset = self.store.scroll(limit=batch_size, offset=offset)
            if not records:
                break
            texts = []
            for r in records:
                p = r.payload or {}
                texts.append(f"{p.get('context', '')}\n\n{p.get('text', '')}".strip())
            assignments = self.topics.infer(texts)
            for r, a in zip(records, assignments):
                topic_ids = a.top_topics[:3] if a.dominant >= 0 else []
                payload = {
                    "topics": topic_ids,
                    "topic_weights": {str(k): round(v, 4) for k, v in a.weights.items()},
                    "topic_model_version": version,
                }
                self.store.set_payload(str(r.id), payload)
                if str(r.id) in self.bm25.records:
                    self.bm25.records[str(r.id)]["topics"] = topic_ids
                updated += 1
            if offset is None:
                break
        self.bm25.flush()
        log.info("Riassegnati topic a %d chunk", updated)
        return updated

    # ------------------------------------------------------------------
    def delete_document(self, doc_id: str) -> dict:
        self.store.delete_doc(doc_id)
        self.bm25.remove_docs([doc_id])
        removed_corpus = self.topics.remove_docs([doc_id])
        rec = self.catalog.remove(doc_id)
        self.bm25.flush()
        self.catalog.save()
        return {"doc_id": doc_id, "removed": bool(rec), "corpus_chunks_removed": removed_corpus}
