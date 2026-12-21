"""Conoscenza incrementale: salvataggio risposte e loro promozione a indice.

Ogni risposta generata viene salvata con citazioni e punteggi. Una risposta
puo' essere "promossa": diventa un chunk `kind="derived"` indicizzato come gli
altri, con provenienza esplicita verso i chunk originali. In questo modo il
sistema puo' attingere a conoscenza prodotta in precedenza, senza perdere la
tracciabilita' della fonte.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .bm25 import BM25Index
from .config import Config
from .embeddings import Embedder
from .store import Catalog, VectorStore, utcnow
from .topics import TopicModel
from .utils import (
    atomic_write_json,
    iter_jsonl,
    normalize_for_hash,
    read_jsonl,
    sha256_text,
    stable_id,
    truncate,
)

log = logging.getLogger(__name__)


class KnowledgeStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = Path(cfg.get_path("paths.knowledge_dir"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "answers.jsonl"

    # ------------------------------------------------------------------
    def save(self, record: dict) -> dict:
        question = str(record.get("question", "")).strip()
        answer = str(record.get("answer", "")).strip()
        if not question or not answer:
            raise ValueError("record senza question/answer")
        rid = stable_id(
            "answer", sha256_text(normalize_for_hash(question)), sha256_text(normalize_for_hash(answer))
        )
        existing = self.get(rid)
        if existing:
            return existing
        rec = {
            "id": rid,
            "created_at": utcnow(),
            "question": question,
            "answer": answer,
            "citations": record.get("citations", []),
            "query_topics": record.get("query_topics", []),
            "topic_labels": record.get("topic_labels", {}),
            "retrieval": record.get("retrieval", []),
            "promoted": False,
            "promoted_at": None,
            "derived_doc_id": None,
        }
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def list(self, limit: int = 50, promoted: Optional[bool] = None) -> List[dict]:
        items = read_jsonl(self.path)
        if promoted is not None:
            items = [i for i in items if bool(i.get("promoted")) == promoted]
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items[:limit]

    def get(self, answer_id: str) -> Optional[dict]:
        for rec in iter_jsonl(self.path):
            if rec.get("id") == answer_id:
                return rec
        return None

    def update(self, answer_id: str, patch: dict) -> Optional[dict]:
        records = read_jsonl(self.path)
        updated = None
        for rec in records:
            if rec.get("id") == answer_id:
                rec.update(patch)
                updated = rec
                break
        if updated is None:
            return None
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(self.path)
        return updated

    def delete(self, answer_id: str) -> bool:
        records = read_jsonl(self.path)
        kept = [r for r in records if r.get("id") != answer_id]
        if len(kept) == len(records):
            return False
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(self.path)
        return True

    def stats(self) -> dict:
        items = read_jsonl(self.path)
        return {
            "answers": len(items),
            "promoted": sum(1 for i in items if i.get("promoted")),
            "path": str(self.path),
        }


def promote_answer(
    cfg: Config,
    answer_id: str,
    *,
    embedder: Optional[Embedder] = None,
    store: Optional[VectorStore] = None,
    topics: Optional[TopicModel] = None,
    bm25: Optional[BM25Index] = None,
    llm=None,
) -> dict:
    """Trasforma una risposta salvata in un chunk di conoscenza derivata."""
    ks = KnowledgeStore(cfg)
    rec = ks.get(answer_id)
    if not rec:
        raise KeyError(f"risposta non trovata: {answer_id}")
    if rec.get("promoted") and rec.get("derived_doc_id"):
        return {"promoted": True, "already": True, "doc_id": rec["derived_doc_id"], "chunk_id": None}

    embedder = embedder or Embedder(cfg)
    store = store or VectorStore(cfg, embedder.dim)
    topics = topics or TopicModel(cfg, llm)
    bm25 = bm25 or BM25Index(cfg)
    catalog = Catalog(cfg.get_path("paths.catalog"))

    question = rec["question"]
    answer = rec["answer"]
    citations = rec.get("citations", [])
    sources = "; ".join(
        f"{c.get('citation')} [{c.get('chunk_id')}]" for c in citations[:8] if c.get("citation")
    )
    text = f"Domanda: {question}\nRisposta: {answer}"
    context = (
        f"Conoscenza derivata generata dal sistema il {rec.get('created_at', '')[:10]}. "
        f"Fonte: risposta alla domanda «{truncate(question, 160)}»"
        + (f", basata su: {sources}" if sources else "")
        + "."
    )
    doc_id = stable_id("knowledge", answer_id)
    chunk_id = stable_id("knowledge_chunk", answer_id)
    doc_title = f"Conoscenza: {truncate(question, 70)}"

    # topic (se il modello e' disponibile)
    topic_ids: List[int] = []
    topic_weights: Dict[str, float] = {}
    topic_version = None
    if topics.current_meta():
        a = topics.infer([f"{context}\n\n{text}"])[0]
        topic_ids = a.top_topics[:3] if a.dominant >= 0 else []
        topic_weights = {str(k): round(v, 4) for k, v in a.weights.items()}
        topic_version = topics.current_meta().get("version")

    vec = embedder.encode_one(f"{context}\n\n{text}")
    payload = {
        "doc_id": doc_id,
        "doc_title": doc_title,
        "doc_author": None,
        "doc_type": "knowledge",
        "source_path": f"knowledge://{answer_id}",
        "file_hash": f"knowledge:{answer_id}",
        "chunk_index": 0,
        "page": None,
        "chapter": None,
        "text": text,
        "context": context,
        "topics": topic_ids,
        "topic_weights": topic_weights,
        "topic_model_version": topic_version,
        "kind": "derived",
        "derived_from": [c.get("chunk_id") for c in citations if c.get("chunk_id")],
        "source_documents": [c.get("doc_title") for c in citations if c.get("doc_title")],
        "answer_id": answer_id,
        "created_at": utcnow(),
    }
    store.upsert([{"id": chunk_id, "vector": vec.tolist(), "payload": payload}])
    bm25.add([{
        "id": chunk_id,
        "text": f"{context}\n\n{text}",
        "doc_id": doc_id,
        "doc_title": doc_title,
        "topics": topic_ids,
        "kind": "derived",
    }])
    bm25.flush()

    topics.add_to_corpus([{
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "doc_title": doc_title,
        "text": f"{doc_title}. {text}",
    }])

    catalog.upsert({
        "doc_id": doc_id,
        "title": doc_title,
        "author": None,
        "doc_type": "knowledge",
        "source_path": f"knowledge://{answer_id}",
        "file_hash": f"knowledge:{answer_id}",
        "content_hash": sha256_text(normalize_for_hash(text)),
        "n_chunks": 1,
        "n_chars": len(text),
        "sections": 1,
        "metadata": {"derived_from": payload["derived_from"]},
        "topics_version": topic_version,
        "status": "indexed",
    })
    catalog.save()

    ks.update(answer_id, {"promoted": True, "promoted_at": utcnow(), "derived_doc_id": doc_id})
    log.info("Promossa risposta %s -> doc %s", answer_id, doc_id)
    return {"promoted": True, "already": False, "doc_id": doc_id, "chunk_id": chunk_id}


def unpromote_answer(cfg: Config, answer_id: str) -> dict:
    ks = KnowledgeStore(cfg)
    rec = ks.get(answer_id)
    if not rec:
        raise KeyError(f"risposta non trovata: {answer_id}")
    doc_id = rec.get("derived_doc_id")
    if doc_id:
        from .ingest import Ingestor

        Ingestor(cfg).delete_document(doc_id)
    ks.update(answer_id, {"promoted": False, "promoted_at": None, "derived_doc_id": None})
    return {"unpromoted": True, "doc_id": doc_id}
