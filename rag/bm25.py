"""Indice BM25 persistente per la parte lessicale dell'hybrid retrieval."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import joblib
from rank_bm25 import BM25Okapi

from .config import Config
from .utils import tokenize

log = logging.getLogger(__name__)


class BM25Index:
    def __init__(self, cfg: Config):
        self.path = Path(cfg.get_path("paths.models_dir")) / "bm25" / "index.joblib"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, dict] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._ids: List[str] = []
        self._dirty = False
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> bool:
        if not self.path.exists():
            return False
        try:
            data = joblib.load(self.path)
            self.records = data.get("records", {})
            self._ids = data.get("ids", [])
            corpus = data.get("tokens", [])
            if corpus:
                self._bm25 = BM25Okapi(corpus)
            log.info("BM25 caricato: %d chunk", len(self._ids))
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("BM25 non caricabile (%s), verra' ricostruito", exc)
            return False

    def save(self) -> None:
        tokens = [tokenize(self.records[i]["text"]) for i in self._ids if i in self.records]
        ids = [i for i in self._ids if i in self.records]
        joblib.dump({"records": self.records, "ids": ids, "tokens": tokens}, self.path, compress=3)
        self._dirty = False

    # ------------------------------------------------------------------
    def add(self, records: Iterable[dict]) -> int:
        """records: {id, text, doc_id, topics, kind, doc_title, ...}."""
        added = 0
        for rec in records:
            rid = str(rec["id"])
            if rid in self.records:
                continue
            self.records[rid] = {
                "text": rec["text"],
                "doc_id": rec.get("doc_id"),
                "doc_title": rec.get("doc_title"),
                "topics": list(rec.get("topics") or []),
                "kind": rec.get("kind", "source"),
            }
            self._ids.append(rid)
            added += 1
        if added:
            self._rebuild()
        return added

    def remove_docs(self, doc_ids: Sequence[str]) -> int:
        targets = set(doc_ids)
        remove = [rid for rid, rec in self.records.items() if rec.get("doc_id") in targets]
        for rid in remove:
            self.records.pop(rid, None)
        if remove:
            self._ids = [i for i in self._ids if i in self.records]
            self._rebuild()
        return len(remove)

    def _rebuild(self) -> None:
        corpus = [tokenize(self.records[i]["text"]) for i in self._ids if i in self.records]
        self._ids = [i for i in self._ids if i in self.records]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._dirty = True

    # ------------------------------------------------------------------
    def search(self, query: str, limit: int = 40, allowed_ids: Optional[Set[str]] = None,
               allowed_topics: Optional[Set[int]] = None,
               allowed_doc_ids: Optional[Set[str]] = None) -> List[dict]:
        if self._bm25 is None and self.records:
            self._rebuild()
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = scores.argsort()[::-1]
        out: List[dict] = []
        for idx in order:
            if len(out) >= limit:
                break
            score = float(scores[idx])
            if score <= 0:
                break
            rid = self._ids[int(idx)]
            rec = self.records.get(rid)
            if not rec:
                continue
            if allowed_ids is not None and rid not in allowed_ids:
                continue
            if allowed_doc_ids is not None and rec.get("doc_id") not in allowed_doc_ids:
                continue
            if allowed_topics is not None and not (set(rec.get("topics") or []) & allowed_topics):
                continue
            out.append({"id": rid, "score": score, "payload": rec})
        return out

    def stats(self) -> dict:
        return {"chunks": len(self.records), "path": str(self.path)}

    def flush(self) -> None:
        if self._dirty:
            self._rebuild()
            self.save()
