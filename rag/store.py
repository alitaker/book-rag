"""Layer Qdrant + catalogo documenti persistente.

Il catalogo (JSON) tiene lo stato dell'ingestion: hash del file, hash del
contenuto, numero di chunk, versione dei topic. Serve per l'ingestion
progressiva e per il controllo duplicati a livello di file e di documento.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .config import Config
from .utils import atomic_write_json, read_json

log = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Catalog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: Dict[str, Any] = read_json(self.path, default={"documents": {}, "version": 1}) or {}
        self.data.setdefault("documents", {})

    @property
    def documents(self) -> Dict[str, dict]:
        return self.data["documents"]

    def save(self) -> None:
        self.data["updated_at"] = utcnow()
        atomic_write_json(self.path, self.data)

    def get(self, doc_id: str) -> Optional[dict]:
        return self.documents.get(doc_id)

    def by_file_hash(self, file_hash: str) -> Optional[dict]:
        for doc in self.documents.values():
            if doc.get("file_hash") == file_hash:
                return doc
        return None

    def by_content_hash(self, content_hash: str) -> Optional[dict]:
        for doc in self.documents.values():
            if doc.get("content_hash") == content_hash:
                return doc
        return None

    def upsert(self, record: dict) -> None:
        doc_id = record["doc_id"]
        existing = self.documents.get(doc_id, {})
        merged = {**existing, **record}
        merged.setdefault("ingested_at", utcnow())
        merged["updated_at"] = utcnow()
        self.documents[doc_id] = merged

    def remove(self, doc_id: str) -> Optional[dict]:
        return self.documents.pop(doc_id, None)

    def list(self) -> List[dict]:
        return sorted(self.documents.values(), key=lambda d: d.get("ingested_at", ""), reverse=True)

    def stats(self) -> dict:
        docs = self.list()
        return {
            "documents": len(docs),
            "chunks": sum(int(d.get("n_chunks", 0)) for d in docs),
            "by_type": _count_by(docs, "doc_type"),
            "chars": sum(int(d.get("n_chars", 0)) for d in docs),
        }


def _count_by(items: Iterable[dict], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        k = str(it.get(key, "?"))
        out[k] = out.get(k, 0) + 1
    return out


_CLIENTS: Dict[str, Any] = {}


def _close_clients() -> None:
    for client in list(_CLIENTS.values()):
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    _CLIENTS.clear()


import atexit  # noqa: E402

atexit.register(_close_clients)


def _get_client(cfg: Config):
    """Cache dei client: evita lock multipli su Qdrant in modalita' locale."""
    from qdrant_client import QdrantClient

    mode = str(cfg.get_path("qdrant.mode", "local")).lower()
    if mode == "remote":
        key = f"remote::{cfg.get_path('qdrant.url')}"
        if key not in _CLIENTS:
            _CLIENTS[key] = QdrantClient(
                url=str(cfg.get_path("qdrant.url", "http://localhost:6333")),
                api_key=cfg.get_path("qdrant.api_key", None),
                timeout=60,
            )
        return _CLIENTS[key]
    path = str(cfg.get_path("paths.qdrant_path"))
    key = f"local::{path}"
    if key not in _CLIENTS:
        Path(path).mkdir(parents=True, exist_ok=True)
        _CLIENTS[key] = QdrantClient(path=path)
    return _CLIENTS[key]


class VectorStore:
    """Wrapper minimale e version-agnostic su qdrant-client."""

    def __init__(self, cfg: Config, dim: int):
        self.cfg = cfg
        self.dim = dim
        self.collection = str(cfg.get_path("qdrant.collection", "library"))
        self.client = _get_client(cfg)
        self._ensure_collection()

    # ------------------------------------------------------------------
    def _distance(self):
        from qdrant_client import models as qm

        name = str(self.cfg.get_path("qdrant.distance", "Cosine")).lower()
        return {"cosine": qm.Distance.COSINE, "dot": qm.Distance.DOT, "euclid": qm.Distance.EUCLID}.get(
            name, qm.Distance.COSINE
        )

    def _ensure_collection(self) -> None:
        from qdrant_client import models as qm

        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={"dense": qm.VectorParams(size=self.dim, distance=self._distance())},
            )
            log.info("Creata collection '%s' (dim=%d)", self.collection, self.dim)
        else:
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors["dense"].size if isinstance(vectors, dict) else getattr(vectors, "size", None)
            if size and int(size) != int(self.dim):
                raise RuntimeError(
                    f"Collection '{self.collection}' ha dim={size}, embedder attuale dim={self.dim}. "
                    "Usa un'altra collection o reindicizza."
                )
        # payload index: utili solo su Qdrant server, in locale non hanno effetto
        if str(self.cfg.get_path("qdrant.mode", "local")).lower() == "remote":
            for field, schema in (
                ("doc_id", qm.PayloadSchemaType.KEYWORD),
                ("kind", qm.PayloadSchemaType.KEYWORD),
                ("topics", qm.PayloadSchemaType.INTEGER),
                ("doc_type", qm.PayloadSchemaType.KEYWORD),
            ):
                try:
                    self.client.create_payload_index(self.collection, field_name=field, field_schema=schema)
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------
    def upsert(self, points: Sequence[dict]) -> int:
        from qdrant_client import models as qm

        if not points:
            return 0
        structs = [
            qm.PointStruct(id=p["id"], vector={"dense": p["vector"]}, payload=p["payload"])
            for p in points
        ]
        self.client.upsert(collection_name=self.collection, points=structs, wait=True)
        return len(structs)

    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        if not ids:
            return set()
        found: set[str] = set()
        for batch in _batches(list(ids), 256):
            try:
                records = self.client.retrieve(
                    collection_name=self.collection, ids=list(batch), with_payload=False, with_vectors=False
                )
                found.update(str(r.id) for r in records)
            except Exception as exc:  # noqa: BLE001
                log.debug("retrieve fallito: %s", exc)
        return found

    def get_by_ids(self, ids: Sequence[str]) -> List[dict]:
        if not ids:
            return []
        out: List[dict] = []
        for batch in _batches(list(ids), 128):
            records = self.client.retrieve(
                collection_name=self.collection, ids=list(batch), with_payload=True, with_vectors=False
            )
            for r in records:
                out.append({"id": str(r.id), "payload": dict(r.payload or {}), "score": None})
        return out

    def set_payload(self, point_id: str, payload: dict) -> None:
        self.client.set_payload(
            collection_name=self.collection, payload=payload, points=[point_id], wait=False
        )

    def delete_doc(self, doc_id: str) -> None:
        from qdrant_client import models as qm

        self.client.delete(
            collection_name=self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
            ),
            wait=True,
        )

    def delete_ids(self, ids: Sequence[str]) -> None:
        from qdrant_client import models as qm

        if ids:
            self.client.delete(
                collection_name=self.collection,
                points_selector=qm.PointIdsList(points=list(ids)),
                wait=True,
            )

    # ------------------------------------------------------------------
    def build_filter(
        self,
        *,
        topics: Optional[Sequence[int]] = None,
        doc_ids: Optional[Sequence[str]] = None,
        include_derived: bool = True,
        kinds: Optional[Sequence[str]] = None,
    ):
        from qdrant_client import models as qm

        must = []
        if topics:
            must.append(qm.FieldCondition(key="topics", match=qm.MatchAny(any=list(topics))))
        if doc_ids:
            must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids))))
        if kinds:
            must.append(qm.FieldCondition(key="kind", match=qm.MatchAny(any=list(kinds))))
        elif not include_derived:
            must.append(qm.FieldCondition(key="kind", match=qm.MatchValue(value="source")))
        return qm.Filter(must=must) if must else None

    def search_dense(self, vector: Sequence[float], limit: int, query_filter=None) -> List[dict]:
        if hasattr(self.client, "query_points"):
            res = self.client.query_points(
                collection_name=self.collection,
                query=list(vector),
                using="dense",
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
            hits = res.points
        else:  # pragma: no cover - vecchie versioni
            hits = self.client.search(
                collection_name=self.collection,
                query_vector=("dense", list(vector)),
                limit=limit,
                query_filter=query_filter,
                with_payload=True,
            )
        return [{"id": str(h.id), "score": float(h.score), "payload": dict(h.payload or {})} for h in hits]

    def scroll(self, limit: int = 1000, query_filter=None, offset=None):
        records, next_offset = self.client.scroll(
            collection_name=self.collection,
            limit=limit,
            offset=offset,
            scroll_filter=query_filter,
            with_payload=True,
            with_vectors=False,
        )
        return records, next_offset

    def count(self, query_filter=None) -> int:
        res = self.client.count(collection_name=self.collection, count_filter=query_filter, exact=True)
        return int(res.count)

    def info(self) -> dict:
        info = self.client.get_collection(self.collection)
        return {
            "collection": self.collection,
            "points": int(getattr(info, "points_count", 0) or 0),
            "dim": self.dim,
        }


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]
