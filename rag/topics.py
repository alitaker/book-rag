"""Topic modeling LDA persistente, incrementale e con controllo di qualita'.

Caratteristiche:
- corpus persistente su JSONL (sopravvive ai riavvii e permette il rebuild);
- versioni del modello su disco (vectorizer + LDA + meta), con `current.json`;
- aggiornamento incrementale via `partial_fit` quando il vocabolario regge;
- rebuild automatico se la coerenza UMass scende o se troppi documenti hanno
  assegnazione topic a bassa confidenza (drift);
- etichette leggibili generate dall'LLM locale (opzionale, con cache);
- inferenza topic per chunk e per query, usata come filtro in retrieval.
"""
from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from .config import Config
from .utils import append_jsonl, atomic_write_json, clean_label, iter_jsonl, read_json, truncate

log = logging.getLogger(__name__)


@dataclass
class TopicAssignment:
    dominant: int
    weights: Dict[int, float]

    @property
    def top_topics(self) -> List[int]:
        return [t for t, _ in sorted(self.weights.items(), key=lambda kv: kv[1], reverse=True)]


class TopicModel:
    def __init__(self, cfg: Config, llm=None):
        self.cfg = cfg
        self.llm = llm
        self.enabled = bool(cfg.get_path("topics.enabled", True))
        self.n_topics = int(cfg.get_path("topics.n_topics", 12))
        self.min_docs = int(cfg.get_path("topics.min_docs", 40))
        self.max_features = int(cfg.get_path("topics.max_features", 20000))
        self.min_df = int(cfg.get_path("topics.min_df", 2))
        self.max_df = float(cfg.get_path("topics.max_df", 0.9))
        self.incremental = bool(cfg.get_path("topics.incremental", True))
        self.quality_threshold = float(cfg.get_path("topics.quality_threshold", -0.10))
        self.max_coherence_drop = float(cfg.get_path("topics.max_coherence_drop", 0.15))
        self.drift_threshold = float(cfg.get_path("topics.drift_threshold", 0.35))
        self.top_words_n = int(cfg.get_path("topics.top_words", 12))
        self.label_topics = bool(cfg.get_path("topics.label_topics", True))
        self.language = str(cfg.get_path("llm.language", "it"))

        self.root = Path(cfg.get_path("paths.models_dir")) / "lda"
        self.root.mkdir(parents=True, exist_ok=True)
        self.corpus_path = self.root / "corpus.jsonl"
        self.current_path = self.root / "current.json"

        self._vectorizer = None
        self._model = None
        self._meta: dict = {}
        self._corpus_ids: Optional[set[str]] = None

    # ------------------------------------------------------------- corpus
    def _known_ids(self) -> set[str]:
        if self._corpus_ids is None:
            self._corpus_ids = {str(r.get("chunk_id")) for r in iter_jsonl(self.corpus_path)}
        return self._corpus_ids

    def add_to_corpus(self, records: Iterable[dict]) -> int:
        """records: {chunk_id, doc_id, text, doc_title?}. Dedup per chunk_id."""
        known = self._known_ids()
        added = 0
        for rec in records:
            cid = str(rec.get("chunk_id"))
            if not cid or cid in known:
                continue
            text = str(rec.get("text", "")).strip()
            if len(text) < 40:
                continue
            append_jsonl(
                self.corpus_path,
                {
                    "chunk_id": cid,
                    "doc_id": rec.get("doc_id"),
                    "doc_title": rec.get("doc_title"),
                    "text": text,
                },
            )
            known.add(cid)
            added += 1
        return added

    def remove_docs(self, doc_ids: Sequence[str]) -> int:
        targets = set(doc_ids)
        if not targets or not self.corpus_path.exists():
            return 0
        kept: List[dict] = []
        removed = 0
        for rec in iter_jsonl(self.corpus_path):
            if rec.get("doc_id") in targets:
                removed += 1
            else:
                kept.append(rec)
        tmp = self.corpus_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(self.corpus_path)
        self._corpus_ids = {str(r["chunk_id"]) for r in kept}
        return removed

    def corpus_records(self) -> List[dict]:
        return list(iter_jsonl(self.corpus_path))

    # ------------------------------------------------------------ versioni
    def current_meta(self) -> Optional[dict]:
        meta = read_json(self.current_path, default=None)
        if not meta:
            return None
        version_dir = self.root / meta["version"]
        if not (version_dir / "model.joblib").exists():
            return None
        return meta

    def _load_current(self) -> bool:
        meta = self.current_meta()
        if not meta:
            return False
        version_dir = self.root / meta["version"]
        self._vectorizer = joblib.load(version_dir / "vectorizer.joblib")
        self._model = joblib.load(version_dir / "model.joblib")
        self._meta = meta
        return True

    def _save_version(self, vectorizer, model, meta: dict) -> dict:
        version = f"v{int(meta.get('version_num', 1)):04d}"
        version_dir = self.root / version
        version_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(vectorizer, version_dir / "vectorizer.joblib", compress=3)
        joblib.dump(model, version_dir / "model.joblib", compress=3)
        meta = {**meta, "version": version, "created_at": _now()}
        atomic_write_json(version_dir / "meta.json", meta)
        atomic_write_json(self.current_path, meta)
        self._vectorizer, self._model, self._meta = vectorizer, model, meta
        self._prune_versions(keep=5)
        return meta

    def _prune_versions(self, keep: int = 5) -> None:
        versions = sorted([p for p in self.root.iterdir() if p.is_dir() and p.name.startswith("v")])
        for old in versions[:-keep]:
            shutil.rmtree(old, ignore_errors=True)

    # --------------------------------------------------------------- fit
    def _build_vectorizer(self, n_docs: int):
        from sklearn.feature_extraction.text import CountVectorizer

        from .utils import STOPWORDS

        min_df = self.min_df if n_docs >= 10 else 1
        return CountVectorizer(
            max_features=self.max_features,
            min_df=min_df,
            max_df=self.max_df if n_docs >= 10 else 1.0,
            stop_words=sorted(STOPWORDS),
            token_pattern=r"(?u)\b\w\w+\b",
            lowercase=True,
            strip_accents="unicode",
        )

    def fit(self, n_topics: Optional[int] = None, label: Optional[bool] = None) -> Optional[dict]:
        """Addestra da zero sull'intero corpus persistente."""
        if not self.enabled:
            return None
        records = self.corpus_records()
        if len(records) < self.min_docs:
            log.info("LDA non addestrato: %d documenti < min_docs=%d", len(records), self.min_docs)
            return None

        texts = [r["text"] for r in records]
        vectorizer = self._build_vectorizer(len(texts))
        X = vectorizer.fit_transform(texts)
        if X.shape[1] < 10:
            log.warning("Vocabolario troppo piccolo (%d termini), LDA saltato", X.shape[1])
            return None

        k = int(n_topics or self.n_topics)
        k = max(2, min(k, len(texts) - 1, X.shape[1] - 1, 200))
        if k < 2:
            log.warning("Troppi pochi termini distinti (%d): LDA saltato", X.shape[1])
            return None
        from sklearn.decomposition import LatentDirichletAllocation

        lda = LatentDirichletAllocation(
            n_components=k,
            max_iter=30,
            learning_method="batch",
            random_state=42,
            n_jobs=-1,
            evaluate_every=5,
        )
        log.info("Fit LDA: %d chunk, %d termini, k=%d", X.shape[0], X.shape[1], k)
        lda.fit(X)

        coherence = self._umass_coherence(lda, vectorizer, X)
        prev = self.current_meta()
        version_num = int(prev.get("version_num", 0)) + 1 if prev else 1
        meta = {
            "version_num": version_num,
            "n_topics": k,
            "n_docs": len(texts),
            "n_features": int(X.shape[1]),
            "coherence": round(float(coherence), 4),
            "mode": "full_fit",
            "doc_ids": sorted({r.get("doc_id") for r in records if r.get("doc_id")}),
            "top_words": self._top_words(lda, vectorizer),
        }
        meta["labels"] = self._label_topics(meta["top_words"]) if (self.label_topics if label is None else label) else {}
        return self._save_version(vectorizer, lda, meta)

    def update(self, force_rebuild: bool = False, label: Optional[bool] = None) -> Optional[dict]:
        """Aggiorna il modello: partial_fit se possibile, altrimenti rebuild."""
        if not self.enabled:
            return None
        if not self._load_current():
            return self.fit(label=label)

        records = self.corpus_records()
        if len(records) < self.min_docs:
            return self._meta

        new_records = [r for r in records if r.get("doc_id") not in set(self._meta.get("doc_ids", []))]
        new_ratio = len(new_records) / max(1, len(records))
        log.info("LDA: %d nuovi chunk su %d (%.0f%%)", len(new_records), len(records), new_ratio * 100)

        if force_rebuild or not self.incremental:
            return self.fit(label=label)
        if not new_records:
            return self._meta

        texts = [r["text"] for r in new_records]
        X_new = self._vectorizer.transform(texts)
        oov_ratio = self._oov_ratio(texts)
        if oov_ratio > 0.08:
            log.info("LDA: %.1f%% di termini fuori vocabolario -> rebuild", oov_ratio * 100)
            return self.fit(label=label)

        log.info("LDA: partial_fit su %d nuovi chunk (OOV %.2f%%)", len(texts), oov_ratio * 100)
        self._model.partial_fit(X_new)

        # valutazione su un campione del corpus completo
        X_all = self._vectorizer.transform([r["text"] for r in records])
        coherence = self._umass_coherence(self._model, self._vectorizer, X_all)
        low_conf = self._low_confidence_ratio(self._model, X_all)
        prev_coh = float(self._meta.get("coherence", 0.0))
        degraded = (prev_coh - coherence) > self.max_coherence_drop
        log.info(
            "LDA: coerenza %.4f (prima %.4f), low-conf %.2f", coherence, prev_coh, low_conf
        )

        if coherence < self.quality_threshold or degraded or low_conf > self.drift_threshold:
            log.warning(
                "LDA: qualita' insufficiente (coerenza=%.3f, degrado=%s, low-conf=%.2f) -> rebuild",
                coherence, degraded, low_conf,
            )
            return self.fit(label=label)

        meta = {
            **self._meta,
            "version_num": int(self._meta.get("version_num", 0)) + 1,
            "n_docs": len(records),
            "coherence": round(float(coherence), 4),
            "low_confidence_ratio": round(float(low_conf), 3),
            "mode": "partial_fit",
            "doc_ids": sorted({r.get("doc_id") for r in records if r.get("doc_id")}),
        }
        return self._save_version(self._vectorizer, self._model, meta)

    # --------------------------------------------------------- valutazione
    def _top_words(self, lda, vectorizer, n: Optional[int] = None) -> List[List[str]]:
        n = n or self.top_words_n
        terms = np.array(vectorizer.get_feature_names_out())
        out: List[List[str]] = []
        for comp in lda.components_:
            idx = np.argsort(comp)[::-1][:n]
            out.append([str(terms[i]) for i in idx])
        return out

    def _umass_coherence(self, lda, vectorizer, X) -> float:
        """Coerenza UMass media sui topic (approssimazione standard)."""
        top = self._top_words(lda, vectorizer, n=min(10, self.top_words_n))
        vocab = {t: i for i, t in enumerate(vectorizer.get_feature_names_out())}
        B = (X > 0).astype(np.int32)
        doc_freq = np.asarray(B.sum(axis=0)).ravel()
        scores: List[float] = []
        for words in top:
            idx = [vocab[w] for w in words if w in vocab]
            if len(idx) < 2:
                continue
            sub = B[:, idx]
            co = np.asarray((sub.T @ sub).todense())
            topic_score = 0.0
            pairs = 0
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    d_wi = doc_freq[idx[i]]
                    d_wj = doc_freq[idx[j]]
                    if d_wj == 0:
                        continue
                    topic_score += np.log((co[i, j] + 1.0) / (d_wj + 1.0))
                    pairs += 1
            if pairs:
                scores.append(topic_score / pairs)
        return float(np.mean(scores)) if scores else 0.0

    def _low_confidence_ratio(self, lda, X, threshold: float = 0.20) -> float:
        if X.shape[0] == 0:
            return 0.0
        probs = lda.transform(X)
        return float((probs.max(axis=1) < threshold).mean())

    def _oov_ratio(self, texts: Sequence[str]) -> float:
        vocab = set(self._vectorizer.get_feature_names_out())
        total = 0
        oov = 0
        for t in texts:
            for w in t.lower().split():
                w = w.strip(".,;:!?()[]\"'«»“”")
                if len(w) < 2:
                    continue
                total += 1
                if w not in vocab:
                    oov += 1
        return oov / max(1, total)

    # ------------------------------------------------------------- labels
    def _fallback_label(self, words: Sequence[str]) -> str:
        """Etichetta di riserva costruita dalle parole chiave (nessun LLM)."""
        top = [w for w in words[:3] if w]
        return ", ".join(top) if top else "topic"

    def _label_topics(self, top_words: List[List[str]]) -> Dict[str, str]:
        """Genera etichette leggibili, scartando il reasoning del modello.

        Qwen3 risponde spesso con un preambolo ("Okay, let's tackle this
        query...") prima dell'etichetta vera. Il prompt qui sotto e' volutamente
        minimale (system + poche parole, max_tokens basso) e l'output passa
        comunque da `clean_label`, che tiene solo l'ultima riga valida.
        """
        labels: Dict[str, str] = {}
        if not self.llm:
            return labels
        system = (
            "Sei un etichettatore. Rispondi esclusivamente con l'etichetta richiesta. "
            "Non spiegare, non commentare, non ripetere la richiesta, non usare virgolette."
        )
        for i, words in enumerate(top_words):
            keywords = ", ".join(w for w in words[:8] if w)
            prompt = (
                "Esempi di risposta corretta:\n"
                "Parole chiave: respiro, pranayama, kumbhaka, inspirazione\n"
                "Etichetta: Tecniche di respirazione\n\n"
                "Parole chiave: sogno, lucido, rigpa, notte\n"
                "Etichetta: Sogni lucidi\n\n"
                f"Parole chiave: {keywords}\n"
                f"Etichetta:"
            )
            label = ""
            try:
                raw = self.llm.chat(
                    [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=32,
                )
                label = clean_label(raw, max_words=5, max_chars=48)
            except Exception as exc:  # noqa: BLE001
                log.debug("Label topic %d fallita: %s", i, exc)
            labels[str(i)] = label or self._fallback_label(words)
        return labels

    def relabel(self) -> Optional[dict]:
        """Rigenera solo le etichette del modello corrente, senza rifittare."""
        if not self._load_current():
            return None
        labels = self._label_topics(self._meta.get("top_words", []))
        meta = {**self._meta, "labels": labels, "relabeled_at": _now()}
        atomic_write_json(self.root / meta["version"] / "meta.json", meta)
        atomic_write_json(self.current_path, meta)
        self._meta = meta
        return meta

    # ---------------------------------------------------------- inferenza
    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        return self._load_current()

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not texts or not self._ensure_loaded():
            return np.zeros((len(texts), 0), dtype=np.float32)
        X = self._vectorizer.transform(list(texts))
        return self._model.transform(X).astype(np.float32)

    def infer(self, texts: Sequence[str], top_n: int = 3) -> List[TopicAssignment]:
        probs = self.transform(texts)
        out: List[TopicAssignment] = []
        if probs.size == 0:
            return [TopicAssignment(dominant=-1, weights={}) for _ in texts]
        for row in probs:
            order = np.argsort(row)[::-1][:top_n]
            weights = {int(i): float(row[i]) for i in order if row[i] > 0.001}
            out.append(TopicAssignment(dominant=int(order[0]), weights=weights))
        return out

    def assign(self, chunks: Sequence) -> None:
        """Assegna topic ai chunk (attributi .topics e .topic_weights)."""
        if not chunks or not self._ensure_loaded():
            return
        assignments = self.infer([c.retrieval_text() for c in chunks])
        for chunk, a in zip(chunks, assignments):
            chunk.topics = a.top_topics[:3] if a.dominant >= 0 else []
            chunk.topic_weights = {str(k): round(v, 4) for k, v in a.weights.items()}

    def query_topics(self, query: str) -> List[int]:
        cfg_top_k = int(self.cfg.get_path("topics.query_top_k", 3))
        min_prob = float(self.cfg.get_path("topics.min_topic_prob", 0.12))
        a = self.infer([query], top_n=cfg_top_k)[0]
        if a.dominant < 0:
            return []
        selected = [t for t, p in a.weights.items() if p >= min_prob]
        return selected[:cfg_top_k] or [a.dominant]

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        meta = self.current_meta()
        records = self.corpus_records()
        return {
            "enabled": self.enabled,
            "trained": meta is not None,
            "model": meta,
            "corpus_chunks": len(records),
            "corpus_docs": len({r.get("doc_id") for r in records}),
            "min_docs": self.min_docs,
            "versions": sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith("v")),
        }

    def topic_table(self) -> List[dict]:
        meta = self.current_meta()
        if not meta:
            return []
        labels = meta.get("labels", {})
        top_words = meta.get("top_words", [])
        table = []
        for i in range(int(meta.get("n_topics", 0))):
            words = top_words[i] if i < len(top_words) else []
            raw = labels.get(str(i), "")
            label = clean_label(raw, max_words=5, max_chars=48) or self._fallback_label(words)
            table.append({"topic": i, "label": label, "top_words": words})
        return table


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
