"""Retrieval ibrido con filtro per topic e reranking, piu' generazione risposta.

Pipeline query:
  1. inferenza topic della query -> insieme di topic ammessi (filtro Qdrant)
  2. ricerca densa su Qdrant (con filtro topic e opzionale per documento)
  3. ricerca lessicale BM25 (stessi filtri)
  4. fusione Reciprocal Rank Fusion
  5. rerank cross-encoder locale sui candidati fusi
  6. citazioni verificabili (titolo, pagina/capitolo, chunk id)
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Set

from .bm25 import BM25Index
from .config import Config
from .embeddings import Embedder
from .llm import LLM, LLMError
from .rerank import Reranker
from .store import VectorStore
from .topics import TopicModel
from .utils import (
    clean_answer,
    extract_final_draft,
    looks_like_draft,
    looks_like_reasoning,
    truncate,
)

log = logging.getLogger(__name__)


def make_citation(payload: dict) -> str:
    title = payload.get("doc_title") or "documento sconosciuto"
    bits = [f"«{title}»"]
    if payload.get("doc_author"):
        bits.append(str(payload["doc_author"]))
    if payload.get("chapter"):
        bits.append(f"cap. {payload['chapter']}")
    if payload.get("page"):
        bits.append(f"p. {payload['page']}")
    if payload.get("kind") == "derived":
        bits.append("conoscenza derivata")
    return ", ".join(bits)


class Retriever:
    def __init__(
        self,
        cfg: Config,
        *,
        embedder: Optional[Embedder] = None,
        store: Optional[VectorStore] = None,
        topics: Optional[TopicModel] = None,
        bm25: Optional[BM25Index] = None,
        reranker: Optional[Reranker] = None,
        llm: Optional[LLM] = None,
    ):
        self.cfg = cfg
        self.embedder = embedder or Embedder(cfg)
        self.store = store or VectorStore(cfg, self.embedder.dim)
        self.topics = topics or TopicModel(cfg, llm)
        self.bm25 = bm25 or BM25Index(cfg)
        self.reranker = reranker or Reranker(cfg, self.embedder)
        self.llm = llm or LLM(cfg)
        # se il modello scrive ragionamento/bozza, riscrive la versione finale
        self.finalize = bool(cfg.get_path("answer.finalize", True))
        # prefill dell'assistente: mette in bocca al modello le prime parole
        # della risposta, impedendogli di ragionare ad alta voce
        self.prefill = bool(cfg.get_path("answer.prefill", True))
        # diagnostica dell'ultima risposta generata (troncamento, continuazioni)
        self.last_answer_meta: dict = {}

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        k: Optional[int] = None,
        use_topics: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
        doc_ids: Optional[Sequence[str]] = None,
        include_derived: Optional[bool] = None,
        debug: bool = False,
    ) -> dict:
        k = int(k or self.cfg.get_path("retrieval.final_k", 8))
        use_topics = (
            bool(self.cfg.get_path("retrieval.topic_filter", True)) if use_topics is None else use_topics
        )
        use_rerank = bool(self.cfg.get_path("reranker.enabled", True)) if use_rerank is None else use_rerank
        include_derived = (
            bool(self.cfg.get_path("retrieval.include_derived", True))
            if include_derived is None
            else include_derived
        )
        dense_limit = int(self.cfg.get_path("retrieval.dense_limit", 40))
        bm25_limit = int(self.cfg.get_path("retrieval.bm25_limit", 40))
        rrf_k = int(self.cfg.get_path("retrieval.rrf_k", 60))
        min_topic_candidates = int(self.cfg.get_path("retrieval.min_topic_candidates", 5))

        qvec = self.embedder.encode_one(query, is_query=True)

        # --- 1. topic della query --------------------------------------
        query_topics: List[int] = []
        topic_labels: Dict[str, str] = {}
        if use_topics and self.topics.current_meta():
            query_topics = self.topics.query_topics(query)
            labels = (self.topics.current_meta() or {}).get("labels", {})
            topic_labels = {str(t): labels.get(str(t), f"Topic {t}") for t in query_topics}

        # --- 2/3. ricerche ---------------------------------------------
        dense_hits: List[dict] = []
        bm25_hits: List[dict] = []
        filter_applied = False

        if query_topics:
            qfilter = self.store.build_filter(
                topics=query_topics, doc_ids=doc_ids, include_derived=include_derived
            )
            dense_hits = self.store.search_dense(qvec, dense_limit, qfilter)
            bm25_hits = self.bm25.search(
                query,
                limit=bm25_limit,
                allowed_topics=set(query_topics),
                allowed_doc_ids=set(doc_ids) if doc_ids else None,
            )
            if len(dense_hits) >= min_topic_candidates:
                filter_applied = True

        if not filter_applied:
            if query_topics:
                log.info(
                    "Filtro topic %s troppo restrittivo (%d hit): fallback senza filtro",
                    query_topics, len(dense_hits),
                )
            qfilter = self.store.build_filter(doc_ids=doc_ids, include_derived=include_derived)
            dense_hits = self.store.search_dense(qvec, dense_limit, qfilter)
            bm25_hits = self.bm25.search(
                query, limit=bm25_limit, allowed_doc_ids=set(doc_ids) if doc_ids else None
            )
            query_topics = []

        # --- 4. fusione RRF --------------------------------------------
        fused: Dict[str, dict] = {}
        for rank, hit in enumerate(dense_hits, start=1):
            item = fused.setdefault(
                hit["id"],
                {"id": hit["id"], "payload": hit["payload"], "dense_score": hit["score"],
                 "bm25_score": 0.0, "rrf": 0.0},
            )
            item["dense_score"] = hit["score"]
            item["rrf"] += 1.0 / (rrf_k + rank)

        for rank, hit in enumerate(bm25_hits, start=1):
            item = fused.setdefault(
                hit["id"],
                {"id": hit["id"], "payload": hit["payload"], "dense_score": 0.0,
                 "bm25_score": hit["score"], "rrf": 0.0},
            )
            item["bm25_score"] = hit["score"]
            item["rrf"] += 1.0 / (rrf_k + rank)

        candidates = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)

        # recupera il payload completo per i soli candidati BM25
        missing = [c["id"] for c in candidates if "chunk_index" not in (c.get("payload") or {})]
        if missing:
            full = {r["id"]: r["payload"] for r in self.store.get_by_ids(missing)}
            for c in candidates:
                if c["id"] in full:
                    c["payload"] = full[c["id"]]

        for c in candidates:
            p = c.get("payload") or {}
            c["retrieval_text"] = f"{p.get('context', '')}\n\n{p.get('text', '')}".strip()
            c["citation"] = make_citation(p)

        # --- 5. rerank --------------------------------------------------
        if use_rerank and candidates:
            ranked = self.reranker.rerank(query, candidates, text_key="retrieval_text", top_n=max(k, 8))
        else:
            ranked = candidates[: max(k, 8)]

        final = ranked[:k]
        for i, item in enumerate(final, start=1):
            item["rank"] = i

        return {
            "query": query,
            "results": final,
            "meta": {
                "query_topics": query_topics,
                "topic_labels": topic_labels,
                "topic_filter_applied": filter_applied,
                "dense_hits": len(dense_hits),
                "bm25_hits": len(bm25_hits),
                "candidates": len(candidates),
                "reranker": self.reranker.active_provider if use_rerank else "none",
                "embedder": self.embedder.info(),
                "debug": debug,
            },
        }

    # ------------------------------------------------------------------
    def _should_promote(
        self,
        promote: bool,
        answer_text: str,
        record: dict,
        citations: Sequence[dict],
    ) -> bool:
        """Decide se la risposta va indicizzata come conoscenza derivata.

        `promote=True` (da `--promote` o `/promote on`) forza la promozione.
        Altrimenti si promuove solo se `answer.auto_promote` e' attivo, c'e'
        una risposta non vuota, una risposta salvata e almeno una citazione
        con score >= `answer.min_confidence_to_promote`.
        """
        if promote:
            return bool(answer_text) and bool(record.get("id"))
        if not bool(self.cfg.get_path("answer.auto_promote", False)):
            return False
        if not answer_text or not record.get("id") or not citations:
            return False
        min_conf = float(self.cfg.get_path("answer.min_confidence_to_promote", 0.0))
        top_score = max((float(c.get("score") or 0.0) for c in citations), default=0.0)
        return top_score >= min_conf

    # ------------------------------------------------------------------
    def answer(
        self,
        query: str,
        *,
        k: Optional[int] = None,
        save: Optional[bool] = None,
        promote: bool = False,
        use_topics: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
        doc_ids: Optional[Sequence[str]] = None,
        include_derived: Optional[bool] = None,
    ) -> dict:
        from .knowledge import KnowledgeStore

        search = self.search(
            query, k=k, use_topics=use_topics, use_rerank=use_rerank,
            doc_ids=doc_ids, include_derived=include_derived,
        )
        contexts = search["results"][: int(self.cfg.get_path("answer.max_contexts", 8))]
        if not contexts:
            answer_text = "Non ho trovato informazioni pertinenti nei documenti indicizzati."
            citations: List[dict] = []
        else:
            answer_text = self._generate(query, contexts)
            citations = [
                {
                    "n": i,
                    "chunk_id": c["id"],
                    "doc_id": c["payload"].get("doc_id"),
                    "doc_title": c["payload"].get("doc_title"),
                    "page": c["payload"].get("page"),
                    "chapter": c["payload"].get("chapter"),
                    "kind": c["payload"].get("kind", "source"),
                    "citation": c["citation"],
                    "score": round(float(c.get("rerank_score", c.get("rrf", 0.0))), 4),
                }
                for i, c in enumerate(contexts, start=1)
            ]

        record = {
            "question": query,
            "answer": answer_text,
            "citations": citations,
            "query_topics": search["meta"]["query_topics"],
            "topic_labels": search["meta"]["topic_labels"],
            "retrieval": [
                {"chunk_id": c["id"], "doc_title": c["payload"].get("doc_title"),
                 "score": float(c.get("rerank_score", 0.0))}
                for c in contexts
            ],
        }

        do_save = bool(self.cfg.get_path("answer.save", True)) if save is None else save
        if do_save and answer_text:
            store = KnowledgeStore(self.cfg)
            record = store.save(record)

        # Promozione: esplicita (`--promote`, `/promote on`) oppure automatica
        # se `answer.auto_promote` e' attivo e lo score migliore delle fonti
        # raggiunge `answer.min_confidence_to_promote`.
        do_promote = self._should_promote(promote, answer_text, record, citations)

        promoted: Optional[dict] = None
        if do_promote and answer_text and record.get("id"):
            from .knowledge import promote_answer

            promoted = promote_answer(
                self.cfg, record["id"], embedder=self.embedder, store=self.store,
                topics=self.topics, bm25=self.bm25, llm=self.llm,
            )

        return {
            "question": query,
            "answer": answer_text,
            "citations": citations,
            "results": contexts,
            "meta": {**search["meta"], "answer": dict(self.last_answer_meta)},
            "knowledge_id": record.get("id"),
            "promoted": promoted,
        }

    def _generate(self, query: str, contexts: List[dict]) -> str:
        max_chars = int(self.cfg.get_path("retrieval.max_chars_per_context", 1800))
        language = str(self.cfg.get_path("llm.language", "it"))
        blocks = []
        for i, c in enumerate(contexts, start=1):
            p = c["payload"]
            blocks.append(
                f"[{i}] {c['citation']}\n{truncate(c['retrieval_text'], max_chars)}"
            )
        # Il messaggio `system` e' separato dal contenuto: Qwen3 da' molto piu'
        # peso a un ruolo system esplicito che a un'istruzione annegata in un
        # unico messaggio user. E' l'intervento che riduce di piu' il reasoning
        # scritto dentro la risposta.
        system = (
            "Sei un redattore editoriale. Rispondi SOLO con il testo finale, "
            f"in {language}.\n"
            "Non mostrare ragionamento, non descrivere cosa stai per fare, "
            "non scrivere bozze, non rileggere il testo, non commentare il "
            "contesto, non contare le parole.\n"
            "La prima parola della risposta e' l'inizio del testo richiesto: "
            "nessun preambolo, nessuna etichetta."
        )
        prompt = (
            "Rispondi alla domanda usando esclusivamente il CONTESTO fornito.\n"
            f"Scrivi in {language}, in modo chiaro e conciso (massimo 250 parole).\n"
            "Cita le fonti con il numero tra parentesi quadre, es. [1] o [2][3], "
            "posizionandole subito dopo l'affermazione che supportano.\n"
            "Se il contesto non contiene la risposta, dillo esplicitamente: "
            "non inventare nulla.\n\n"
            f"DOMANDA: {query}\n\n"
            "CONTESTO:\n" + "\n\n".join(blocks) + "\n\n"
            f"Scrivi ora il testo finale in {language}, iniziando direttamente "
            "dal contenuto. Non analizzare, non pianificare, non elencare i punti."
        )
        # answer.max_tokens=None -> si usa llm.num_predict (o llm.max_tokens)
        raw_budget = self.cfg.get_path("answer.max_tokens", 1200)
        max_tokens = int(raw_budget) if raw_budget not in (None, "") else None
        max_cont = int(self.cfg.get_path("answer.max_continuations", 2))
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        # --- prefill dell'assistente ---------------------------------------
        # Il modo piu' affidabile per impedire a un modello con reasoning di
        # "pensare ad alta voce": mettergli in bocca le prime parole della
        # risposta. Non puo' continuare a ragionare, deve continuare il testo.
        # Funziona anche quando `think: false` viene ignorato dal server.
        prefill = ""
        if self.prefill:
            prefill = self._prefill_seed(query, language)
            if prefill:
                messages.append({"role": "assistant", "content": prefill})
        try:
            raw = self.llm.chat_with_continuation(
                messages,
                temperature=float(self.cfg.get_path("answer.temperature", 0.2)),
                max_tokens=max_tokens,
                max_continuations=max_cont,
                # proseguire un testo che e' gia' ragionamento non aiuta: il
                # modello continua a ragionare. Meglio fermarsi e finalizzare.
                abort_if=lambda t: looks_like_draft(t, language),
            )
        except LLMError as exc:
            log.error("Generazione risposta fallita: %s", exc)
            return (
                "Errore nella generazione della risposta con il modello locale. "
                "I passaggi piu' pertinenti sono elencati nelle citazioni."
            )

        meta = dict(getattr(self.llm, "last_meta", {}) or {})
        if prefill and raw and not raw.lstrip().startswith(prefill.strip()[:20]):
            raw = prefill + " " + raw.lstrip()
        answer = clean_answer(raw)
        if prefill and answer:
            answer = self._strip_prefill(answer, prefill)
        finalized = False
        if not answer:
            if looks_like_reasoning(raw[:400]):
                log.warning(
                    "Il modello ha prodotto solo ragionamento (%d caratteri): "
                    "alza answer.max_tokens o disattiva il reasoning.",
                    len(raw),
                )
                answer = (
                    "Il modello locale ha esaurito i token nel ragionamento senza "
                    "produrre una risposta. Aumenta `answer.max_tokens` (o "
                    "`llm.num_predict`) in config.yaml — ora %s — oppure verifica "
                    "che il reasoning sia disattivato."
                    % (max_tokens if max_tokens is not None else "da llm.num_predict")
                )
            else:
                answer = raw.strip()

        # --- recupero della bozza ------------------------------------------
        # Ollama puo' accettare `think: false` e ignorarlo: il ragionamento
        # finisce in `content` e la risposta vera resta tra virgolette, in
        # mezzo ai commenti. `clean_answer` non puo' rimediare perche' sa
        # togliere solo il reasoning in testa. Qui si recupera la bozza e, se
        # serve, si chiede al modello di riscriverla come versione finale.
        if self.finalize and answer and looks_like_draft(answer, language):
            draft = extract_final_draft(answer) or ""
            rewritten = self._finalize(draft or answer, language, max_tokens)
            candidate = rewritten or draft
            cleaned = clean_answer(candidate) if candidate else ""
            if cleaned and not looks_like_draft(cleaned, language):
                answer = cleaned
                finalized = True
            else:
                # niente da recuperare: meglio dirlo che mostrare ragionamento
                log.warning(
                    "Il modello ha scritto solo ragionamento/bozza e la "
                    "finalizzazione non ha prodotto un testo valido."
                )
                answer = (
                    "Il modello locale ha scritto solo ragionamento invece della "
                    "risposta, e il tentativo di finalizzazione non e' riuscito. "
                    "Il contesto recuperato e' corretto: i passaggi sono nelle "
                    "citazioni. Prova a riformulare la domanda in modo piu' "
                    "fattuale (\"spiega\", \"riassumi\") oppure imposta "
                    "`llm.think: false` e verifica con `python -m rag doctor`."
                )

        if meta.get("truncated"):
            log.warning(
                "Risposta ancora troncata dopo %s continuazioni: alza answer.max_tokens.",
                meta.get("continuations", 0),
            )
        self.last_answer_meta = {
            "truncated": bool(meta.get("truncated")),
            "done_reason": meta.get("done_reason"),
            "num_predict": meta.get("num_predict"),
            "eval_count": meta.get("eval_count"),
            "continuations": meta.get("continuations", 0),
            "finalized": finalized,
            "raw_chars": len(raw),
            "cleaned_chars": len(answer),
        }
        return answer.strip()

    def _prefill_seed(self, query: str, language: str) -> str:
        """Prime parole messe in bocca al modello (prefill dell'assistente).

        Obbligare il modello a continuare un testo gia' iniziato e' il modo piu'
        affidabile per impedirgli di ragionare ad alta voce: non ha spazio per
        un preambolo, deve proseguire la frase. Funziona anche quando il server
        ignora `think: false`.

        Il seed e' volutamente neutro e breve, e non anticipa il contenuto.
        """
        seeds = {
            "it": "Ecco il testo:",
            "en": "Here is the text:",
            "fr": "Voici le texte :",
            "de": "Hier ist der Text:",
            "es": "Aquí está el texto:",
        }
        return seeds.get((language or "it").lower()[:2], seeds["it"])

    @staticmethod
    def _strip_prefill(text: str, prefill: str) -> str:
        """Toglie dall'inizio della risposta il seed del prefill.

        Il seed serve solo a forzare il modello fuori dal ragionamento: non deve
        comparire nel testo mostrato all'utente. Ollama puo' restituire solo la
        continuazione (senza seed) oppure il testo completo: qui si gestiscono
        entrambi i casi, ignorando maiuscole e punteggiatura finale.
        """
        seed = (prefill or "").strip()
        if not seed or not text:
            return text
        out = text.lstrip()
        candidates = [seed, seed.rstrip(": ").strip()]
        for cand in candidates:
            if cand and out.lower().startswith(cand.lower()):
                rest = out[len(cand):].lstrip(" :\u2014-\n\t").strip()
                return rest or text
        return text

    def _finalize(self, text: str, language: str, max_tokens: Optional[int]) -> str:
        """Riscrive il testo come versione finale, senza ragionamento.

        Ultima risorsa: costa una seconda chiamata, ma non dipende dal fatto che
        Ollama onori `think: false`, quindi funziona con qualsiasi versione.
        """
        budget = self.cfg.get_path("answer.finalize_max_tokens", None)
        budget = int(budget) if budget not in (None, "") else max_tokens
        prompt = (
            "Riscrivi il TESTO seguente come versione finale, in "
            f"{language}.\n"
            "Mantieni tutte le informazioni e le citazioni [n] gia' presenti.\n"
            "Rimuovi ogni commento, bozza, ripetizione, conteggio di parole e "
            "ragionamento. Restituisci solo il testo finale, senza virgolette "
            "di apertura e senza preamboli.\n\n"
            "TESTO:\n" + truncate(text, 6000) + "\n\nVERSIONE FINALE:"
        )
        saved_meta = dict(getattr(self.llm, "last_meta", {}) or {})
        try:
            out = self.llm.chat(
                [
                    {"role": "system", "content": "Sei un editor. Restituisci solo il testo finale."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=budget,
            )
        except LLMError as exc:
            log.warning("Finalizzazione fallita: %s", exc)
            return ""
        finally:
            # non perdere la diagnostica della generazione principale
            self.llm.last_meta = saved_meta
        out = (out or "").strip().strip('"').strip()
        if not out or looks_like_draft(out, language):
            return ""
        return out
