# Project status — qdrant-lda-rag

Ultimo aggiornamento: 2026-12-21
Versione: **1.11.1** (vedi `VERSION` e `CHANGELOG.md`)

Sistema RAG **interamente locale** per PDF/EPUB: Qdrant + LDA + Contextual
Retrieval + reranker, con LLM locale via Ollama (default `qwen3:4b-instruct`).
Il documento di riferimento per l'uso e le scelte tecniche resta `README.md`:
questo file serve a chi riprende lo sviluppo e riassume **dove siamo, cosa è
verificato, cosa manca**.

---

## 1. Stato in una riga

Il sistema è **funzionante e testato end-to-end**: ingestion con dedup,
retrieval ibrido, rerank, filtro LDA, risposte con citazioni, conoscenza
incrementale (salvataggio + promozione), CLI, shell interattiva e interfaccia
web. Tutte le suite di test passano (vedi §5). Non ci sono lavori a metà.

---

## 2. Come si avvia (per chi arriva ora)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[local-models]"          # sentence-transformers + torch

# LLM locale
ollama pull qwen3:4b-instruct             # variante instruct: niente reasoning
ollama serve                              # se non è già attivo

python -m rag doctor                      # controlla dipendenze, modelli, servizi
python -m rag ingest ./libri --recursive  # prima indicizzazione
python -m rag ask "domanda"               # risposta con citazioni
python -m rag web --port 8080             # interfaccia web
```

Configurazione: tutto in `config.yaml`, ogni chiave sovrascrivibile da ambiente
con `RAG__SEZIONE__CHIAVE` (es. `RAG__LLM__MODEL=...`). I dati stanno in
`data/` (Qdrant, modelli LDA, BM25, knowledge store, cache): **non è
versionato**, va ricreato con `ingest`.

---

## 3. Mappa del codice

| File | Responsabilità | Note per chi modifica |
|---|---|---|
| `rag/config.py` | `Config` (dict con accesso a attributi e `get_path`), override env, logging | `Config()` vuoto non ha chiavi: usare `load_config("config.yaml")` |
| `rag/extract.py` | PDF (pypdf), EPUB (ebooklib), TXT, MD; titolo/autore/pagine/capitoli | casi limite EPUB coperti da `epub_extraction_test.py` |
| `rag/chunking.py` | chunk ~1200 caratteri con overlap | |
| `rag/contextualizer.py` | Contextual Retrieval: 1-2 frasi di contesto per chunk via LLM, con cache su disco | collo di bottiglia dell'ingestion su CPU |
| `rag/embeddings.py` | `bge-m3` via sentence-transformers + fallback hashing | `embeddings.offline: true` → solo cache locale |
| `rag/store.py` | Qdrant (embedded o remoto) + catalogo JSON dei documenti | modalità `local` non regge concorrenza multi-processo |
| `rag/topics.py` | LDA versionato, incrementale, coherence, etichette | rebuild con `rag topics rebuild` |
| `rag/bm25.py` | indice lessicale persistente | va tenuto allineato a Qdrant (lo fa `promote`/`delete`) |
| `rag/rerank.py` | cross-encoder `bge-reranker-v2-m3` + fallback | |
| `rag/ingest.py` | pipeline di ingestion, dedup a 3 livelli, delete | |
| `rag/query.py` | `Retriever`: hybrid retrieval, filtro topic, rerank, `answer()`, `_generate()`, `_should_promote()` | cuore del sistema |
| `rag/knowledge.py` | salvataggio risposte, `promote_answer` / `unpromote_answer` | promozione = chunk `kind="derived"` |
| `rag/llm.py` | Ollama / OpenAI-compat / stub; `think`, prefill, probe | vedi §4, è la parte più delicata |
| `rag/cli.py` | comandi `ingest`, `query`, `ask`, `topics`, `knowledge`, `docs`, `stats`, `doctor`, `shell`, `web`, `version` | |
| `rag/web/server.py` | server HTTP/HTTPS (solo libreria standard), `/api/status`, `/api/ask` | |
| `rag/web/static/` | `index.html`, `app.js`, `style.css`, `alpine.min.js` | tutto locale, nessuna CDN |
| `rag/versioning.py` | bump versione, changelog, sync di `__init__.py`/`pyproject.toml` | |

---

## 4. Decisioni prese (e perché) — da non "correggere" per sbaglio

### 4.1 `llm.think: auto` e il modello instruct

Su Ollama, `qwen3:4b` (variante thinking) dichiara in `/api/show`
`thinking.values: [true]`: il reasoning **non è disattivabile**. In quel caso
`think: false` è il percorso rotto: Ollama lo accetta e riversa il
ragionamento dentro `message.content` (bug noti ollama#12917, ollama#13154).
Per questo:

- il default raccomandato è `qwen3:4b-instruct`, che non ha reasoning;
- `llm.think: auto` interroga `/api/show` e, se `values: [true]`, invia
  `think: true` e legge solo `message.thinking` (separazione corretta);
- `rag doctor` distingue tre verdetti: `disattivabile`, `non_disattivabile`,
  `ignorato`. Il messaggio "aggiorna Ollama" era un falso consiglio: non
  ripeterlo.

### 4.2 Difese contro il reasoning ad alta voce

In ordine di intervento (dettagli in README):
1. prefill dell'assistente (`answer.prefill`) — inietta un turno `assistant`
   con le prime parole della risposta;
2. `abort_if` in `chat_with_continuation` — non continua un testo che è già
   ragionamento/bozza;
3. `looks_like_draft` + `extract_final_draft` + chiamata di finalizzazione;
4. `finalized` è `True` solo se il testo ripulito **non** sembra più una bozza
   (altrimenti messaggio d'errore onesto).

### 4.3 Promozione delle risposte

Tre strade: `ask --promote`, `knowledge promote <id>`, `answer.auto_promote`
(+ `answer.min_confidence_to_promote`). La logica è in
`Retriever._should_promote()` ed è coperta da `promote_test.py`. La promozione
è idempotente; `unpromote` rimuove il chunk da Qdrant, BM25, LDA e catalogo.

### 4.4 Interfaccia web

- server `http.server` + `ssl`, nessuna dipendenza aggiuntiva;
- frontend Alpine.js **incluso nel repo** (identico a `alpinejs@3.14.9`,
  verificato via SHA-256 in `web_test.py`): funziona offline;
- CSP `default-src 'none'` con solo `'self'`: il browser non può caricare né
  inviare nulla verso altri domini. **Non allentarla** e non aggiungere URL
  esterni negli asset (il test fallisce se lo fai);
- nessuna autenticazione, nessuno storico; default su `127.0.0.1`;
- modelli caricati una volta in background, domande serializzate da un lock;
- la pagina non promuove e non salva (salvo `--save` / `web.save_answers`).

---

## 5. Test

```bash
python tests/smoke_test.py            # pipeline completa, LLM stub, embedding hashing
python tests/epub_extraction_test.py  # casi limite del parser EPUB
python tests/answer_truncation_test.py
python tests/num_predict_test.py
python tests/draft_recovery_test.py   # 62 controlli: reasoning, prefill, probe, think auto
python tests/promote_test.py          # 16 controlli: logica di promozione
python tests/web_test.py              # 56 controlli: HTTP/HTTPS, errori, offline, CLI
python tests/versioning_test.py       # 25 controlli
```

Stato ultima esecuzione (1.11.1): **tutti verdi**. `rag version check` →
"tutto allineato". I test usano un finto server Ollama (`http.server`) e
`Retriever.__new__` dove serve: non richiedono GPU né modelli scaricati.

Nota: `smoke_test.py` crea `.tmp_smoke/` e `data/` temporanei; sono in
`.gitignore`.

---

## 6. Cosa resta aperto / idee per chi continua

Nessuno di questi è un bug noto: sono estensioni ragionevoli.

1. **Valutazione della qualità del retrieval**: manca un set di domande con
   risposte attese e metriche (recall@k, MRR, fedeltà delle citazioni). È il
   prossimo passo con più valore: senza numeri non si può dire se un cambio di
   chunking o di `k` migliora davvero.
2. **Streaming della risposta** nella web UI (oggi `/api/ask` risponde a fine
   generazione). Richiede streaming anche in `LLM.chat` e gestione SSE.
3. **OCR per PDF scansionati** (limite noto, non incluso).
4. **Reranker più leggero** per portatili: `BAAI/bge-reranker-base` o
   `jinaai/jina-reranker-v2-base-multilingual` sono già configurabili.
5. **Qdrant server** per concorrenza reale multi-processo (la modalità
   `local` è single-process).
6. **Rerun del probe `think` in `rag doctor`** è già presente; si potrebbe
   memorizzare l'esito in `data/` per evitare una chiamata a ogni doctor.
7. **Autenticazione/reverse proxy** per esporre la web UI oltre `localhost`:
   documentato nel README, non implementato (scelta deliberata: "senza
   autenticazione" era un requisito).
8. **Promozione automatica**: oggi la soglia guarda solo lo score del
   reranker. Si potrebbe aggiungere un controllo di copertura (es. almeno 2
   fonti distinte) o un giudizio LLM di fedeltà prima di promuovere.

---

## 7. Trappole note dell'ambiente

- `python -m rag version bump -m A -m B`: **non è cumulativo**, viene scritto
  solo l'ultimo `-m`. Per più voci riscrivere l'entry del CHANGELOG a mano.
- `Config()` vuoto non contiene chiavi: usare `load_config("config.yaml")`.
- I file di stato (`data/`) non sono versionati: dopo un clone serve `ingest`.
- `embeddings.offline` / `reranker.offline` a `true` evitano ogni chiamata a
  HuggingFace, ma falliscono se il modello non è già in cache.
- Non aggiungere script esterni o CDN a `rag/web/static/`: la CSP li blocca e
  `web_test.py` fallisce.

---

## 8. Cronologia recente (dettaglio in `CHANGELOG.md`)

- **1.11.1** — rimosso uno script esterno finito per errore in `index.html`;
  CSP `default-src 'none'`; test anti-URL-esterni.
- **1.11.0** — comando `rag web` (pagina singola, HTTP/HTTPS, Alpine.js locale).
- **1.10.1** — `answer.auto_promote` e `min_confidence_to_promote` finalmente
  lette dal codice; `_should_promote()`; test promozione.
- **1.10.0** — `llm.think: auto`, `thinking_controls()`, probe a tre verdetti,
  messaggio `rag doctor` corretto.
- **1.9.0** — prefill dell'assistente, `abort_if`, `finalized` onesto.
- **1.8.x** — riconoscimento bozze/ragionamento, finalizzazione, probe
  empirico di `think`.
