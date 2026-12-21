# Changelog

Tutte le modifiche rilevanti del progetto, in ordine dalla piu' recente.

Convenzione delle versioni (semver adattato a un progetto locale):

- **major** (`2.0.0`, `3.0.0`): cambia una funzionalita' importante o
  l'architettura, oppure rompe la compatibilita' con indici e configurazioni
  esistenti.
- **minor** (`1.1.0`, `1.2.0`, `1.3.0`): modifica reale ma non distruttiva:
  nuovo comando, nuovo parametro, comportamento migliorato.
- **patch** (`1.1.1`): correzione di bug o ritocco senza cambi funzionali.

Ogni voce e' generata da `python -m rag version bump ...`.

## [1.11.1] - 2026-11-11
### correzione (patch)
- **Rimosso uno script esterno da `rag/web/static/index.html`**: `<script src="https://sites.super.myninja.ai/_assets/ninja-daytona-script.js">` era stato inserito in automatico dallo strumento di scrittura file dell'ambiente di sviluppo, non dal progetto.
- CSP piu' stretta: `default-src 'none'`, solo risorse servite dallo stesso server; nessun dominio esterno ammesso.
- Tolta la favicon `data:`; `/favicon.ico` risponde `204`, cosi' nessuna richiesta finisce in 404.
- `tests/web_test.py` (56 controlli): fallisce se negli asset web compare un URL esterno o un'API di rete, e verifica che `alpine.min.js` sia identico (SHA-256) ad `alpinejs@3.14.9` ufficiale.

## [1.11.0] - 2026-11-11
### modifica (minor)
- **Nuovo comando `rag web`**: interfaccia web a pagina singola per scrivere il prompt e leggere la risposta con le fonti. Nessuna autenticazione, nessuno storico.
- Server della libreria standard (`http.server` + `ssl`), nessuna nuova dipendenza. Frontend Alpine.js servito localmente (funziona offline).
- Porta e protocollo configurabili: `--port`, `--host`, `--https`, `--cert`, `--key`, oppure sezione `web:` in `config.yaml`. Default 8080 (http) / 8443 (https).
- `--https` senza certificato genera una volta un autofirmato in `data/web/` (SAN `localhost`, `127.0.0.1`, chiave `0600`).
- Modelli caricati una volta in background (`/api/status` riporta loading/ready/error); domande serializzate da un lock.
- Sicurezza: ascolto di default su `127.0.0.1`, CSP restrittiva, protezione path traversal, limite corpo 64 KB e domanda 8000 caratteri, handshake TLS nel thread della richiesta.
- Nuovo `tests/web_test.py`: 47 controlli (HTTP, HTTPS, errori, stato di caricamento, CLI).

## [1.10.1] - 2026-11-03
### correzione (patch)
- Promozione automatica: `answer.auto_promote` e `answer.min_confidence_to_promote` ora sono lette davvero (prima erano solo documentate).
- Nuovo `Retriever._should_promote()`: decisione isolata e testabile (promozione esplicita, automatica, soglia di score).
- `rag ask` e `rag shell` stampano `doc_id` della conoscenza derivata creata (o segnalano che era gia' presente).
- Nuovo `tests/promote_test.py`: 16 controlli sulla logica di promozione.

## [1.10.0] - 2026-11-03
### modifica (minor)
- **`llm.think` accetta `auto`** (nuovo default). Con `auto` il valore di `think` viene deciso dai metadati di `/api/show`: se il modello dichiara `thinking.values: [true]` si invia `think: true` e si legge solo `message.thinking`; se dichiara `[true, false]` si invia `false`.
- Corretto un errore di impostazione: su `qwen3:4b` il reasoning **non e' disattivabile** (`values: [true]`), e `think: false` e' il percorso rotto — Ollama lo accetta e riversa il ragionamento in `content` (bug noto ollama#12917, ollama#13154). Insistere con `false` non poteva funzionare, indipendentemente dalla versione del server.
- `LLM.thinking_controls()` legge `values`/`default` da `/api/show` (con cache); `LLM._resolve_think()` traduce la configurazione nel valore da inviare.
- `thinking_probe()` ora distingue tre esiti: `disattivabile`, `non_disattivabile`, `ignorato`. Prima un modello non disattivabile veniva etichettato come "server da aggiornare", che era un consiglio sbagliato.
- `rag doctor` spiega il caso reale e indica il rimedio: variante `-instruct` del modello (nessun reasoning) oppure `think: auto`.
- `/no_think` non viene piu' aggiunto al prompt quando si invia `think: true` (le due istruzioni si contraddicono).
- `tests/draft_recovery_test.py` esteso a 62 controlli: tre esiti della sonda e comportamento di `think: auto`.

## [1.9.0] - 2026-11-03
### modifica (minor)
- **Prefill dell'assistente** (`answer.prefill`, default `true`): le prime parole della risposta vengono inserite come turno `assistant` in coda ai messaggi. Il modello non puo' piu' aprire con un preambolo di ragionamento: deve continuare il testo. E' l'intervento che funziona anche quando il server ignora `think: false`, perche' non dipende dal parametro ma dalla struttura della conversazione.
- Il seed del prefill viene rimosso dalla risposta finale (`_strip_prefill`), sia quando Ollama restituisce il testo completo sia quando restituisce la sola continuazione.
- **Stop delle continuazioni su bozza** (`abort_if` in `LLM.chat_with_continuation`): se il testo troncato e' gia' ragionamento/bozza, proseguirlo non produce una risposta. La continuazione viene interrotta invece di bruciare altri `num_predict` (nel caso reale: 3 chiamate x 1200 token con zero output utile).
- `meta.answer.finalized` e' ora onesto: `true` solo se la finalizzazione ha prodotto un testo valido e non ancora riconoscibile come bozza. Prima veniva impostato a `true` anche quando la "versione finale" era ancora ragionamento, e la CLI stampava un messaggio fuorviante.
- Nuova utility `Retriever._prefill_seed` (seed per it/en/fr/de/es).
- `tests/draft_recovery_test.py` esteso a 52 controlli: prefill, rimozione del seed, stop delle continuazioni, onesta' di `finalized`.

## [1.8.1] - 2026-11-03
### correzione (patch)
- rag doctor ora verifica empiricamente se il server Ollama onora think:false (LLM.thinking_probe): legge /api/show e fa una chiamata minima, segnalando se il ragionamento finisce nella risposta. Test esteso a 39 controlli.

## [1.8.0] - 2026-11-03
### modifica (minor)
- Recupero della risposta finale quando il modello scrive ragionamento dentro `content` (Ollama 0.9.x accetta `think: false` e lo ignora): messaggio `system` separato dal prompt, riconoscimento della bozza (`looks_like_draft`), estrazione del testo tra virgolette (`extract_final_draft`) e passaggio di finalizzazione opzionale (`answer.finalize`, `answer.finalize_max_tokens`).
- Nuovo `meta.answer.finalized` per sapere se la risposta e' stata riscritta.
- Nuove utility in `rag/utils.py`: `english_ratio`, `is_mostly_english`, `looks_like_draft`, `extract_final_draft`.
- Aggiunto `tests/draft_recovery_test.py` (33 controlli) che riproduce il caso Ollama 0.9.x + Qwen3-4B con reasoning in `content`.

## [1.7.0] - 2026-11-02
### modifica (minor)
- Budget di token esplicito: nuova chiave llm.num_predict (nome nativo Ollama) con precedenza argomento > llm.num_predict > llm.max_tokens.
- answer.max_tokens ora accetta null per delegare a llm.num_predict; il budget effettivo è registrato in meta.answer.num_predict.
- Nuovo tests/num_predict_test.py (9 controlli).

## [1.6.0] - 2026-11-01
### modifica (minor)
- Risposte non più troncate: rilevamento di done_reason=length, continuazione automatica (answer.max_continuations), budget risposta a 1200 token e /no_think nel prompt per i modelli Qwen3.
- Nuova clean_answer(): rimuove il ragionamento narrato preservando elenchi e paragrafi; avviso esplicito in ask/shell e dettaglio in meta.answer.
- LLM espone last_meta (done_reason, eval_count, thinking_chars) e chat_with_continuation().
- Nuovo tests/answer_truncation_test.py con finto server Ollama (18 controlli).

## [1.5.0] - 2026-02-11
### modifica (minor)
- Nuovo modulo `rag/versioning.py`: fonte di verita' nel file `VERSION`, sincronizzazione automatica di `rag/__init__.py` e `pyproject.toml`, changelog generato.
- Nuovo comando `rag version` con azioni `show`, `bump`, `log`, `check`, `set`.
- Comando `/version` nella shell interattiva.
- `rag doctor` mostra la versione e segnala eventuali disallineamenti tra i file.
- Aggiunto `tests/versioning_test.py`.

## [1.4.0] - 2026-02-11
### modifica (minor)
- Nuova shell interattiva `rag shell`: carica embedder e reranker una volta sola e riusa l'indice per tutte le domande (`/k`, `/topics`, `/rerank`, `/derived`, `/doc`, `/save`, `/promote`, `/sources`, `/stats`).
- Modalita' offline per i modelli Hugging Face (`embeddings.offline`, `reranker.offline`) con `HF_HUB_OFFLINE` e `TRANSFORMERS_OFFLINE`.
- Lookup della dimensione degli embedding compatibile con le diverse versioni di `sentence-transformers`.

## [1.3.0] - 2026-02-11
### modifica (minor)
- Estrazione EPUB riscritta: `_HTMLTextExtractor` con `_in_head` e `_skip_stack`, fallback diretto sugli entry HTML dello zip quando `ebooklib` non riconosce il documento.
- Decodifica robusta dei byte (utf-8-sig, utf-8, utf-16, cp1252, latin-1).
- Diagnostica esplicita per EPUB con DRM, senza HTML o composti solo da immagini scannerizzate (con suggerimento OCR).
- Nuovo comando `rag inspect` per diagnosticare l'estrazione di PDF/EPUB.
- Nuovo `tests/epub_extraction_test.py` (9 controlli).

## [1.2.0] - 2026-02-11
### modifica (minor)
- Rimozione del testo di ragionamento dai modelli Qwen3: `clean_label` per le etichette dei topic e `clean_context` per i contesti generati.
- Prompt di etichettatura con messaggio di sistema, few-shot e limite di token piu' stretto.
- Sanificazione delle etichette anche in lettura (`topic_table`), con fallback sulle prime parole del topic.

## [1.1.0] - 2026-02-11
### modifica (minor)
- Log di avanzamento durante il Contextual Retrieval (percentuale, ritmo, ETA) sia in modalita' sequenziale sia parallela.
- Log di inizio/fine embedding con tempo impiegato e dispositivo usato.

## [1.0.0] - 2026-02-11
### funzionalita' importante (major)
- Prima release: ingestione progressiva di PDF/EPUB/TXT/MD con deduplicazione a tre livelli (hash file, hash contenuto, ID deterministico).
- Contextual Retrieval all'ingestione con cache su disco.
- Embedding `BAAI/bge-m3` su Qdrant (embedded o remoto), vettore nominato `dense`.
- Modello LDA versionato su disco con `partial_fit`, coerenza UMass, rilevamento di drift e rigenerazione.
- Retrieval ibrido dense + BM25 con fusione RRF e reranker cross-encoder.
- Generazione locale via Ollama (Qwen3 4B) con citazioni e provenienza per documento.
- Knowledge store incrementale: risposte salvate e promozione a conoscenza derivata.
