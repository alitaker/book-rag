# RAG locale: Qdrant + LDA + Contextual Retrieval + reranker

Sistema di retrieval-augmented generation **interamente locale** per PDF ed EPUB, con:

- **Qdrant** come vector store (modalità embedded su disco oppure server);
- **Contextual Retrieval** in ingestion: ogni chunk riceve un contesto generato da un LLM locale (Qwen3-4B via Ollama, oppure endpoint OpenAI-compatibile con llama.cpp/vLLM);
- **LDA** persistente e incrementale per il topic modeling, usato come **filtro delle query**;
- **reranker** locale cross-encoder (default `BAAI/bge-reranker-v2-m3`) con fallback;
- **hybrid retrieval** denso + BM25 con fusione RRF;
- **ingestion progressiva** con deduplicazione a tre livelli (file, contenuto, chunk);
- **metadati di provenienza** per citare titolo, autore, pagina/capitolo e id del chunk;
- **conoscenza incrementale**: le risposte generate vengono salvate e possono essere promosse a nuovi chunk indicizzati, con tracciamento delle fonti originali.

---

## 1. Architettura

```
                    ┌──────────────────────────────┐
  PDF / EPUB ──────▶│ extract.py                   │
                    │ pypdf / ebooklib             │
                    │ titolo, autore, pagine, cap. │
                    └──────────────┬───────────────┘
                                   │ Document + Section
                    ┌──────────────▼───────────────┐
                    │ chunking.py                  │
                    │ chunk ~1200 char, overlap    │
                    └──────────────┬───────────────┘
                                   │ Chunk
                    ┌──────────────▼───────────────┐
                    │ contextualizer.py            │
                    │ Qwen3-4B: 1-2 frasi di       │
                    │ contesto per ogni chunk      │
                    │ + cache su disco             │
                    └──────────────┬───────────────┘
                                   │ context + text
          ┌────────────────────────┼─────────────────────────┐
          │                        │                         │
┌─────────▼─────────┐   ┌──────────▼──────────┐   ┌──────────▼─────────┐
│ embeddings.py     │   │ topics.py (LDA)     │   │ bm25.py            │
│ bge-m3 / e5 / ... │   │ fit / partial_fit   │   │ BM25Okapi persist. │
└─────────┬─────────┘   │ coerenza + drift    │   └──────────┬─────────┘
          │             └──────────┬──────────┘              │
          │                        │ topic ids               │
┌─────────▼────────────────────────▼─────────────────────────▼─────────┐
│ store.py — Qdrant (dense) + payload: doc_id, titolo, autore, pagina, │
│ capitolo, testo, contesto, topic, kind, provenienza                  │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │
  query ──▶ topic della query ──▶ filtro Qdrant ──▶ dense + BM25 ──▶ RRF
        ──▶ reranker cross-encoder ──▶ top-k con citazioni ──▶ LLM ──▶ risposta
                                                                  │
                                                        knowledge.py (salvataggio
                                                        e promozione a indice)
```

### Perché il contesto prima dell'embedding

Il chunk da solo è spesso ambiguo ("il rapporto è 3:1", "come detto sopra"). Il
contesto generato àncora il chunk al documento e alla sua posizione; viene
anteposto sia al testo passato all'embedder sia a quello indicizzato in BM25.
È la tecnica descritta come *Contextual Retrieval*: riduce i falsi negativi
nelle query che usano sinonimi o linguaggio diverso dal documento.

---

## 2. Installazione

### 2.1 Dipendenze Python

```bash
cd qdrant_lda_rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# modelli locali (consigliato)
pip install torch sentence-transformers
```

Senza `torch`/`sentence-transformers` il sistema funziona comunque, ma usa un
**embedder hashing** deterministico e un reranker a similarità: qualità molto
inferiore, utile solo per test o demo. Il comando `doctor` segnala quale
provider è attivo.

### 2.2 Qwen3-4B con Ollama

```bash
# installa Ollama: https://ollama.com
ollama pull qwen3:4b
ollama serve            # default http://localhost:11434
```

Il client usa `/api/chat` con `think: false`, così Qwen3 non emette il blocco di
reasoning e la latenza resta contenuta. Se usi un modello diverso:

```bash
export RAG__LLM__MODEL=qwen3:8b
# oppure modifica config.yaml -> llm.model
```

### 2.3 Alternativa: llama.cpp / vLLM (OpenAI-compatibile)

```yaml
llm:
  provider: openai
  base_url: http://localhost:8080   # server llama.cpp o vLLM
  model: qwen3-4b
```

### 2.4 Qdrant

- **Locale (default)**: nessun server, i dati finiscono in `data/qdrant`.
- **Server**: `docker run -p 6333:6333 qdrant/qdrant`, poi in config:

```yaml
qdrant:
  mode: remote
  url: http://localhost:6333
  api_key: null
```

In modalità locale Qdrant acquisisce un lock sulla directory: non lanciare due
processi di ingestion/query contemporaneamente sullo stesso `data_dir`.

### 2.5 Requisiti hardware indicativi

| Componente | RAM/VRAM | Note |
|---|---|---|
| Qwen3-4B (Ollama, Q4) | ~3-4 GB | CPU ok, GPU consigliata |
| `BAAI/bge-m3` | ~2 GB | embedding multilingua, 1024 dim |
| `BAAI/bge-reranker-v2-m3` | ~2 GB | cross-encoder, lento su CPU |
| Alternativa leggera | ~1 GB | `intfloat/multilingual-e5-small` + `BAAI/bge-reranker-base` |

Su macchine con 8 GB di RAM si può usare `bge-m3` + reranker base; con 4 GB
meglio `multilingual-e5-small` e reranker base, oppure disattivare il reranker
(`reranker.enabled: false`) e affidarsi a RRF.

Il primo avvio di `sentence-transformers` scarica i pesi da Hugging Face: serve
connessione una volta sola, poi tutto funziona offline.

---

## 3. Configurazione

Tutto in `config.yaml`. Ogni chiave è sovrascrivibile da ambiente con il
prefisso `RAG__` e `__` come separatore di livello:

```bash
export RAG__EMBEDDINGS__MODEL=BAAI/bge-m3
export RAG__TOPICS__N_TOPICS=16
export RAG__RETRIEVAL__FINAL_K=10
```

Parametri che contano davvero:

| Chiave | Default | Note |
|---|---|---|
| `chunking.size` / `overlap` | 1200 / 200 | in caratteri; per testi molto densi 800-1000 |
| `contextual.enabled` | true | disattivabile con `--no-context` |
| `topics.n_topics` | 12 | k dell'LDA; 8-20 per librerie personali |
| `topics.min_docs` | 40 | sotto questa soglia LDA non viene addestrato |
| `topics.quality_threshold` | 0.18 | coerenza UMass minima; sotto → rebuild |
| `topics.drift_threshold` | 0.35 | frazione di chunk a bassa confidenza → rebuild |
| `retrieval.dense_limit` / `bm25_limit` | 40 / 40 | candidati per ramo |
| `retrieval.final_k` | 8 | contesti passati al reranker/LLM |
| `reranker.model` | bge-reranker-v2-m3 | cross-encoder multilingua |
| `llm.think` | auto | `auto` decide dai metadati di `/api/show`; `true`/`false` forzano |
| `llm.num_predict` | null | token massimi per chiamata (nome nativo Ollama); se null vale `llm.max_tokens` |
| `llm.max_tokens` | 512 | alias storico di `num_predict` |
| `answer.max_tokens` | 1200 | budget della risposta; `null` → usa `llm.num_predict` |
| `answer.max_continuations` | 2 | quante volte proseguire una risposta troncata |
| `answer.prefill` | true | mette in bocca al modello le prime parole: impedisce il reasoning ad alta voce |
| `answer.finalize` | true | se il testo sembra una bozza, chiede una versione finale |
| `answer.finalize_max_tokens` | 1200 | budget della chiamata di finalizzazione |
| `answer.auto_promote` | false | promuove da sola le risposte con fonti sopra soglia |
| `answer.min_confidence_to_promote` | 0.0 | score minimo della fonte migliore per la promozione automatica |
| `web.host` | 127.0.0.1 | indirizzo di ascolto dell'interfaccia web; `0.0.0.0` = tutta la rete |
| `web.port` | null | porta; `null` = 8080 in http, 8443 in https |
| `web.https` | false | HTTPS; senza `cert`/`key` genera un certificato autofirmato |
| `web.cert` / `web.key` | null | certificato e chiave PEM |
| `web.save_answers` | false | salva comunque le risposte del web nel knowledge store |

---

## 4. Uso

### 4.1 Ingestion

```bash
# primi documenti
python -m rag ingest ./libri --recursive

# aggiunta progressiva (i duplicati vengono saltati)
python -m rag ingest ./nuovi_libri

# reindicizzazione forzata di un file
python -m rag ingest ./libri/manuale.pdf --force

# senza Contextual Retrieval (più veloce, meno preciso)
python -m rag ingest ./libri --no-context

# prova a vuoto: estrae e conta i chunk senza scrivere
python -m rag ingest ./libri --dry-run

# forza il rebuild dell'LDA a fine ingestion
python -m rag ingest ./libri --topics always
```

L'ingestion è **idempotente**: gli id dei chunk sono UUID5 derivati da
`doc_id + indice + hash del testo`, quindi rieseguirla non duplica nulla.

### 4.2 Query (solo retrieval, senza LLM generativo)

```bash
python -m rag query "come si potano le rose?" -k 6
python -m rag query "irrigazione" --no-topics --json
python -m rag query "capitolo sulle galassie" --doc <doc_id>
```

Output: per ogni passaggio, titolo/autore/pagina o capitolo, score del
reranker, estratto di contesto e testo.

### 4.3 Ask (risposta con citazioni)

```bash
python -m rag ask "riassumi i punti chiave sull'irrigazione"
python -m rag ask "confronta le due teorie" --promote
```

`--promote` salva la risposta **e** la indicizza come conoscenza derivata.
`--no-save` evita di scrivere nel knowledge store.

#### Perche' `ask` ricarica i modelli a ogni domanda

Ogni invocazione della CLI e' un **processo nuovo**: `ask` carica embedder
(`bge-m3`, ~2,3 GB) e reranker (`bge-reranker-v2-m3`, ~2,3 GB) in RAM, risponde
ed esce. Alla domanda successiva si ricomincia. E' normale e non e' un bug: non
esiste memoria condivisa tra processi diversi.

Il costo reale e' di 2-6 secondi per domanda (di piu' a freddo, quando i pesi
non sono nella page cache del sistema operativo). Per sessioni di domande
conviene la shell interattiva, che carica tutto una volta sola:

```bash
python -m rag shell
```

```
rag> Che cosa dice il libro sul respiro Ujjayi?
...risposta con citazioni...

rag> /k 12
rag> /topics off
rag> Confronta questo con la pratica dei sogni
rag> /exit
```

Comandi: `/k N`, `/topics on|off`, `/rerank on|off`, `/derived on|off`,
`/doc <doc_id>|off`, `/save on|off`, `/promote on|off`, `/sources`, `/stats`,
`/help`, `/exit` (o Ctrl-D). Il risparmio e' di ~4 s per domanda e la memoria
resta occupata una volta sola.

#### Evitare le chiamate di rete a HuggingFace

A ogni caricamento `sentence-transformers` interroga `huggingface.co` per
verificare revisioni e file (gli `HEAD`/`GET` che vedi nel log). Con i modelli
gia' in cache puoi disattivarlo:

```yaml
embeddings:
  offline: true
reranker:
  offline: true
```

Equivale a esportare `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1`. Il
caricamento usa solo `~/.cache/huggingface` e non tocca la rete. Attivalo **dopo**
aver scaricato i modelli almeno una volta, altrimenti il caricamento fallisce.

#### Risposta troncata a metà frase

Se la risposta si interrompe (per esempio `Yama: astensione dalla`) il modello
ha esaurito il budget di token, quasi sempre perché Qwen3 ha scritto il
ragionamento dentro `content` invece di tenerlo separato. Il sistema ora
interviene su tre livelli:

1. **`/no_think` nel prompt** (`llm.disable_thinking_in_prompt: true`): rete di
   sicurezza per le versioni di Ollama che ignorano `think: false`. Viene
   aggiunto solo ai modelli con `qwen3` nel nome.
2. **Budget più ampio** (`answer.max_tokens: 1200`): il reasoning non consuma
   più lo spazio della risposta.
3. **Continuazione automatica** (`answer.max_continuations: 2`): quando Ollama
   risponde con `done_reason: "length"`, la risposta parziale viene rimandata
   come turno dell'assistente con la richiesta "continua da dove ti sei
   interrotto" e i pezzi vengono uniti.

In più `clean_answer()` rimuove il ragionamento narrato che a volte precede la
risposta (`Okay, let's tackle this question. The user is asking...`), mantenendo
però elenchi e paragrafi. Se dopo le continuazioni la risposta resta troncata,
`ask` e `shell` stampano un avviso con `done_reason` e numero di continuazioni;
in `--json` il dettaglio è in `meta.answer`:

```json
"meta": {
  "answer": {
    "truncated": false,
    "done_reason": "stop",
    "eval_count": 412,
    "continuations": 0,
    "raw_chars": 1503,
    "cleaned_chars": 1498
  }
}
```

Se il modello produce **solo** ragionamento, la risposta diventa un messaggio
esplicito che invita ad alzare `answer.max_tokens`, invece di mostrare un
paragrafo di ragionamento spacciato per risposta.

Per controllare la versione di Ollama (il supporto a `think` è arrivato nella
0.9): `ollama --version`. Con `OLLAMA_KEEP_ALIVE=30m` il modello resta in
memoria e le continuazioni non pagano il ricaricamento.

#### `num_predict` e `max_tokens`: sono la stessa cosa

`num_predict` è il nome nativo dell'opzione Ollama che limita i token generati.
`max_tokens` è solo un alias che il progetto accetta per comodità. Nel payload
HTTP finisce sempre `num_predict`:

```json
{ "model": "qwen3:4b", "options": { "num_predict": 1200, "num_ctx": 8192 } }
```

La precedenza è esplicita:

```
argomento della chiamata  >  llm.num_predict  >  llm.max_tokens
```

Quindi `answer.max_tokens: 1200` **è** `num_predict: 1200` per la risposta
finale. Se preferisci un unico valore globale, imposta `llm.num_predict` e metti
`answer.max_tokens: null`:

```yaml
llm:
  num_predict: 1600      # vale per contesti, etichette e risposte
answer:
  max_tokens: null       # non forzare un budget diverso per la risposta
```

Il budget effettivo viene registrato in `meta.answer.num_predict`, così puoi
verificare cosa è stato realmente inviato a Ollama:

```bash
python -m rag ask "domanda" --json | python -c "import json,sys; print(json.load(sys.stdin)['meta']['answer'])"
```

Attenzione: `num_predict` non è la lunghezza del contesto. Quella è `num_ctx`
(default 8192 token), che deve contenere prompt + contesto + risposta. Se alzi
`num_predict` oltre ~2000, valuta anche `num_ctx: 12288`.

#### `think: false` non basta: il reasoning non e' sempre disattivabile

Su `qwen3:4b` il reasoning **non si puo' spegnere**. Lo dice il modello stesso:

```bash
curl -s http://localhost:11434/api/show -d '{"model":"qwen3:4b"}' | jq '.thinking'
# { "values": [ true ], "default": true }
```

`values: [true]` significa che l'unico valore accettato e' `true`: il modello
non permette la disattivazione. La documentazione Ollama e' esplicita —
`false` richiede "no thinking output, **if the model permits it**".

Peggio: su questi modelli `think: false` e' il **percorso rotto**. Ollama
accetta il parametro, ma invece di separare il ragionamento lo riversa in
`message.content` e lascia `message.thinking` a `null`. E' un bug noto e
documentato, non una questione di versione:

- [ollama#12917 — qwen3:4b: Can't turn off thinking](https://github.com/ollama/ollama/issues/12917)
- [ollama#13154 — `think` Parameter Not Suppressing Reasoning in qwen3:4b](https://github.com/ollama/ollama/issues/13154)

Nella #13154 la controprova e' netta, sullo stesso modello e lo stesso server:

| richiesta | `content` | `thinking` |
|---|---|---|
| `think: false` | ragionamento + risposta | `null` |
| `think: null` (default) | solo risposta | ragionamento |
| `think: true` | solo risposta | ragionamento |

Quindi non esiste un "parametro diverso" da passare: il parametro e' giusto, e'
il modello a non supportare lo spegnimento. I rimedi sono due.

**1. Usare la variante instruct** (consigliato per un RAG). Dal 2507 Qwen3 ha
varianti separate per thinking e instruct:

```bash
ollama pull qwen3:4b-instruct
```

```yaml
llm:
  model: qwen3:4b-instruct   # nessun reasoning: risposta diretta
```

E' la soluzione migliore: nessun token speso a pensare, nessun rischio di
esaurire il budget prima della risposta, latenza piu' bassa.

**2. Lasciare `llm.think: auto`** (default del progetto). Con `auto` il valore
viene scelto leggendo `/api/show`: se il modello dichiara `values: [true]` si
invia `think: true` e si usa **solo** `message.thinking` per il ragionamento,
mai `content`. Il reasoning resta separato e la risposta e' pulita, al prezzo
dei token di thinking.

```yaml
llm:
  think: auto    # auto | true | false
```

Per sapere in che caso ti trovi:

```bash
python -m rag doctor
```

Tre esiti possibili:

- `Reasoning: disattivato correttamente` → `think: false` funziona.
- `Reasoning: NON disattivabile su questo modello (thinking.values = [true])`
  → e' il caso di `qwen3:4b`: usa la variante instruct o `think: auto`.
- `Reasoning: think: false IGNORATO dal server` → il server ignora davvero il
  parametro: aggiorna Ollama o usa la variante instruct.

#### Il modello scrive il ragionamento dentro la risposta

Sintomo: `=== Risposta ===` contiene frasi come *"Okay, the user is asking..."*,
*"Let me draft:"*, *"Wait, check word count"*, e il testo vero sta tra
virgolette, in mezzo ai commenti. Spesso il ragionamento è in inglese anche se
la risposta richiesta è in italiano.

Causa: **Ollama 0.9.x accetta `think: false` e lo ignora** se il template del
modello non espone `enable_thinking`. Il parametro non produce errore, quindi il
codice non se ne accorge. Verifica in un colpo:

```bash
curl -s localhost:11434/api/chat -d '{
  "model":"qwen3:4b",
  "messages":[{"role":"user","content":"Quanto fa 2+2?"}],
  "think":false, "stream":false
}' | jq '.message | {content: (.content|.[0:120]), thinking: (.thinking|.[0:120])}'
```

- `thinking` vuoto e `content` pulito → `think: false` funziona.
- `thinking` è `null` e `content` contiene ragionamento → il template lo ignora.

Non è un problema di budget: se il log dice `done_reason=length` con
`eval_count` pari al budget per **più continuazioni consecutive**, alzare
`answer.max_tokens` peggiora le cose (dai più spazio alla divagazione).

Il progetto si difende su cinque livelli:

0. **Prefill dell'assistente** (`answer.prefill: true`). Ai messaggi viene
   aggiunto un turno `assistant` con le prime parole della risposta ("Ecco il
   testo:"). Il modello non puo' aprire con "Okay, the user is asking...":
   deve continuare una frase gia' iniziata. E' il livello piu' forte, perche'
   non dipende dal fatto che il server onori `think` — agisce sulla struttura
   della conversazione, non su un parametro. Il seed viene poi rimosso dalla
   risposta mostrata (`_strip_prefill`).
1. **Messaggio `system` separato** dal contenuto. Qwen3 dà molto più peso a un
   ruolo `system` esplicito ("Rispondi SOLO con il testo finale, nessun
   preambolo") che a un'istruzione annegata in un unico messaggio `user`.
2. **`looks_like_draft()`** riconosce il caso: marcatori forti (`let me draft`,
   `bozza:`, `draft:`), almeno due deboli (`wait,`, `hmm,`, `max 250 words`) o
   testo in inglese quando `llm.language` non lo è.
3. **`extract_final_draft()`** recupera la bozza più lunga tra virgolette
   (`"..."`, `“...”`, `«...»`) o, in mancanza, ciò che segue `Bozza:` /
   `Draft:` / `Versione finale:`.
4. **Finalizzazione** (`answer.finalize: true`): se dopo i passi 2–3 il testo
   sembra ancora una bozza, una seconda chiamata breve riscrive solo la
   versione finale. Costa un secondo in più, ma **non dipende dal fatto che
   Ollama onori `think`**, quindi funziona con qualsiasi versione.

```yaml
answer:
  prefill: true             # false = nessun turno assistant forzato
  finalize: true            # false = nessuna seconda chiamata
  finalize_max_tokens: 1200 # budget della chiamata di finalizzazione
```

Se il log mostra `done_reason=length` per piu' continuazioni consecutive e la
risposta e' ancora ragionamento, il problema **non e' il budget**: allungare
`answer.max_tokens` da' solo piu' spazio alla divagazione. Con `prefill` attivo
la continuazione viene inoltre interrotta (`abort_if`) appena il testo prodotto
e' riconoscibile come bozza, invece di spendere altri `num_predict`.

`meta.answer.finalized` dice se la risposta è stata riscritta:

```bash
python -m rag ask "domanda" --json | python -c "import json,sys; print(json.load(sys.stdin)['meta']['answer'])"
```

Per sapere in un colpo se il tuo server onora `think: false`:

```bash
python -m rag doctor
```

Stampa `Reasoning: disattivato correttamente` oppure `Reasoning: think: false
IGNORATO dal server`, leggendo `/api/show` e facendo una chiamata minima
(~20 token). Con Ollama ≥ 0.9.9 il parametro è gestito per tutti i template.

Se il problema è sistematico, la soluzione definitiva resta aggiornare Ollama
(≥ 0.9.9 gestisce `think` per tutti i template) oppure usare un `Modelfile`
derivato che rimuove il blocco di reasoning dal template:

```bash
ollama show qwen3:4b --template   # controlla se enable_thinking è gestito
```


### 4.3b Interfaccia web

Una pagina sola: si scrive il prompt, si legge la risposta con le fonti.
Nessuna autenticazione, nessuno storico (ogni domanda sostituisce la
precedente; nulla viene salvato nel browser).

```bash
python -m rag web                          # http://localhost:8080
python -m rag web --port 9000              # porta a scelta
python -m rag web --https                  # https://localhost:8443, certificato autofirmato
python -m rag web --https --port 9443
python -m rag web --port 443 --cert fullchain.pem --key privkey.pem
python -m rag web --host 0.0.0.0 --port 8080   # raggiungibile dalla LAN
```

Le opzioni da riga di comando prevalgono sulla sezione `web:` di
`config.yaml`. Con `--https` senza `--cert` viene generato (una volta sola,
con `openssl`) un certificato in `data/web/cert.pem` + `key.pem`, valido per
`localhost` e `127.0.0.1`: il browser mostrera' un avviso, ed e' atteso.
`--cert` da solo abilita gia' HTTPS; se il PEM contiene anche la chiave,
`--key` si puo' omettere. Porte sotto la 1024 richiedono privilegi di root.

Come funziona:

- **server Python** della libreria standard (`http.server` + `ssl`): nessuna
  dipendenza in piu';
- **frontend Alpine.js** (~45 KB) servito localmente da `rag/web/static/`:
  funziona offline, nessuna CDN. La pagina contatta solo il server da cui e'
  servita (`/api/status`, `/api/ask`); la CSP `default-src 'none'` impedisce al
  browser di caricare o inviare qualsiasi cosa verso altri domini, e
  `tests/web_test.py` fallisce se negli asset compare un URL esterno;
- i modelli vengono caricati **una volta**, in background: la pagina risponde
  subito con "modelli in caricamento" e diventa "pronto" da sola;
- le domande sono **serializzate**: c'e' un solo Ollama e Qdrant `local` non
  regge accessi concorrenti, quindi due richieste simultanee si mettono in
  coda;
- dalla pagina si regolano numero di fonti, filtro topic LDA, reranker e
  inclusione della conoscenza derivata; la promozione **non** e' esposta.
  Per salvare le risposte nel knowledge store: `--save` o `web.save_answers`;
- `Ctrl+Invio` invia la domanda.

API, utili anche da script:

```bash
curl -s localhost:8080/api/status
curl -s localhost:8080/api/ask -H 'Content-Type: application/json' \
     -d '{"question": "Cosa sono Yama e Niyama?", "k": 6}'
```

> **Sicurezza.** Di default ascolta solo su `127.0.0.1`. Con `--host 0.0.0.0`
> chiunque raggiunga la porta puo' interrogare la libreria e consumare
> CPU/GPU. Su una rete non fidata mettilo dietro un reverse proxy con
> autenticazione (Caddy, nginx) o un tunnel SSH:
> `ssh -L 8080:localhost:8080 utente@server`.

### 4.4 Topic model

```bash
python -m rag topics status      # versione, coerenza, dimensione corpus
python -m rag topics show        # topic + etichette + top words
python -m rag topics rebuild     # rifitta da zero e riassegna i topic ai chunk
python -m rag topics relabel     # rigenera solo le etichette con l'LLM
```

### 4.5 Conoscenza incrementale

```bash
python -m rag knowledge list
python -m rag knowledge show <id>
python -m rag knowledge promote <id>     # risposta -> chunk kind="derived"
python -m rag knowledge unpromote <id>   # rimuove il chunk derivato
python -m rag knowledge stats
```

I chunk derivati hanno:

- `kind: "derived"`;
- `derived_from`: lista dei `chunk_id` originali citati;
- `source_documents`: titoli dei documenti di provenienza;
- `answer_id`: id della risposta salvata.

Sono interrogabili come qualsiasi altro chunk (`include_derived: true` di
default) e possono essere esclusi con `--no-derived`.

#### Le tre strade per promuovere

1. **Al momento della risposta** — `python -m rag ask "..." --promote`, oppure
   `/promote on` nella shell: da li' in poi ogni risposta viene salvata *e*
   indicizzata.
2. **Dopo, su una risposta gia' salvata** — `python -m rag knowledge promote <id>`.
   L'id lo stampa `rag ask` in coda alla risposta (`Risposta salvata con id: ...`)
   e lo elenca `rag knowledge list`.
3. **Automaticamente** — `answer.auto_promote: true` in `config.yaml`. In quel
   caso si promuove solo se la risposta ha almeno una citazione e lo score
   migliore raggiunge `answer.min_confidence_to_promote` (default `0.0`, cioe'
   qualunque fonte). Alzando la soglia, per esempio a `0.6`, si indicizzano solo
   le risposte ben ancorate ai documenti.

La promozione e' idempotente: ripeterla su una risposta gia' promossa non
crea duplicati, restituisce `already: true` con lo stesso `doc_id`. Per
annullarla: `python -m rag knowledge unpromote <id>`, che cancella il chunk
derivato e riporta la risposta allo stato "solo salvata".

Cosa viene indicizzato: il testo `Domanda: ... / Risposta: ...` preceduto da un
contesto che dichiara la provenienza (`Conoscenza derivata generata il ...,
basata su: ...`). Il chunk riceve un embedding `bge-m3`, entra in BM25, viene
assegnato ai topic LDA correnti e registrato nel catalogo come documento di
tipo `knowledge`. Cosi' la risposta diventa recuperabile sia in denso sia in
lessicale, e il filtro per topic la tratta come tutto il resto.

### 4.6 Gestione documenti e diagnostica

```bash
python -m rag docs list
python -m rag docs delete <doc_id>
python -m rag stats
python -m rag doctor
python -m rag inspect ./libri/Bansenshukai.epub
```

### 4.7 File che non vengono estratti (`rag inspect`)

Se un EPUB o un PDF produce l'errore *"Nessun testo estratto"*, `inspect` dice
esattamente perche':

```bash
python -m rag inspect ./libri/Bansenshukai.epub
```

Mostra voci nello zip, file HTML, immagini, presenza di DRM, caratteri di testo
per file e un'anteprima delle prime sezioni estratte. Le cause riconosciute
automaticamente sono:

| Sintomo | Causa | Rimedio |
|---|---|---|
| `EPUB composto da immagini scannerizzate` | pagine fotografate, nessun layer di testo | OCR (`ocrmypdf`, `tesseract`) prima dell'ingestion |
| `EPUB protetto da DRM` | `META-INF/encryption.xml` | serve una copia non protetta |
| `EPUB senza file HTML/XHTML` | file malformato o rinominato | verifica il formato reale con `file` |
| testo presente in `inspect` ma non nell'ingest | markup malformato | risolto: vedi sotto |

L'estrattore HTML e' volutamente tollerante al markup sporco degli EPUB
convertiti: gestisce `<head>` non chiuso, `<body>` assente, `<script>`/`<style>`
annidati e file dichiarati con media-type sbagliato. Se `ebooklib` non restituisce
testo utile, i file XHTML/HTML vengono riletti direttamente dallo zip e
decodificati provando `utf-8-sig`, `utf-8`, `utf-16`, `cp1252` e `latin-1`.

---

## 5. Deduplicazione e ingestion progressiva

Tre livelli indipendenti:

1. **File**: `sha256` del file. Se già nel catalogo → skip immediato.
2. **Contenuto**: hash del testo normalizzato. Rileva lo stesso libro salvato
   con nome diverso o in formato diverso (PDF vs EPUB) → skip.
3. **Chunk**: UUID deterministico dal contenuto. Se il punto esiste già in
   Qdrant, non viene re-embeddata/o e non viene duplicato in BM25.

Il catalogo (`data/catalog.json`) conserva per ogni documento: titolo, autore,
tipo, path, hash, numero di chunk/caratteri, versione dei topic usata, stato.
È la fonte di verità per l'ingestion progressiva e per la cancellazione.

---

## 6. Ciclo di vita dell'LDA

L'LDA lavora su un **corpus persistente** (`data/models/lda/corpus.jsonl`) che
contiene i chunk indicizzati. Questo permette di ricostruire il modello senza
riavere i file originali.

- **Primo fit**: quando il corpus raggiunge `topics.min_docs`.
- **Aggiornamento incrementale**: `partial_fit` sui nuovi chunk, se il
  vocabolario regge (OOV ≤ 8%).
- **Rebuild automatico** se:
  - la coerenza UMass scende sotto `quality_threshold` o cala di oltre
    `max_coherence_drop` rispetto alla versione precedente;
  - la frazione di chunk con probabilità massima < 0.20 supera
    `drift_threshold` (drift del dominio);
  - troppi termini nuovi (OOV > 8%);
  - `--topics always` o `topics rebuild`.
- **Versionamento**: ogni modello è salvato in `data/models/lda/vNNNN/`
  (`vectorizer.joblib`, `model.joblib`, `meta.json`); `current.json` punta alla
  versione attiva. Le ultime 5 versioni sono conservate.
- **Riassegnazione**: quando cambia la versione, tutti i chunk in Qdrant
  ricevono i nuovi topic (gli indici dei topic cambiano significato dopo un
  rebuild, quindi non si può evitare).

Etichette: con `topics.label_topics: true` l'LLM locale assegna un nome breve a
ogni topic a partire dalle top words; sono rigenerabili con `topics relabel`.

Attenzione al reasoning di Qwen3: senza `think: false` (o con versioni di Ollama
che ignorano il parametro) il modello risponde con preamboli tipo *"Okay, let's
tackle this query. The user wants a 2-4 word label..."*. Il codice li gestisce su
tre livelli: il prompt usa un system message permissivo + few-shot e
`max_tokens` basso; `clean_label()` scarta le righe di ragionamento e tiene solo
l'ultima etichetta valida; se non resta nulla, si usa un fallback costruito
dalle top words. Anche `topic_table()` sanifica in lettura, quindi le etichette
sporche gia' salvate vengono mostrate pulite senza rifare il modello. Per
rigenerarle davvero: `topics relabel`.

### Uso dei topic nelle query

1. La query viene trasformata in distribuzione sui topic.
2. Si prendono i topic con probabilità ≥ `min_topic_prob` (max `query_top_k`).
3. Qdrant filtra con `topics MATCH ANY [...]` e BM25 con gli stessi topic.
4. Se il filtro restituisce meno di `min_topic_candidates` risultati, viene
   **ignorato automaticamente** per quella query (fallback sicuro).

Questo riduce il rumore quando la libreria contiene domini molto diversi, senza
rischiare di perdere il documento giusto.

---

## 7. Metadati e citazioni

Ogni punto Qdrant contiene:

```json
{
  "doc_id": "uuid5",
  "doc_title": "Viaggio nell'Universo",
  "doc_author": "Marta Stelle",
  "doc_type": "epub",
  "source_path": "/libri/universo.epub",
  "file_hash": "sha256...",
  "chunk_index": 7,
  "page": null,
  "chapter": "Capitolo 3",
  "char_start": 8120,
  "char_end": 9310,
  "text": "...",
  "context": "...",
  "topics": [2, 5],
  "topic_weights": {"2": 0.61, "5": 0.22},
  "topic_model_version": "v0003",
  "kind": "source",
  "created_at": "2026-01-01T10:00:00+00:00"
}
```

Per i PDF la citazione usa la pagina reale; per gli EPUB il capitolo (dal TOC
quando disponibile). Se un PDF non ha `DC:Title`, il titolo viene inferito
dalla prima riga della prima pagina (euristica conservativa) e l'evento è
registrato nei warning dell'ingestion. I chunk derivati riportano
`kind: "derived"` e la provenienza.

---

## 8. Scelte tecniche e compromessi

- **Qdrant locale vs server**: la modalità embedded è comoda e senza
  dipendenze, ma ha un lock esclusivo e niente payload index. Per volumi
  grandi o multi-processo usare il server.
- **BM25 separato**: `rank_bm25` è in-memory e persistito su joblib. Semplice e
  senza dipendenze, ma il rebuild è O(N) a ogni flush. Per milioni di chunk
  conviene passare agli sparse vector nativi di Qdrant.
- **LDA su chunk, non su documenti**: più dati e granularità migliore per il
  filtro, ma i topic possono riflettere sezioni locali. In alternativa si può
  costruire un corpus a livello di documento.
- **Contextual Retrieval**: una chiamata LLM per chunk. Con Qwen3-4B su CPU è
  il collo di bottiglia; la cache su disco evita di ripagarlo. Su GPU o con
  Ollama è accettabile per librerie personali.
- **Reranker cross-encoder**: costoso ma decisivo per la precisione. Su CPU
  `bge-reranker-v2-m3` è lento; per un portatile meglio
  `BAAI/bge-reranker-base` o `jinaai/jina-reranker-v2-base-multilingual`.
- **Promozione delle risposte**: aumenta la copertura ma può amplificare
  errori. Per questo la provenienza è sempre registrata e la promozione è
  esplicita (o controllata da `answer.auto_promote` +
  `answer.min_confidence_to_promote`).

---

## 9. Test

```bash
python tests/smoke_test.py
python tests/epub_extraction_test.py
python tests/versioning_test.py
python tests/answer_truncation_test.py
python tests/num_predict_test.py
python tests/draft_recovery_test.py
python tests/promote_test.py
python tests/web_test.py
```

`web_test.py` avvia il server con un Retriever finto su porte libere e
verifica file statici, `/api/status`, `/api/ask`, validazione dell'input,
path traversal, stato "in caricamento", init fallita, HTTPS con certificato
autofirmato e che un client TLS inattivo non blocchi gli altri.

`epub_extraction_test.py` copre i casi che rompono i parser ingenui: `<head>`
non chiuso con `<body>` assente, `<script>` non chiuso, EPUB di sole immagini
(deve fallire citando l'OCR) e HTML non dichiarato come `ITEM_DOCUMENT`
(fallback sullo zip).

Il test crea PDF ed EPUB temporanei, usa LLM stub ed embedding hashing, e
verifica: estrazione, chunking, contextual retrieval, dedup file/contenuto,
fit e update LDA, filtro topic, hybrid retrieval, rerank, citazioni,
salvataggio/promozione della conoscenza, persistenza e cancellazione.

`answer_truncation_test.py` avvia un finto server Ollama e verifica il
riconoscimento di `done_reason: length`, la continuazione automatica, il limite
di continuazioni, l'aggiunta di `/no_think` solo ai modelli Qwen3 e la pulizia
del ragionamento narrato.

`draft_recovery_test.py` riproduce il caso reale Ollama 0.9.x + Qwen3-4B: il
ragionamento finisce in `content` e la risposta vera sta tra virgolette. Verifica
il riconoscimento della bozza, l'estrazione del testo tra virgolette (dritte,
curve e caporali), il fallback con etichetta `Bozza:`, la finalizzazione con un
finto server Ollama e il fatto che una finalizzazione fallita non perda la
bozza già recuperata. Verifica inoltre il prefill dell'assistente (il turno
`assistant` in coda, la rimozione del seed dalla risposta) e lo stop delle
continuazioni quando il testo è già ragionamento. Verifica infine i tre
esiti di `thinking_probe` (`disattivabile`, `non_disattivabile`, `ignorato`) e
la scelta automatica di `think` in base a `/api/show`: 62 controlli.

`num_predict_test.py` verifica la precedenza del budget di token
(argomento > `llm.num_predict` > `llm.max_tokens`), il valore effettivamente
inviato a Ollama e il comportamento di `answer.max_tokens: null`.

`versioning_test.py` lavora su una copia temporanea del progetto e verifica
bump major/minor/patch, sincronizzazione di `VERSION`, `__init__.py` e
`pyproject.toml`, ordine del changelog, messaggi multi-riga e rilevamento dei
disallineamenti.

Per provare la pipeline reale:

```bash
python -m rag doctor
python -m rag ingest ./libri --dry-run
python -m rag ingest ./libri
python -m rag ask "domanda di prova"
```

---

## 10. Limiti noti

- PDF scansionati senza testo: serve OCR (non incluso).
- L'LDA non è incrementale nel vero senso del termine: `partial_fit` mantiene
  il vocabolario; quando il dominio cambia molto serve il rebuild (previsto).
- La qualità del Contextual Retrieval dipende dal modello locale: Qwen3-4B è
  un buon compromesso, ma su testi molto tecnici un 8B/14B aiuta.
- La modalità Qdrant locale non supporta concorrenza multi-processo.
- Le risposte generate non sono verificate factualmente: le citazioni servono
  proprio a permettere il controllo umano.

---

## 11. Struttura del progetto

```
qdrant_lda_rag/
├── config.yaml
├── requirements.txt
├── pyproject.toml
├── VERSION              # versione corrente (fonte di verità)
├── CHANGELOG.md         # storico delle modifiche
├── rag/
│   ├── config.py          # config + override env
│   ├── utils.py           # hash, id, testi, stopword
│   ├── versioning.py      # bump versione + changelog + sync metadati
│   ├── llm.py             # Ollama / OpenAI-compat / stub
│   ├── extract.py         # PDF, EPUB, TXT, MD
│   ├── chunking.py        # chunk con overlap
│   ├── contextualizer.py  # Contextual Retrieval + cache
│   ├── embeddings.py      # sentence-transformers + fallback
│   ├── store.py           # Qdrant + catalogo
│   ├── topics.py          # LDA versionato, incrementale, coherence
│   ├── bm25.py            # indice lessicale persistente
│   ├── rerank.py          # cross-encoder + fallback
│   ├── ingest.py          # pipeline di ingestion
│   ├── query.py           # hybrid retrieval + answer
│   ├── knowledge.py       # risposte e conoscenza derivata
│   ├── cli.py             # interfaccia a riga di comando
│   └── web/
│       ├── server.py      # server http/https (libreria standard)
│       └── static/        # index.html, app.js, style.css, alpine.min.js
└── tests/
    ├── smoke_test.py
    ├── epub_extraction_test.py
    ├── answer_truncation_test.py
    ├── num_predict_test.py
    ├── draft_recovery_test.py
    ├── promote_test.py
    ├── web_test.py
    └── versioning_test.py
```

---

## 12. Versioning delle modifiche

Ogni modifica al codice viene registrata con una versione. La fonte di verità è
il file `VERSION`; `rag/__init__.py` e `pyproject.toml` vengono allineati
automaticamente, e `CHANGELOG.md` riceve una voce con data e descrizione.

La convenzione è semver adattato a un progetto locale:

| Tipo | Esempio | Quando usarlo |
|------|---------|---------------|
| `patch` | `1.4.1` → `1.4.2` | correzione di bug o ritocco senza cambi funzionali |
| `minor` | `1.4.0` → `1.5.0` | modifica reale ma non distruttiva: nuovo comando, nuovo parametro, comportamento migliorato. È il caso normale: `1.1`, `1.2`, `1.3`, ... |
| `major` | `1.x` → `2.0.0` | cambia una funzionalità importante o l'architettura, oppure rompe la compatibilità con indici/config esistenti |

Comandi:

```bash
# versione corrente + ultime modifiche
python -m rag version

# modifica normale (minor): 1.5.0 -> 1.6.0
python -m rag version bump --minor -m "nuovo parametro --fast-context"

# correzione (patch): 1.6.0 -> 1.6.1
python -m rag version bump --patch -m "fix crash su EPUB senza copertina"

# cambio importante (major): 1.6.1 -> 2.0.0
python -m rag version bump --major -m "nuovo schema di payload, richiede reindicizzazione"

# storico
python -m rag version log -n 10

# verifica che VERSION, __init__.py, pyproject.toml e CHANGELOG combacino
python -m rag version check

# impostare una versione esplicita (es. dopo un merge)
python -m rag version set --to 2.1.0 -m "allineamento manuale"
```

`bump` aggiorna in un solo passaggio `VERSION`, `rag/__init__.py`,
`pyproject.toml` e `CHANGELOG.md`. Se il messaggio contiene più righe, ogni riga
diventa un punto elenco nel changelog.

`rag version check` esce con codice 1 se trova disallineamenti (per esempio una
`__version__` diversa da `VERSION`, oppure una versione senza voce nel
changelog). Lo stesso controllo è incluso in `rag doctor`, che stampa la
versione e segnala i problemi. Nella shell interattiva è disponibile
`/version`.

Flusso consigliato per ogni modifica:

1. modifica il codice;
2. esegui i test (`smoke_test.py`, `epub_extraction_test.py`,
   `versioning_test.py`);
3. `python -m rag version bump --minor -m "descrizione"` (oppure `--patch` /
   `--major`);
4. `python -m rag version check` prima di distribuire lo zip.
