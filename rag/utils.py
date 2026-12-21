"""Utility condivise: hashing, id deterministici, IO atomico, testi."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator

# Namespace stabile per generare UUID deterministici dai contenuti.
NAMESPACE = uuid.UUID("6f1c2b1e-9a4f-5c7d-8e3a-1b2c3d4e5f60")

_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÀ-ÖØ-Þ«\"'(])")

# Stopword compatte per italiano + inglese (usate da LDA). Volutamente
# conservative: niente termini tecnici, solo parole funzionali.
STOPWORDS = set("""
a ad al alla alle allo agli ai anche ancora avendo avere aveva avevano ben
che chi ci coi col come con contro cosa cui da dal dalla dalle dallo dagli dai
dei del della delle dello degli di dove e ed era erano essere fa fare fatto
fra gli ha hai hanno ho i il in io la le lei lo loro lui ma me mi mia mie mio
miei ne nei nel nella nelle nello negli nell neanche né no noi non o ogni
per però più poco poi prima quando quanto quel quella quelle quelli quello
questa queste questi questo qui se sei senza si sia siamo siete solo sono
sopra sotto su sua sue sui sul sulla sulle sullo sugli suo suoi te ti tra tu
tua tue tuo tuoi tutto tutti un una uno uno vi voi vostra vostre vostro
vostri è così già quindi inoltre infatti invece anche sebbene mentre poiché
the a an and or of to in on for with at by from as is are was were be been
being this that these those it its their his her our your my we you they he
she not no but if then than so such into over under between about which who
whom whose what when where why how all any both each few more most other
some only own same too very can will just should now
""".split())


def _strip_accents(value: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch)
    )


# CountVectorizer usa strip_accents="unicode": allineiamo le stopword.
STOPWORDS = {_strip_accents(w) for w in STOPWORDS}



def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")          # soft hyphen
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_hash(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return _WS_RE.sub(" ", text).strip()


def stable_id(*parts: str) -> str:
    """UUID deterministico (idempotenza degli upsert)."""
    return str(uuid.uuid5(NAMESPACE, "|".join(parts)))


def chunk_id(doc_id: str, index: int, text: str) -> str:
    return stable_id("chunk", doc_id, str(index), sha256_text(normalize_for_hash(text)))


def short_hash(text: str, n: int = 10) -> str:
    return sha256_text(text)[:n]


def atomic_write_json(path: str | os.PathLike, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        return


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    return list(iter_jsonl(path))


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # taglia sull'ultimo spazio per non spezzare parole
    idx = cut.rfind(" ")
    if idx > max_chars * 0.6:
        cut = cut[:idx]
    return cut.rstrip() + " …"


def tokenize(text: str) -> list[str]:
    """Tokenizer leggero per BM25 (multilingua, senza dipendenze)."""
    text = normalize_text(text).lower()
    return [t for t in re.findall(r"[a-zà-öø-ÿ0-9]{2,}", text)]


def batched(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def human_size(num: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} GB"


def configure_hf_offline(enabled: bool = True) -> None:
    """Evita le chiamate di rete a HuggingFace quando i modelli sono in cache.

    Con `HF_HUB_OFFLINE=1` sentence-transformers carica solo dalla cache locale:
    spariscono gli HEAD/GET a huggingface.co a ogni avvio e il caricamento e'
    piu' rapido. Se il modello non e' in cache il caricamento fallisce, quindi
    va attivato solo dopo aver scaricato i modelli almeno una volta.
    """
    if not enabled:
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def strip_thinking(text: str) -> str:
    """Rimuove eventuali blocchi di reasoning di Qwen3."""
    text = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^\s*Thinking Process:.*?(?=\n\S|\Z)", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


# Frasi che tradiscono un ragionamento invece di un'etichetta.
_REASONING_MARKERS = (
    "let's", "let us", "the user", "we need", "i need", "i should", "i will", "i'll",
    "okay", "ok,", "sure,", "here's", "here is", "here are", "based on", "looking at",
    "the request", "the instruction", "the prompt", "the keywords", "these words",
    "topic label", "2-4 word", "two to four", "word label", "step 1", "analysis",
    "the answer", "output:", "label:", "etichetta:", "risposta:", "quindi", "dunque",
    "analizziamo", "dobbiamo", "l'utente", "la richiesta", "parole chiave",
)


def clean_label(text: str, max_words: int = 6, max_chars: int = 60) -> str:
    """Estrae un'etichetta pulita dalla risposta di un LLM.

    Qwen3 (e altri modelli con reasoning) tende a rispondere con preamboli tipo
    "Okay, let's tackle this query. The user wants a 2-4 word label...".
    Questa funzione scarta il ragionamento e tiene solo l'ultima riga plausibile.
    Ritorna "" se non trova nulla di utilizzabile (il chiamante usa un fallback).
    """
    text = strip_thinking(text or "")
    if not text:
        return ""

    def _ok(candidate: str) -> str:
        candidate = candidate.strip().strip("`*_#>").strip()
        candidate = candidate.strip("\"'«»“”").strip()
        candidate = re.sub(r"^\s*[-•*\d]+[\).:\s]+", "", candidate).strip()
        candidate = candidate.strip(" .:;,—-")
        if not candidate or len(candidate) > max_chars:
            return ""
        low = candidate.lower()
        if any(marker in low for marker in _REASONING_MARKERS):
            return ""
        if not (1 <= len(candidate.split()) <= max_words):
            return ""
        # un'etichetta non finisce con due punti e non contiene frasi lunghe
        if candidate.endswith(":") or "." in candidate:
            return ""
        return candidate

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines):
        pieces = [line] + [p for p in line.split(":") if p.strip()][::-1]
        for piece in pieces:
            good = _ok(piece)
            if good:
                return good
    return ""


def clean_context(text: str, max_chars: int = 600) -> str:
    """Ripulisce il contesto generato per un chunk.

    Rimuove blocchi di reasoning e preamboli ("Okay, let's...", "The user
    wants..."). Il modello spesso scrive ragionamento e risposta sulla stessa
    riga, quindi si lavora a livello di frase: si scartano le frasi iniziali che
    contengono marcatori di ragionamento e si tiene il resto.
    """
    text = strip_thinking(text or "")
    if not text:
        return ""
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: List[str] = []
    for sent in sentences:
        low = sent.lower()
        is_reasoning = any(marker in low for marker in _REASONING_MARKERS)
        if is_reasoning and not kept:
            continue  # preambolo iniziale: scarta
        if is_reasoning and kept:
            break  # il modello e' tornato a commentare: stop
        kept.append(sent)
    if not kept:
        # nessuna frase "pulita": prova a togliere il preambolo fino ai due punti
        tail = text.split(":")[-1].strip()
        kept = [tail] if tail else []
    cleaned = " ".join(kept).strip()
    return cleaned[:max_chars].strip()


# Marcatori tipici del ragionamento "narrato" di Qwen3 quando il reasoning non
# viene separato dal contenuto (Ollama vecchio, template senza /no_think).
# `_REASONING_STARTERS` sono gli incipit che tradiscono un commento meta:
# bastano da soli. `_ANSWER_REASONING_MARKERS` servono solo in combinazione
# (>= 2), altrimenti una risposta che parla di "contesto" verrebbe scartata.
_REASONING_STARTERS = (
    "okay", "ok,", "ok ", "let's", "let me", "lets ", "the user", "the question",
    "the context", "the request", "the instruction", "the prompt", "the answer",
    "the response", "i need", "i should", "i will", "i'll", "i have to",
    "i want to", "looking at", "in [", "from [", "so the", "wait", "first,",
    "firstly", "second,", "third,", "hmm", "based on the context", "we need",
    "we have", "checking the", "now,", "next,", "dobbiamo", "l'utente",
    "la domanda", "il contesto", "la richiesta", "analizziamo", "vediamo",
    "controlliamo", "quindi", "dunque", "allora,", "prima,", "poi,",
    "la risposta dovrebbe", "la risposta deve",
)

_ANSWER_REASONING_MARKERS = _REASONING_STARTERS + (
    "2-4 word", "two to four", "word label", "step 1", "analysis", "output:",
    "label:", "etichetta:", "risposta:", "parole chiave", "these words",
    "the keywords", "topic label", "let us", "the user wants",
)


def _is_reasoning_sentence(sentence: str) -> bool:
    """True se la frase e' commento meta e non contenuto della risposta."""
    low = " ".join((sentence or "").lower().split())
    if not low:
        return False
    if any(low.startswith(starter) for starter in _REASONING_STARTERS):
        return True
    hits = sum(1 for marker in _ANSWER_REASONING_MARKERS if marker in low)
    return hits >= 2


def looks_like_reasoning(text: str) -> bool:
    """True se il testo sembra ragionamento e non una risposta."""
    low = " ".join((text or "").lower().split())
    if not low:
        return False
    if any(low.startswith(starter) for starter in _REASONING_STARTERS):
        return True
    hits = sum(1 for marker in _ANSWER_REASONING_MARKERS if marker in low)
    return hits >= 3


def strip_reasoning_prefix(text: str) -> str:
    """Toglie il ragionamento narrato che precede la risposta vera.

    Qwen3, quando il reasoning non e' separato, scrive cose come
    "Okay, let's tackle this question. The user is asking... Looking at [2]..."
    e solo alla fine la risposta. Qui si scartano le righe e le frasi iniziali
    che contengono marcatori di ragionamento, fermandosi al primo contenuto
    utile. Le righe successive (elenchi, paragrafi) restano intatte.
    Se tutto il testo e' ragionamento ritorna "" (il chiamante decide cosa fare).
    """
    text = strip_thinking(text or "")
    if not text.strip():
        return ""
    out: List[str] = []
    started = False
    for line in text.splitlines():
        stripped = line.strip()
        if not started:
            if not stripped:
                continue
            # riga potenzialmente mista: scarta solo le frasi di ragionamento
            kept: List[str] = []
            for sent in re.split(r"(?<=[.!?])\s+", stripped):
                if not kept and _is_reasoning_sentence(sent):
                    continue
                kept.append(sent)
            if not kept:
                continue
            out.append(" ".join(kept))
            started = True
        else:
            out.append(line.rstrip())
    while out and not out[0].strip():
        out.pop(0)
    return "\n".join(out).strip()


def clean_answer(text: str, max_chars: int = 0) -> str:
    """Normalizza la risposta finale di un LLM.

    - rimuove i blocchi ``think``;
    - toglie il preambolo di ragionamento se il modello lo ha scritto;
    - compatta le righe vuote multiple mantenendo la struttura (elenchi,
      paragrafi);
    - opzionalmente tronca a ``max_chars`` (0 = nessun limite).
    """
    raw = strip_thinking(text or "")
    if not raw.strip():
        return ""
    cleaned = strip_reasoning_prefix(raw)
    if not cleaned:
        # tutto ragionamento: il chiamante decide (di solito segnala il problema
        # invece di mostrare il ragionamento all'utente).
        return ""
    out: List[str] = []
    for line in cleaned.splitlines():
        stripped = line.rstrip()
        if not stripped.strip():
            if not out or not out[-1]:
                continue
            out.append("")
            continue
        out.append(stripped)
    while out and not out[-1]:
        out.pop()
    cleaned = "\n".join(out).strip()
    if max_chars and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


# ---------------------------------------------------------------------------
# Riconoscimento e recupero della bozza
# ---------------------------------------------------------------------------
# Qwen3-4B, quando il reasoning non viene separato dal contenuto (Ollama che
# ignora `think: false`, template senza /no_think), usa la risposta come foglio
# di brutta: ragiona, scrive una bozza tra virgolette, la rilegge, ricomincia.
# `clean_answer()` toglie solo il reasoning *in testa*; qui si riconosce il caso
# "bozza intercalata" e si recupera il testo utile.
_DRAFT_MARKERS_STRONG = (
    "let me draft", "let's draft", "let me write", "let's write", "let me compose",
    "i need to write", "i need to create", "i should write", "i'll write", "i will write",
    "let me revise", "let me redo", "let me try", "here's a draft", "here is a draft",
    "draft:", "bozza:", "final version:", "versione finale:",
    "let me count", "check the word count", "word count:",
)
_DRAFT_MARKERS_WEAK = (
    "wait,", "wait ", "hmm,", "actually,", "let me check", "let me see",
    "so, the key points", "the key points from the context", "i'll use",
    "max 250 words", "250 words", "let's see", "okay, so", "now i need",
)

# Parole funzionali inglesi: se dominano in un testo che dovrebbe essere
# italiano, il modello sta ragionando invece di scrivere la risposta.
_EN_STOPWORDS = frozenset((
    "the", "and", "is", "are", "that", "with", "for", "this", "from", "have",
    "not", "but", "they", "you", "was", "were", "which", "what", "when",
    "will", "would", "can", "there", "their", "about", "into", "than", "then",
    "them", "these", "those", "been", "being", "has", "had", "does", "did",
    "its", "of", "to", "on", "at", "by", "as", "or", "if", "so", "we", "should",
    "need", "use", "here", "also", "just", "only", "some", "such",
))


def english_ratio(text: str) -> float:
    """Frazione di parole funzionali inglesi sul totale (0.0 - 1.0)."""
    words = re.findall(r"[a-zA-Z']+", (text or "").lower())
    if len(words) < 8:
        return 0.0
    hits = sum(1 for w in words if w in _EN_STOPWORDS)
    return hits / len(words)


def is_mostly_english(text: str, threshold: float = 0.15) -> bool:
    return english_ratio(text) >= threshold


def looks_like_draft(text: str, language: str = "it") -> bool:
    """True se il testo contiene ragionamento/bozza invece della risposta finale.

    Tre segnali: marcatori forti di bozza ("Let me draft:"), almeno due
    marcatori deboli, oppure testo in inglese quando la lingua attesa non lo e'.
    """
    if not text or not text.strip():
        return False
    low = " ".join(text.lower().split())
    if any(m in low for m in _DRAFT_MARKERS_STRONG):
        return True
    weak = sum(1 for m in _DRAFT_MARKERS_WEAK if m in low)
    if weak >= 2:
        return True
    if language and not language.lower().startswith("en") and is_mostly_english(text):
        return True
    return False


_QUOTED_RE = re.compile(
    r'"([^"]{120,4000})"'                      # "...."
    r"|\u201c([^\u201d]{120,4000})\u201d"      # “....”
    r"|\u00ab([^\u00bb]{120,4000})\u00bb",     # «....»
    re.DOTALL,
)


def extract_final_draft(text: str, min_chars: int = 120) -> str:
    """Estrae la bozza piu' lunga racchiusa tra virgolette.

    Qwen3 tende a scrivere la risposta vera tra virgolette, circondata da
    commenti. Se non ci sono virgolette, prova con un'etichetta esplicita
    ("Bozza:", "Draft:", "Versione finale:") e prende cio' che segue.
    Ritorna "" se non trova nulla di plausibile.
    """
    if not text:
        return ""
    best = ""
    for m in _QUOTED_RE.finditer(text):
        candidate = next((g for g in m.groups() if g), "") or ""
        candidate = candidate.strip()
        if len(candidate) >= min_chars and len(candidate) > len(best):
            best = candidate
    if best:
        return best

    lines = text.splitlines()
    for i, line in enumerate(lines):
        low = line.strip().lower()
        for marker in ("bozza:", "draft:", "versione finale:", "final version:"):
            if low.startswith(marker):
                tail = line.strip()[len(marker):].strip()
                rest = "\n".join(lines[i + 1:]).strip()
                candidate = (tail + "\n" + rest).strip() if tail else rest
                if len(candidate) >= min_chars:
                    return candidate
    return ""
