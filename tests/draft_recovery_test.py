"""Test: recupero della risposta finale quando il modello scrive ragionamento.

Riproduce il caso reale di Qwen3-4B su Ollama 0.9.x: `think: false` viene
accettato e ignorato, il ragionamento finisce in `content`, la risposta vera
resta tra virgolette in mezzo ai commenti ("Let me draft: ... Wait, check word
count").

Esegui: python tests/draft_recovery_test.py
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.utils import (  # noqa: E402
    clean_answer,
    english_ratio,
    extract_final_draft,
    is_mostly_english,
    looks_like_draft,
)

CHECKS = []


def check(cond, msg):
    CHECKS.append((bool(cond), msg))
    print(("  OK   " if cond else "  FAIL ") + msg)


# Il testo del log dell'utente (ridotto ma con la stessa struttura).
REASONING_PLUS_DRAFT = """It's about avoiding violence, lies, theft, lust. Niyama is also a
psychological hygiene norm. Wait, [1] says Yama is a psychological hygiene norm.

So, the key points from the context:

- Yama: astensione dalla violenza, falsita, furto, lussuria, avidita
- Niyama: purezza, accettazione, frugalita, introspezione, dedizione alla divinita

I need to write a Facebook post in Italian, max 250 words. Let me draft:

"Yama e Niyama sono i fondamenti psicologici dello Yoga, non solo norme etiche.
Yama rappresenta l'astensione dalla violenza, dalla falsita, dal furto, dalla
lussuria e dall'avidita, ed e essenziale per ridurre la tensione mentale.
Niyama include purezza, accettazione, frugalita, introspezione e dedizione alla
divinita, e mira a sciogliere i conflitti interni. Insieme sono igiene mentale."

Wait, check word count. Let me count the words in Italian. The user wants max
250 words, so I need to verify."""

CLEAN_ANSWER = (
    "Yama e Niyama sono i fondamenti psicologici dello Yoga, non solo norme "
    "etiche. Yama rappresenta l'astensione dalla violenza, dalla falsita, dal "
    "furto, dalla lussuria e dall'avidita, ed e essenziale per ridurre la "
    "tensione mentale. Niyama include purezza, accettazione, frugalita, "
    "introspezione e dedizione alla divinita, e mira a sciogliere i conflitti "
    "interni. Insieme sono igiene mentale."
)


print("\n[1] riconoscimento della bozza")
check(looks_like_draft(REASONING_PLUS_DRAFT), "reasoning+bozza riconosciuto come draft")
check(not looks_like_draft(CLEAN_ANSWER), "risposta pulita NON riconosciuta come draft")
check(not looks_like_draft(""), "stringa vuota non e' un draft")
check(looks_like_draft("Bozza: ecco il testo che segue", "it"), "marcatore 'Bozza:' riconosciuto")
check(looks_like_draft("I need to write a post about this topic, let me draft it", "it"),
      "due marcatori deboli riconosciuti")

print("\n[2] lingua")
check(is_mostly_english("The user wants a post and I need to write it for them"), "inglese rilevato")
check(not is_mostly_english(CLEAN_ANSWER), "italiano non scambiato per inglese")
check(english_ratio("ciao") == 0.0, "testo troppo corto -> 0.0")
check(not looks_like_draft(CLEAN_ANSWER, "en"), "con language=en il testo italiano non e' draft")

print("\n[3] estrazione della bozza tra virgolette")
draft = extract_final_draft(REASONING_PLUS_DRAFT)
check(draft.startswith("Yama e Niyama"), "la bozza inizia con il testo utile")
check("Let me draft" not in draft, "la bozza non contiene il commento 'Let me draft'")
check("check word count" not in draft, "la bozza non contiene 'check word count'")
check(len(draft) > 200, f"bozza abbastanza lunga ({len(draft)} caratteri)")
check(extract_final_draft("nessuna virgoletta qui") == "", "senza virgolette -> stringa vuota")
check(extract_final_draft('"corto"') == "", "virgolette troppo corte -> scartate")
check(extract_final_draft("Bozza: " + CLEAN_ANSWER).startswith("Yama"),
      "fallback con etichetta 'Bozza:'")
check(extract_final_draft("\u00ab" + CLEAN_ANSWER + "\u00bb").startswith("Yama"),
      "virgolette caporali supportate")

print("\n[4] clean_answer non rovina la bozza recuperata")
out = clean_answer(draft)
check(out.startswith("Yama"), "clean_answer mantiene l'inizio")
check("Let me" not in out, "clean_answer non reintroduce ragionamento")
check("\n\n\n" not in out, "righe vuote compattate")

print("\n[5] integrazione con un fake Ollama (generazione + finalizzazione)")


class Handler(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):  # silenzia il log del server
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        Handler.calls.append(body)
        msgs = body.get("messages") or []
        is_finalize = any("VERSIONE FINALE" in (m.get("content") or "") for m in msgs)
        content = CLEAN_ANSWER if is_finalize else REASONING_PLUS_DRAFT
        payload = {
            "model": body.get("model"),
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": "stop",
            "eval_count": 1200,
        }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


srv = HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]

from rag.config import load_config  # noqa: E402
from rag.llm import LLM  # noqa: E402
from rag.query import Retriever  # noqa: E402

cfg = load_config("config.yaml")
cfg["llm"]["provider"] = "ollama"
cfg["llm"]["base_url"] = f"http://127.0.0.1:{port}"
cfg["llm"]["model"] = "qwen3:4b"
cfg["llm"]["retries"] = 0
cfg["answer"]["finalize"] = True
cfg["llm"]["think"] = False

llm = LLM(cfg)
check(Handler.calls == [], "nessuna chiamata prima della generazione")

# 1) chat diretta: il fake restituisce reasoning+bozza
out = llm.chat([{"role": "user", "content": "x"}])
check(looks_like_draft(out), "il fake riproduce il problema reale")
check(len(Handler.calls) == 1, "una sola chiamata HTTP")

# 2) _finalize riscrive la versione finale
retriever = Retriever.__new__(Retriever)  # senza caricare embedder/reranker
retriever.cfg = cfg
retriever.llm = llm
retriever.finalize = True
final = retriever._finalize(REASONING_PLUS_DRAFT, "it", 1200)
check(final == CLEAN_ANSWER, "la finalizzazione restituisce solo il testo finale")
check(len(Handler.calls) == 2, "seconda chiamata effettuata")
check("VERSIONE FINALE" in (Handler.calls[-1]["messages"][-1]["content"]),
      "il prompt di finalizzazione chiede la versione finale")
check(Handler.calls[-1]["options"]["num_predict"] == 1200, "budget rispettato")

# 3) se la finalizzazione fallisce, si tiene la bozza estratta
class Broken(LLM):
    def chat(self, *a, **k):
        from rag.llm import LLMError

        raise LLMError("boom")


broken = Retriever.__new__(Retriever)
broken.cfg = cfg
broken.llm = Broken(cfg)
broken.finalize = True
check(broken._finalize("testo", "it", 100) == "", "finalizzazione fallita -> stringa vuota")

srv.shutdown()

print("\n[5b] prefill dell'assistente e stop delle continuazioni")


class PrefillHandler(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        PrefillHandler.calls.append(body)
        msgs = body.get("messages") or []
        has_prefill = bool(msgs) and msgs[-1].get("role") == "assistant"
        if has_prefill:
            content = "Ecco il testo: " + CLEAN_ANSWER
            done_reason = "stop"
        else:
            content = REASONING_PLUS_DRAFT
            done_reason = "length"
        payload = {
            "model": body.get("model"),
            "message": {"role": "assistant", "content": content},
            "done": True,
            "done_reason": done_reason,
            "eval_count": 1200,
        }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


psrv = HTTPServer(("127.0.0.1", 0), PrefillHandler)
threading.Thread(target=psrv.serve_forever, daemon=True).start()
pcfg = load_config("config.yaml")
pcfg["llm"]["provider"] = "ollama"
pcfg["llm"]["base_url"] = f"http://127.0.0.1:{psrv.server_address[1]}"
pcfg["llm"]["model"] = "qwen3:4b"
pcfg["llm"]["retries"] = 0
pcfg["answer"]["prefill"] = True
pcfg["answer"]["finalize"] = True
pcfg["answer"]["max_continuations"] = 2
pcfg["llm"]["think"] = False

pr = Retriever.__new__(Retriever)
pr.cfg = pcfg
pr.llm = LLM(pcfg)
pr.prefill = True
pr.finalize = True
pr.last_answer_meta = {}

gen = pr._generate("cosa sono Yama e Niyama?", [{"citation": "BGE [1]", "payload": {},
                                                 "retrieval_text": "Yama e Niyama sono..."}])
check(PrefillHandler.calls and PrefillHandler.calls[0]["messages"][-1]["role"] == "assistant",
      "il prefill aggiunge un turno assistant in coda")
check(gen == CLEAN_ANSWER, "il seed del prefill non compare nella risposta")
check("Ecco il testo" not in gen, "l'etichetta del prefill viene rimossa")
check(len(PrefillHandler.calls) == 1, "nessuna continuazione quando la risposta e' completa")

# senza prefill il fake produce ragionamento troncato: abort_if deve fermare
# le continuazioni invece di bruciare altri 1200 token
PrefillHandler.calls.clear()
pr.prefill = False
pr.finalize = False
gen2 = pr._generate("x", [{"citation": "BGE [1]", "payload": {}, "retrieval_text": "y"}])
check(len(PrefillHandler.calls) == 1,
      f"abort_if ferma le continuazioni su testo gia' ragionamento (chiamate={len(PrefillHandler.calls)})")
check(pr.last_answer_meta.get("continuations") == 0, "nessuna continuazione registrata")
check("Yama e Niyama" in gen2, "la bozza viene comunque recuperata")

# _strip_prefill gestisce sia il testo completo sia la sola continuazione
check(Retriever._strip_prefill("Ecco il testo: abc", "Ecco il testo:") == "abc",
      "seed con etichetta rimosso")
check(Retriever._strip_prefill("ecco il testo: abc", "Ecco il testo:") == "abc",
      "confronto case-insensitive")
check(Retriever._strip_prefill("abc", "Ecco il testo:") == "abc",
      "senza seed il testo resta intatto")

psrv.shutdown()

print("\n[6] struttura del prompt")
import inspect  # noqa: E402

src = inspect.getsource(Retriever._generate)
check('"role": "system"' in src, "presente un messaggio system")
check('"role": "user"' in src, "presente il messaggio user")
check("looks_like_draft" in src, "_generate usa looks_like_draft")
check("extract_final_draft" in src, "_generate usa extract_final_draft")
check("finalized" in src, "lo stato di finalizzazione viene tracciato")
check("_prefill_seed" in src, "_generate usa il prefill dell'assistente")
check("abort_if" in src, "_generate interrompe le continuazioni su bozza")
check("_strip_prefill" in src, "_generate rimuove il seed dalla risposta")


print("\n[7] sonda thinking_probe: tre esiti distinti")


class ProbeHandler(BaseHTTPRequestHandler):
    """Fake Ollama con `values` e comportamento configurabili."""

    values = [True, False]
    off_content = "4"                 # cosa risponde con think: false
    on_thinking = ""                  # thinking con think: true
    on_content = "4"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path.endswith("/api/show"):
            out = {"thinking": {"values": ProbeHandler.values, "default": True}}
        elif body.get("think") is False:
            out = {"message": {"content": ProbeHandler.off_content}, "done": True,
                   "done_reason": "stop"}
        else:
            out = {"message": {"content": ProbeHandler.on_content,
                               "thinking": ProbeHandler.on_thinking},
                   "done": True, "done_reason": "stop"}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


psrv = HTTPServer(("127.0.0.1", 0), ProbeHandler)
threading.Thread(target=psrv.serve_forever, daemon=True).start()
pcfg = load_config("config.yaml")
pcfg["llm"]["provider"] = "ollama"
pcfg["llm"]["base_url"] = f"http://127.0.0.1:{psrv.server_address[1]}"
pcfg["llm"]["model"] = "qwen3:4b"

# A) il modello permette di spegnere il reasoning
ProbeHandler.values = [True, False]
ProbeHandler.off_content = "4"
probe = LLM(pcfg).thinking_probe()
check(probe["honored"] is True, "think:false onorato -> honored=True")
check(probe["verdict"] == "disattivabile", "verdetto: disattivabile")
check(probe["supported"] is True, "il modello dichiara supporto al reasoning")
check(probe.get("default") is True, "default del reasoning letto da /api/show")

# B) values=[true]: non disattivabile, ma separabile con think:true
ProbeHandler.values = [True]
ProbeHandler.off_content = "Okay, the user is asking for 4. Let me think about it."
ProbeHandler.on_thinking = "The user wants a number. It is 4."
ProbeHandler.on_content = "4"
probe2 = LLM(pcfg).thinking_probe()
check(probe2["honored"] is False, "think:false sporca content -> honored=False")
check(probe2["verdict"] == "non_disattivabile", "verdetto: non_disattivabile")
check(probe2["values"] == [True], "values=[true] riportato")
check("Let me think" in (probe2.get("sample") or ""), "il campione mostra il ragionamento")

# C) ne' disattivabile ne' separabile: server che ignora il parametro
ProbeHandler.on_thinking = ""
ProbeHandler.on_content = "Okay, the user is asking for 4. Let me think about it."
probe3 = LLM(pcfg).thinking_probe()
check(probe3["verdict"] == "ignorato", "verdetto: ignorato")

# D) provider non-Ollama: nessuna sonda di rete
pcfg["llm"]["provider"] = "stub"
check(LLM(pcfg).thinking_probe()["honored"] is True, "provider stub -> honored=True senza rete")
psrv.shutdown()

print("\n[8] llm.think: auto segue i metadati del modello")


class ShowHandler(BaseHTTPRequestHandler):
    values = [True]

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        ShowHandler.last = body
        out = {"thinking": {"values": ShowHandler.values, "default": True}}
        if not self.path.endswith("/api/show"):
            out = {"message": {"content": "ok", "thinking": ""}, "done": True,
                   "done_reason": "stop"}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


ssrv = HTTPServer(("127.0.0.1", 0), ShowHandler)
threading.Thread(target=ssrv.serve_forever, daemon=True).start()
acfg = load_config("config.yaml")
acfg["llm"]["provider"] = "ollama"
acfg["llm"]["base_url"] = f"http://127.0.0.1:{ssrv.server_address[1]}"
acfg["llm"]["model"] = "qwen3:4b"
acfg["llm"]["think"] = "auto"

# modello non disattivabile: auto deve inviare think=true, non false
ShowHandler.values = [True]
llm_auto = LLM(acfg)
llm_auto.chat([{"role": "user", "content": "x"}])
check(ShowHandler.last.get("think") is True, "values=[true] -> auto invia think=true")
check("/no_think" not in (ShowHandler.last["messages"][-1]["content"] or ""),
      "con think=true non si aggiunge /no_think (sarebbe contraddittorio)")

# modello disattivabile: auto deve inviare think=false e /no_think
ShowHandler.values = [True, False]
llm_auto2 = LLM(acfg)
llm_auto2.chat([{"role": "user", "content": "x"}])
check(ShowHandler.last.get("think") is False, "values=[true,false] -> auto invia think=false")
check("/no_think" in (ShowHandler.last["messages"][-1]["content"] or ""),
      "con think=false si aggiunge /no_think")

# scelta esplicita: nessuna interrogazione a /api/show
acfg["llm"]["think"] = True
llm_fixed = LLM(acfg)
check(llm_fixed._resolve_think() is True, "think: true esplicito non interroga il server")
acfg["llm"]["think"] = False
check(LLM(acfg)._resolve_think() is False, "think: false esplicito resta false")
ssrv.shutdown()

ok = sum(1 for c, _ in CHECKS if c)
total = len(CHECKS)
print(f"\n{ok}/{total} controlli superati")
sys.exit(0 if ok == total else 1)
