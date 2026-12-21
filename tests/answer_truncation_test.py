"""Test del troncamento delle risposte e della continuazione automatica.

Simula un server Ollama con `http.server` e verifica che:
- `done_reason: length` venga riconosciuto come troncamento;
- `chat_with_continuation` richieda la prosecuzione e unisca i pezzi;
- una risposta completa non venga toccata;
- il ragionamento narrato di Qwen3 venga rimosso da `clean_answer`;
- `/no_think` sia aggiunto solo ai modelli Qwen3.

Esegui con:  python tests/answer_truncation_test.py
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import Config  # noqa: E402
from rag.llm import LLM  # noqa: E402
from rag.utils import clean_answer, looks_like_reasoning, strip_reasoning_prefix  # noqa: E402

PASS = 0
FAIL = 0

# risposte che il finto server restituisce in sequenza
SCRIPT: list[dict] = []
CALLS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silenzia il log
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        CALLS.append(body)
        item = SCRIPT.pop(0) if SCRIPT else {"content": "stop", "done_reason": "stop"}
        payload = {
            "model": body.get("model"),
            "message": {"role": "assistant", "content": item["content"]},
            "done": True,
            "done_reason": item.get("done_reason", "stop"),
            "eval_count": item.get("eval_count", 100),
        }
        if item.get("thinking"):
            payload["message"]["thinking"] = item["thinking"]
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def make_llm(port: int, model: str = "qwen3:4b") -> LLM:
    cfg = Config(
        {
            "llm": {
                "provider": "ollama",
                "base_url": f"http://127.0.0.1:{port}",
                "model": model,
                "max_tokens": 64,
                "timeout": 10,
                "retries": 0,
                "think": False,
                "disable_thinking_in_prompt": True,
            }
        }
    )
    return LLM(cfg)


def main() -> int:
    print("== troncamento risposte ==")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        # 1. risposta completa: nessuna continuazione
        SCRIPT.clear(); CALLS.clear()
        SCRIPT.append({"content": "Risposta completa. [1]", "done_reason": "stop"})
        llm = make_llm(port)
        out = llm.chat_with_continuation([{"role": "user", "content": "domanda"}], max_tokens=64)
        check("risposta completa invariata", out == "Risposta completa. [1]", out)
        check("nessun troncamento segnalato", llm.last_truncated is False)
        check("una sola chiamata", len(CALLS) == 1, str(len(CALLS)))

        # 2. risposta troncata: continuazione automatica
        SCRIPT.clear(); CALLS.clear()
        SCRIPT.append({"content": "Yama: astensione dalla", "done_reason": "length", "eval_count": 64})
        SCRIPT.append({"content": "violenza, dalla falsita'. [2]", "done_reason": "stop"})
        llm = make_llm(port)
        out = llm.chat_with_continuation([{"role": "user", "content": "domanda"}], max_tokens=64)
        check("troncamento rilevato", llm.last_meta.get("continuations") == 1, str(llm.last_meta))
        check("testo unito", out == "Yama: astensione dalla violenza, dalla falsita'. [2]", out)
        check("due chiamate", len(CALLS) == 2, str(len(CALLS)))
        check(
            "la continuazione rimanda la risposta parziale",
            CALLS[1]["messages"][-2] == {"role": "assistant", "content": "Yama: astensione dalla"},
            str(CALLS[1]["messages"]),
        )

        # 3. limite di continuazioni rispettato
        SCRIPT.clear(); CALLS.clear()
        for _ in range(3):
            SCRIPT.append({"content": "parte", "done_reason": "length"})
        llm = make_llm(port)
        out = llm.chat_with_continuation(
            [{"role": "user", "content": "d"}], max_tokens=64, max_continuations=2
        )
        check("max_continuations rispettato", len(CALLS) == 3, str(len(CALLS)))
        check("troncamento residuo segnalato", llm.last_truncated is True)
        check("testo accumulato", out.count("parte") == 3, out)

        # 4. reasoning dentro content: nessuna risposta utile
        SCRIPT.clear(); CALLS.clear()
        SCRIPT.append({"content": "Okay, let's think. The user asks X. I need to check [1].",
                       "done_reason": "length"})
        SCRIPT.append({"content": "", "done_reason": "stop"})
        llm = make_llm(port)
        try:
            out = llm.chat_with_continuation([{"role": "user", "content": "d"}], max_tokens=64)
            cleaned = clean_answer(out)
            check("solo ragionamento riconosciuto", cleaned == "" or looks_like_reasoning(cleaned), repr(cleaned))
        except Exception as exc:  # noqa: BLE001
            check("solo ragionamento riconosciuto", "vuota" in str(exc), str(exc))

        # 5. /no_think solo su Qwen3
        SCRIPT.clear(); CALLS.clear()
        SCRIPT.append({"content": "ok", "done_reason": "stop"})
        llm = make_llm(port, "qwen3:4b")
        llm.chat([{"role": "user", "content": "ciao"}])
        check("/no_think aggiunto a qwen3", "/no_think" in CALLS[0]["messages"][-1]["content"],
              CALLS[0]["messages"][-1]["content"])

        SCRIPT.clear(); CALLS.clear()
        SCRIPT.append({"content": "ok", "done_reason": "stop"})
        llm = make_llm(port, "llama3:8b")
        llm.chat([{"role": "user", "content": "ciao"}])
        check("nessun /no_think su altri modelli", "/no_think" not in CALLS[0]["messages"][-1]["content"])

        # 6. pulizia del ragionamento narrato
        reasoning = (
            "Okay, let's tackle this question. The user is asking for the principles of Yoga. "
            "I need to check the context. Looking at [2]: it mentions Yama. So the answer is clear."
        )
        check("strip_reasoning_prefix svuota il puro ragionamento", strip_reasoning_prefix(reasoning) == "")
        mixed = (
            "Okay, let's check the context. The user wants a list. "
            "I principi sono otto: Yama, Niyama, Asana, Pranayama, Pratyahara, Dharana, Dhyana, Samadhi [4]."
        )
        cleaned = strip_reasoning_prefix(mixed)
        check("strip_reasoning_prefix tiene la risposta", cleaned.startswith("I principi sono otto"), cleaned)
        check(
            "clean_answer compatta le righe vuote",
            clean_answer("a\n\n\n\nb") == "a\n\nb",
            repr(clean_answer("a\n\n\n\nb")),
        )
        check(
            "clean_answer conserva gli elenchi",
            clean_answer("Okay, let's check.\n\n1. Yama\n2. Niyama") == "1. Yama\n2. Niyama",
            repr(clean_answer("Okay, let's check.\n\n1. Yama\n2. Niyama")),
        )
        check("clean_answer vuoto su vuoto", clean_answer("") == "")
    finally:
        server.shutdown()

    print(f"\n{PASS} passati, {FAIL} falliti")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
