"""Test del budget di token: num_predict vs max_tokens.

Verifica la precedenza:
    argomento della chiamata  >  llm.num_predict  >  llm.max_tokens
e che `answer.max_tokens: null` lasci decidere a `llm.num_predict`.

Esegui con:  python tests/num_predict_test.py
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

PASS = 0
FAIL = 0
CALLS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        CALLS.append(json.loads(self.rfile.read(length) or b"{}"))
        raw = json.dumps(
            {
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
                "done_reason": "stop",
                "eval_count": 5,
            }
        ).encode()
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


def make_llm(port: int, llm_cfg: dict) -> LLM:
    base = {
        "provider": "ollama",
        "base_url": f"http://127.0.0.1:{port}",
        "model": "qwen3:4b",
        "timeout": 10,
        "retries": 0,
    }
    base.update(llm_cfg)
    return LLM(Config({"llm": base}))


def sent_num_predict() -> int:
    return CALLS[-1]["options"]["num_predict"]


def main() -> int:
    print("== num_predict ==")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # 1. solo max_tokens (alias storico)
        CALLS.clear()
        llm = make_llm(port, {"max_tokens": 512})
        llm.chat([{"role": "user", "content": "x"}])
        check("max_tokens usato se num_predict assente", sent_num_predict() == 512, str(sent_num_predict()))
        check("num_predict risolto a 512", llm._resolve_num_predict(None) == 512)

        # 2. num_predict vince su max_tokens
        CALLS.clear()
        llm = make_llm(port, {"max_tokens": 512, "num_predict": 2048})
        llm.chat([{"role": "user", "content": "x"}])
        check("num_predict vince su max_tokens", sent_num_predict() == 2048, str(sent_num_predict()))

        # 3. argomento esplicito vince su tutto
        CALLS.clear()
        llm = make_llm(port, {"max_tokens": 512, "num_predict": 2048})
        llm.chat([{"role": "user", "content": "x"}], max_tokens=900)
        check("argomento esplicito vince", sent_num_predict() == 900, str(sent_num_predict()))

        # 4. num_predict null -> si usa max_tokens
        CALLS.clear()
        llm = make_llm(port, {"max_tokens": 640, "num_predict": None})
        llm.chat([{"role": "user", "content": "x"}])
        check("num_predict null ricade su max_tokens", sent_num_predict() == 640, str(sent_num_predict()))

        # 5. num_predict vuoto (stringa) trattato come assente
        llm = make_llm(port, {"max_tokens": 700, "num_predict": ""})
        check("num_predict vuoto ignorato", llm._resolve_num_predict(None) == 700)

        # 6. il budget effettivo finisce in last_meta
        CALLS.clear()
        llm = make_llm(port, {"max_tokens": 512, "num_predict": 1500})
        llm.chat([{"role": "user", "content": "x"}])
        check("num_predict in last_meta", llm.last_meta.get("num_predict") == 1500, str(llm.last_meta))

        # 7. answer.max_tokens: null -> il retriever non forza nulla
        cfg = Config({"answer": {"max_tokens": None}})
        raw_budget = cfg.get_path("answer.max_tokens", 1200)
        resolved = int(raw_budget) if raw_budget not in (None, "") else None
        check("answer.max_tokens null -> None", resolved is None, str(resolved))

        cfg = Config({"answer": {"max_tokens": 1200}})
        raw_budget = cfg.get_path("answer.max_tokens", 1200)
        check("answer.max_tokens numerico risolto", int(raw_budget) == 1200)
    finally:
        server.shutdown()

    print(f"\n{PASS} passati, {FAIL} falliti")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
