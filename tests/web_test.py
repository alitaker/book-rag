"""Test dell'interfaccia web con un Retriever finto (nessun modello caricato).

Verifica: file statici, /api/status, /api/ask, validazione input, path
traversal, stato "in caricamento", errori di inizializzazione, HTTPS con
certificato autofirmato, porta configurabile e parametri passati al Retriever.
"""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import Config  # noqa: E402
from rag.web.server import RagService, ensure_self_signed, make_server  # noqa: E402

CHECKS = 0
FAILS: list[str] = []


def check(label: str, cond: bool) -> None:
    global CHECKS
    CHECKS += 1
    print(f"  {'ok  ' if cond else 'FAIL'} {label}")
    if not cond:
        FAILS.append(label)


class FakeRetriever:
    def __init__(self, cfg):
        self.calls = []

    def answer(self, question, **kw):
        self.calls.append((question, kw))
        if question == "esplodi":
            raise RuntimeError("boom")
        return {
            "answer": f"Risposta a: {question}",
            "citations": [
                {"n": 1, "citation": "«La psicologia dello Yoga», Giacobbe", "score": 0.6581,
                 "kind": "source", "doc_title": "La psicologia dello Yoga"},
                {"n": 2, "citation": "Conoscenza: Yama", "score": 0.55, "kind": "derived",
                 "doc_title": "Conoscenza: Yama"},
            ],
            "meta": {"query_topics": [3], "topic_labels": {"3": "yoga, etica"},
                     "answer": {"truncated": question == "tronca", "done_reason": "length",
                                "continuations": 2}},
        }


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start(service, port, **kw):
    httpd = make_server(service, "127.0.0.1", port, **kw)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def req(conn_factory, method, path, body=None, raw=None):
    conn = conn_factory()
    headers = {}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if raw is not None:
        data = raw
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    return r.status, dict(r.getheaders()), payload


CFG = Config({"llm": {"model": "qwen3:4b-instruct"}, "retrieval": {"final_k": 8}})


def main() -> int:
    # ------------------------------------------------------------ HTTP
    print("[1] HTTP su porta scelta")
    svc = RagService(CFG, factory=FakeRetriever)
    svc.load()
    port = free_port()
    httpd = start(svc, port, save_answers=False)
    H = lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=5)  # noqa: E731

    st, hd, body = req(H, "GET", "/")
    check("GET / -> 200", st == 200)
    check("index.html contiene Alpine", b"alpine.min.js" in body and b"x-data" in body)
    check("content-type html utf-8", hd.get("Content-Type", "").startswith("text/html"))
    check("CSP presente", "default-src 'none'" in hd.get("Content-Security-Policy", ""))
    for f in ("app.js", "style.css", "alpine.min.js"):
        st, _, b = req(H, "GET", "/" + f)
        check(f"GET /{f} -> 200 non vuoto", st == 200 and len(b) > 100)

    st, _, body = req(H, "GET", "/api/status")
    s = json.loads(body)
    check("status ready", st == 200 and s["ready"] is True and s["error"] is None)
    check("status espone modello e versione", s["model"] == "qwen3:4b-instruct" and s["version"])
    check("status espone default k", s["defaults"]["k"] == 8)

    print("[2] /api/ask")
    st, _, body = req(H, "POST", "/api/ask", {"question": "Cos'e' Yama?", "k": 5,
                                               "use_topics": False, "use_rerank": True,
                                               "include_derived": False})
    d = json.loads(body)
    check("ask -> 200", st == 200)
    check("risposta restituita", d["answer"] == "Risposta a: Cos'e' Yama?")
    check("2 citazioni con score float", len(d["citations"]) == 2 and d["citations"][0]["score"] == 0.6581)
    check("kind derivata propagato", d["citations"][1]["kind"] == "derived")
    check("topic con etichetta", d["topics"] == ["3 yoga, etica"])
    check("nessun warning", d["warnings"] == [])
    q, kw = svc.retriever.calls[-1]
    check("k passato", kw["k"] == 5)
    check("use_topics=False passato", kw["use_topics"] is False)
    check("include_derived=False passato", kw["include_derived"] is False)
    check("save=False (nessuno storico)", kw["save"] is False)
    check("promote mai dal web", kw["promote"] is False)

    req(H, "POST", "/api/ask", {"question": "x", "k": 999})
    check("k limitato a 30", svc.retriever.calls[-1][1]["k"] == 30)
    req(H, "POST", "/api/ask", {"question": "x"})
    check("flag assenti -> None (default config)", svc.retriever.calls[-1][1]["use_topics"] is None)

    st, _, body = req(H, "POST", "/api/ask", {"question": "tronca"})
    check("warning troncamento", st == 200 and "troncata" in json.loads(body)["warnings"][0])

    print("[3] errori e sicurezza")
    st, _, body = req(H, "POST", "/api/ask", {"question": "   "})
    check("domanda vuota -> 400", st == 400 and "vuota" in json.loads(body)["error"])
    st, _, _ = req(H, "POST", "/api/ask", {"question": "a" * 9000})
    check("domanda troppo lunga -> 400", st == 400)
    st, _, _ = req(H, "POST", "/api/ask", raw=b"{non json")
    check("JSON non valido -> 400", st == 400)
    st, _, _ = req(H, "POST", "/api/ask", {"question": "x", "k": "abc"})
    check("k non intero -> 400", st == 400)
    st, _, body = req(H, "POST", "/api/ask", {"question": "esplodi"})
    check("eccezione -> 500 con messaggio", st == 500 and "boom" in json.loads(body)["error"])
    st, _, _ = req(H, "GET", "/../../config.yaml")
    check("path traversal -> 404", st == 404)
    st, _, _ = req(H, "GET", "/%2e%2e/server.py")
    check("path traversal codificato -> 404", st == 404)
    st, _, _ = req(H, "GET", "/api/nulla")
    check("endpoint sconosciuto -> 404", st == 404)
    st, _, _ = req(H, "POST", "/altro", {"question": "x"})
    check("POST fuori da /api/ask -> 404", st == 404)
    httpd.shutdown()
    httpd.server_close()

    print("[4] modelli in caricamento / inizializzazione fallita")
    gate = threading.Event()

    def slow(cfg):
        gate.wait(5)
        return FakeRetriever(cfg)

    svc2 = RagService(CFG, factory=slow)
    svc2.load_in_background()
    port2 = free_port()
    httpd2 = start(svc2, port2)
    H2 = lambda: http.client.HTTPConnection("127.0.0.1", port2, timeout=5)  # noqa: E731
    _, _, body = req(H2, "GET", "/api/status")
    s = json.loads(body)
    check("status loading prima del caricamento", s["loading"] is True and s["ready"] is False)
    st, _, _ = req(H2, "POST", "/api/ask", {"question": "x"})
    check("ask durante caricamento -> 503", st == 503)
    gate.set()
    for _ in range(50):
        if svc2.ready:
            break
        time.sleep(0.05)
    st, _, _ = req(H2, "POST", "/api/ask", {"question": "x"})
    check("ask dopo caricamento -> 200", st == 200)
    httpd2.shutdown()
    httpd2.server_close()

    def broken(cfg):
        raise RuntimeError("Qdrant non raggiungibile")

    svc3 = RagService(CFG, factory=broken)
    svc3.load()
    port3 = free_port()
    httpd3 = start(svc3, port3)
    H3 = lambda: http.client.HTTPConnection("127.0.0.1", port3, timeout=5)  # noqa: E731
    _, _, body = req(H3, "GET", "/api/status")
    check("status riporta l'errore", "Qdrant non raggiungibile" in (json.loads(body)["error"] or ""))
    st, _, _ = req(H3, "POST", "/api/ask", {"question": "x"})
    check("ask con init fallita -> 503", st == 503)
    httpd3.shutdown()
    httpd3.server_close()

    print("[5] HTTPS con certificato autofirmato")
    with tempfile.TemporaryDirectory() as tmp:
        cert, key = ensure_self_signed(Path(tmp) / "web", "127.0.0.1")
        check("cert e key generati", cert.is_file() and key.is_file())
        check("chiave con permessi 600", (key.stat().st_mode & 0o777) == 0o600)
        cert2, _ = ensure_self_signed(Path(tmp) / "web", "127.0.0.1")
        check("certificato riusato, non rigenerato", cert2 == cert)

        svc4 = RagService(CFG, factory=FakeRetriever)
        svc4.load()
        port4 = free_port()
        httpd4 = start(svc4, port4, certfile=str(cert), keyfile=str(key))
        ctx = ssl.create_default_context(cafile=str(cert))
        HS = lambda: http.client.HTTPSConnection("127.0.0.1", port4, timeout=5, context=ctx)  # noqa: E731
        st, _, body = req(HS, "GET", "/api/status")
        check("HTTPS status -> 200 (cert verificato su 127.0.0.1)", st == 200 and json.loads(body)["ready"])
        st, _, body = req(HS, "POST", "/api/ask", {"question": "via TLS"})
        check("HTTPS ask -> 200", st == 200 and json.loads(body)["answer"] == "Risposta a: via TLS")
        try:
            req(H := (lambda: http.client.HTTPConnection("127.0.0.1", port4, timeout=3)), "GET", "/api/status")
            plain_ok = True
        except Exception:  # noqa: BLE001
            plain_ok = False
        check("HTTP in chiaro rifiutato sulla porta HTTPS", not plain_ok)

        # un client che apre la connessione e resta muto non deve bloccare gli altri
        idle = socket.create_connection(("127.0.0.1", port4), timeout=5)
        t0 = time.time()
        st, _, _ = req(HS, "GET", "/api/status")
        check("client TLS inattivo non blocca le altre richieste", st == 200 and time.time() - t0 < 2)
        idle.close()
        httpd4.shutdown()
        httpd4.server_close()

    print("[6] nessuna risorsa esterna (tutto offline)")
    import re
    static = Path(__file__).resolve().parents[1] / "rag" / "web" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    srcs = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)""", html, flags=re.I)
    check("index.html: src/href solo relativi", bool(srcs) and all(
        not re.match(r"^(?:[a-z]+:)?//", u, flags=re.I) and not u.lower().startswith("data:") for u in srcs))
    check("index.html: nessun http(s):// nel markup", not re.search(r"https?://", html, flags=re.I))
    for f in ("app.js", "style.css"):
        txt = (static / f).read_text(encoding="utf-8")
        check(f"{f}: nessun URL esterno", not re.search(r"https?://|//[a-z0-9-]+\.[a-z]", txt, flags=re.I))
    alp = (static / "alpine.min.js").read_text(encoding="utf-8")
    check("alpine.min.js: nessuna API di rete",
          not re.search(r"fetch\(|XMLHttpRequest|sendBeacon|WebSocket|EventSource|importScripts", alp))
    import hashlib
    check("alpine.min.js identico a alpinejs@3.14.9 ufficiale",
          hashlib.sha256(alp.encode("utf-8")).hexdigest()
          == "3ed1eed252488921df65e363d6715deb04d7f92aaedb9e52199fdf73cb1e0ad3")
    svc5 = RagService(CFG, factory=FakeRetriever)
    svc5.load()
    port5 = free_port()
    httpd5 = start(svc5, port5)
    H5 = lambda: http.client.HTTPConnection("127.0.0.1", port5, timeout=5)  # noqa: E731
    _, hd, _ = req(H5, "GET", "/")
    csp = hd.get("Content-Security-Policy", "")
    check("CSP default-src 'none'", "default-src 'none'" in csp)
    check("CSP senza domini esterni", not re.search(r"https?:|\*|data:", csp))
    st, _, _ = req(H5, "GET", "/favicon.ico")
    check("favicon -> 204, nessun 404", st == 204)
    httpd5.shutdown()
    httpd5.server_close()

    print("[7] CLI")
    from rag.cli import _build_parser

    a = _build_parser().parse_args(["web", "--port", "9443", "--https", "--host", "0.0.0.0"])
    check("--port/--https/--host letti", a.port == 9443 and a.https and a.host == "0.0.0.0")
    a = _build_parser().parse_args(["web", "-p", "8000"])
    check("-p alias e save default None", a.port == 8000 and a.save is None and not a.https)

    print()
    if FAILS:
        print(f"FALLITI {len(FAILS)}/{CHECKS}: {FAILS}")
        return 1
    print(f"OK: {CHECKS}/{CHECKS} controlli superati")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
