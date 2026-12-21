"""Interfaccia web minimale: una pagina, una domanda, una risposta.

Nessuna autenticazione e nessuno storico lato pagina. Server basato solo sulla
libreria standard (`http.server` + `ssl`), quindi nessuna dipendenza in piu'.
Il frontend usa Alpine.js, servito localmente da `rag/web/static/` (funziona
anche senza internet).

Uso:
    python -m rag web                       # http://127.0.0.1:8080
    python -m rag web --port 9000 --host 0.0.0.0
    python -m rag web --https --port 8443   # certificato autofirmato generato
    python -m rag web --port 443 --cert cert.pem --key key.pem

Note di progetto:
- i modelli (embedder, reranker, LDA, BM25) vengono caricati UNA volta, in un
  thread di background: la pagina risponde subito e mostra "in caricamento";
- le domande sono serializzate da un lock: c'e' un solo Ollama e Qdrant in
  modalita' `local` non regge accessi concorrenti, quindi due richieste
  simultanee si mettono in coda invece di competere per RAM e GPU.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import shutil
import ssl
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY = 64 * 1024          # 64 KB bastano per qualunque prompt sensato
MAX_QUESTION_CHARS = 8000


# ----------------------------------------------------------------------
class RagService:
    """Possiede il Retriever e ne serializza l'uso."""

    def __init__(self, cfg, factory: Optional[Callable[[Any], Any]] = None):
        self.cfg = cfg
        self._factory = factory
        self.retriever: Any = None
        self.error: Optional[str] = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self.busy = False

    # caricamento -------------------------------------------------------
    def _build(self):
        if self._factory is not None:
            return self._factory(self.cfg)
        from ..query import Retriever

        return Retriever(self.cfg)

    def load(self) -> None:
        t0 = time.time()
        try:
            self.retriever = self._build()
            log.info("Modelli pronti in %.1f s", time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            log.exception("Inizializzazione fallita")
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._ready.set()

    def load_in_background(self) -> threading.Thread:
        t = threading.Thread(target=self.load, name="rag-loader", daemon=True)
        t.start()
        return t

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self.retriever is not None

    # stato --------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        from .. import __version__

        return {
            "ready": self.ready,
            "loading": not self._ready.is_set(),
            "error": self.error,
            "busy": self.busy,
            "version": __version__,
            "model": str(self.cfg.get_path("llm.model", "?")),
            "defaults": {
                "k": int(self.cfg.get_path("retrieval.final_k", 8)),
                "use_topics": bool(self.cfg.get_path("retrieval.topic_filter", True)),
                "use_rerank": bool(self.cfg.get_path("reranker.enabled", True)),
                "include_derived": bool(self.cfg.get_path("retrieval.include_derived", True)),
            },
        }

    # domanda -------------------------------------------------------------
    def ask(self, body: Dict[str, Any], save: bool) -> Dict[str, Any]:
        question = str(body.get("question") or "").strip()
        if not question:
            raise ValueError("La domanda e' vuota.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Domanda troppo lunga (max {MAX_QUESTION_CHARS} caratteri).")

        k = body.get("k")
        if k is not None:
            try:
                k = max(1, min(30, int(k)))
            except (TypeError, ValueError):
                raise ValueError("`k` deve essere un intero.") from None

        def flag(name: str) -> Optional[bool]:
            v = body.get(name)
            return None if v is None else bool(v)

        t0 = time.time()
        with self._lock:
            self.busy = True
            try:
                out = self.retriever.answer(
                    question,
                    k=k,
                    save=save,
                    promote=False,
                    use_topics=flag("use_topics"),
                    use_rerank=flag("use_rerank"),
                    include_derived=flag("include_derived"),
                )
            finally:
                self.busy = False
        elapsed = time.time() - t0

        meta = out.get("meta") or {}
        ameta = meta.get("answer") or {}
        warnings = []
        if ameta.get("truncated"):
            warnings.append(
                f"Risposta troncata dal modello (done_reason={ameta.get('done_reason')}, "
                f"continuazioni={ameta.get('continuations', 0)}). Alza answer.max_tokens."
            )
        if ameta.get("finalized"):
            warnings.append(
                "Il modello aveva scritto ragionamento/bozza: la risposta e' stata "
                "riscritta come versione finale."
            )
        labels = meta.get("topic_labels") or {}
        topics = [
            f"{t} {labels.get(str(t)) or labels.get(t) or ''}".strip()
            for t in (meta.get("query_topics") or [])
        ]
        return {
            "question": question,
            "answer": out.get("answer", ""),
            "citations": [
                {
                    "n": c.get("n"),
                    "citation": c.get("citation"),
                    "score": float(c.get("score") or 0.0),
                    "kind": c.get("kind", "source"),
                    "doc_title": c.get("doc_title"),
                }
                for c in out.get("citations", [])
            ],
            "topics": topics,
            "warnings": warnings,
            "elapsed": round(elapsed, 2),
        }


# ----------------------------------------------------------------------
class RagHandler(BaseHTTPRequestHandler):
    service: RagService          # impostati da make_server()
    save_answers: bool = False
    server_version = "rag-web"
    sys_version = ""

    # utilita' -----------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:  # noqa: D401
        log.info("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            # Solo risorse servite da questo stesso server: il browser rifiuta
            # (senza nemmeno inviare la richiesta) qualunque script, foglio di
            # stile, immagine, font o fetch verso altri domini.
            "default-src 'none'; script-src 'self' 'unsafe-eval'; style-src 'self'; "
            "connect-src 'self'; img-src 'self'; font-src 'self'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'",
        )
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _static(self, rel: str) -> None:
        rel = rel.lstrip("/") or "index.html"
        path = (STATIC_DIR / rel).resolve()
        # niente path traversal: il file deve stare dentro static/
        if STATIC_DIR not in path.parents or not path.is_file():
            self._json(HTTPStatus.NOT_FOUND, {"error": "non trovato"})
            return
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, path.read_bytes(), ctype)

    # metodi --------------------------------------------------------------
    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/favicon.ico":
            # nessuna icona: risposta vuota, cosi' il browser non logga 404
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            return
        if path == "/api/status":
            self._json(HTTPStatus.OK, self.service.status())
            return
        if path.startswith("/api/"):
            self._json(HTTPStatus.NOT_FOUND, {"error": "endpoint sconosciuto"})
            return
        self._static(path)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/ask":
            self._json(HTTPStatus.NOT_FOUND, {"error": "endpoint sconosciuto"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "corpo della richiesta mancante o troppo grande"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, UnicodeDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "JSON non valido"})
            return

        svc = self.service
        if svc.error:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": f"inizializzazione fallita: {svc.error}"})
            return
        if not svc.ready:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE,
                       {"error": "Modelli ancora in caricamento, riprova tra qualche secondo."})
            return
        try:
            result = svc.ask(body, save=self.save_answers)
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("Errore durante /api/ask")
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._json(HTTPStatus.OK, result)


# ----------------------------------------------------------------------
def ensure_self_signed(cert_dir: Path, host: str) -> Tuple[Path, Path]:
    """Genera (una volta) un certificato autofirmato con openssl."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    if cert.is_file() and key.is_file():
        return cert, key
    if not shutil.which("openssl"):
        raise RuntimeError(
            "openssl non trovato: impossibile generare il certificato autofirmato. "
            "Passa --cert e --key oppure installa openssl."
        )
    cn = host if host not in ("0.0.0.0", "::", "") else "localhost"
    san = "DNS:localhost,IP:127.0.0.1"
    if cn != "localhost":
        san += f",IP:{cn}" if cn.replace(".", "").isdigit() else f",DNS:{cn}"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key), "-out", str(cert), "-days", "825",
            "-subj", f"/CN={cn}", "-addext", f"subjectAltName={san}",
        ],
        check=True, capture_output=True,
    )
    key.chmod(0o600)
    log.info("Certificato autofirmato generato in %s", cert_dir)
    return cert, key


def make_server(
    service: RagService,
    host: str,
    port: int,
    *,
    certfile: Optional[str] = None,
    keyfile: Optional[str] = None,
    save_answers: bool = False,
) -> ThreadingHTTPServer:
    handler = type("BoundRagHandler", (RagHandler,), {"service": service, "save_answers": save_answers})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    if certfile:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile, keyfile)
        # handshake rimandato alla prima lettura, cioe' nel thread della
        # richiesta: un client lento (o che parla HTTP in chiaro) non blocca
        # l'accept() del thread principale e quindi tutti gli altri
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True, do_handshake_on_connect=False)
    return httpd


def run(
    cfg,
    *,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    https: bool = False,
    certfile: Optional[str] = None,
    keyfile: Optional[str] = None,
    save_answers: Optional[bool] = None,
) -> int:
    if certfile and not keyfile:
        # PEM unico con chiave e certificato
        keyfile = certfile
    use_tls = bool(https or certfile)
    if port is None:
        port = 8443 if use_tls else 8080
    if use_tls and not certfile:
        cert_dir = Path(cfg.get_path("paths.data_dir", "./data")) / "web"
        cert, key = ensure_self_signed(cert_dir, host)
        certfile, keyfile = str(cert), str(key)
    if save_answers is None:
        save_answers = bool(cfg.get_path("web.save_answers", False))

    service = RagService(cfg)
    service.load_in_background()
    httpd = make_server(service, host, port, certfile=certfile, keyfile=keyfile, save_answers=save_answers)

    scheme = "https" if use_tls else "http"
    shown = "localhost" if host in ("0.0.0.0", "::", "127.0.0.1") else host
    print(f"Interfaccia web su {scheme}://{shown}:{port}/  (in ascolto su {host}:{port})")
    if host in ("0.0.0.0", "::"):
        print("ATTENZIONE: nessuna autenticazione e server raggiungibile da tutta la rete.")
    if use_tls and certfile and Path(certfile).parent.name == "web":
        print("Certificato autofirmato: il browser mostrera' un avviso, e' atteso.")
    print("Modelli in caricamento in background. Ctrl+C per fermare.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer fermato.")
    finally:
        httpd.server_close()
    return 0
