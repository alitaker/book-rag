"""CLI del sistema RAG.

Esempi:
  python -m rag ingest ./libri --recursive
  python -m rag query "come funziona la memoria episodica?" --k 6
  python -m rag ask "riassumi il capitolo 3" --promote
  python -m rag topics status
  python -m rag knowledge list
  python -m rag web --port 8080
  python -m rag version bump --minor -m "descrizione della modifica"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .config import load_config, setup_logging


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rag",
        description="RAG locale con Qdrant, LDA, Contextual Retrieval e reranker.",
    )
    p.add_argument("--config", default="config.yaml", help="Percorso del file di configurazione")
    p.add_argument("-q", "--quiet", action="store_true", help="Riduce il logging")
    sub = p.add_subparsers(dest="command", required=True)

    # ---------------------------------------------------------- ingest
    ing = sub.add_parser("ingest", help="Indicizza PDF/EPUB/TXT/MD")
    ing.add_argument("paths", nargs="+", help="File o directory")
    ing.add_argument("--no-recursive", action="store_true")
    ing.add_argument("--force", action="store_true", help="Reindicizza anche se gia' presente")
    ing.add_argument("--no-context", action="store_true", help="Disattiva il Contextual Retrieval")
    ing.add_argument("--topics", choices=["auto", "always", "never"], default="auto")
    ing.add_argument("--dry-run", action="store_true")
    ing.add_argument("--json", action="store_true")

    # ----------------------------------------------------------- query
    q = sub.add_parser("query", help="Recupera i passaggi piu' pertinenti")
    q.add_argument("question")
    q.add_argument("-k", type=int, default=None)
    q.add_argument("--no-topics", action="store_true")
    q.add_argument("--no-rerank", action="store_true")
    q.add_argument("--no-derived", action="store_true", help="Esclude la conoscenza derivata")
    q.add_argument("--doc", action="append", default=None, help="Limita a un doc_id (ripetibile)")
    q.add_argument("--json", action="store_true")

    # ------------------------------------------------------------- ask
    a = sub.add_parser("ask", help="Genera una risposta con citazioni")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=None)
    a.add_argument("--no-topics", action="store_true")
    a.add_argument("--no-rerank", action="store_true")
    a.add_argument("--no-derived", action="store_true")
    a.add_argument("--doc", action="append", default=None)
    a.add_argument("--no-save", action="store_true", help="Non salvare la risposta")
    a.add_argument("--promote", action="store_true", help="Indicizza la risposta come conoscenza")
    a.add_argument("--json", action="store_true")

    # ---------------------------------------------------------- topics
    t = sub.add_parser("topics", help="Gestione modello LDA")
    t.add_argument("action", choices=["status", "rebuild", "show", "relabel"])
    t.add_argument("--json", action="store_true")

    # ------------------------------------------------------- knowledge
    kn = sub.add_parser("knowledge", help="Risposte salvate e conoscenza derivata")
    kn.add_argument("action", choices=["list", "show", "promote", "unpromote", "delete", "stats"])
    kn.add_argument("id", nargs="?", default=None)
    kn.add_argument("--limit", type=int, default=20)
    kn.add_argument("--json", action="store_true")

    # ------------------------------------------------------------ docs
    d = sub.add_parser("docs", help="Documenti indicizzati")
    d.add_argument("action", choices=["list", "delete"])
    d.add_argument("id", nargs="?", default=None)
    d.add_argument("--json", action="store_true")

    # ----------------------------------------------------------- stats
    s = sub.add_parser("stats", help="Statistiche generali")
    s.add_argument("--json", action="store_true")

    # ---------------------------------------------------------- doctor
    doc = sub.add_parser("doctor", help="Verifica dipendenze, modelli e servizi")
    doc.add_argument("--json", action="store_true")

    # ------------------------------------------------------------- web
    w = sub.add_parser("web", help="Interfaccia web: una pagina per domanda e risposta")
    w.add_argument("--host", default=None, help="Indirizzo di ascolto (default web.host o 127.0.0.1)")
    w.add_argument("--port", "-p", type=int, default=None,
                   help="Porta (default web.port, altrimenti 8080 in http / 8443 in https)")
    w.add_argument("--https", action="store_true",
                   help="Abilita HTTPS; senza --cert genera un certificato autofirmato in data/web/")
    w.add_argument("--cert", default=None, help="Certificato PEM (abilita HTTPS)")
    w.add_argument("--key", default=None, help="Chiave privata PEM (se separata dal certificato)")
    w.add_argument("--save", dest="save", action="store_true", default=None,
                   help="Salva le risposte nel knowledge store (default: web.save_answers)")
    w.add_argument("--no-save", dest="save", action="store_false",
                   help="Non salvare le risposte")

    # ----------------------------------------------------------- shell
    sh = sub.add_parser("shell", help="Sessione interattiva: carica i modelli una volta sola")
    sh.add_argument("-k", type=int, default=None, help="Numero di fonti per risposta")
    sh.add_argument("--no-topics", action="store_true")
    sh.add_argument("--no-rerank", action="store_true")
    sh.add_argument("--no-derived", action="store_true")
    sh.add_argument("--no-save", action="store_true")

    # --------------------------------------------------------- inspect
    ins = sub.add_parser("inspect", help="Diagnostica l'estrazione di un PDF/EPUB")
    ins.add_argument("path", help="File da analizzare")
    ins.add_argument("--json", action="store_true")
    ins.add_argument("--preview", type=int, default=160, help="Caratteri di anteprima per sezione")

    # --------------------------------------------------------- version
    v = sub.add_parser("version", help="Mostra o incrementa la versione del progetto")
    v.add_argument(
        "action",
        nargs="?",
        default="show",
        choices=["show", "bump", "log", "check", "set"],
        help="show (default), bump, log, check, set",
    )
    v.add_argument("--major", action="store_true", help="Bump major (2.0.0, 3.0.0, ...)")
    v.add_argument("--minor", action="store_true", help="Bump minor (1.1.0, 1.2.0, ...)")
    v.add_argument("--patch", action="store_true", help="Bump patch (1.1.1, ...)")
    v.add_argument("-m", "--message", default=None, help="Descrizione della modifica")
    v.add_argument("--to", default=None, help="Versione esplicita per l'azione set")
    v.add_argument("-n", "--limit", type=int, default=5, help="Voci di changelog da mostrare")
    v.add_argument("--json", action="store_true")

    return p


# ------------------------------------------------------------------ helpers
def _ingestor(cfg):
    from .ingest import Ingestor

    return Ingestor(cfg)


def _retriever(cfg):
    from .query import Retriever

    return Retriever(cfg)


def _fmt_results(results: List[dict]) -> str:
    lines = []
    for r in results:
        p = r.get("payload", {})
        score = r.get("rerank_score", r.get("rrf", 0.0))
        lines.append(f"[{r.get('rank', '?')}] {r.get('citation', p.get('doc_title'))}  (score {score:.3f})")
        if p.get("chapter"):
            lines.append(f"    capitolo: {p['chapter']}")
        snippet = (p.get("context") or "").strip()
        text = (p.get("text") or "").strip()
        if snippet:
            lines.append(f"    contesto: {snippet[:220]}")
        lines.append(f"    testo: {text[:400]}{'…' if len(text) > 400 else ''}")
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------- commands
def cmd_ingest(args, cfg) -> int:
    from .utils import human_size

    ing = _ingestor(cfg)
    res = ing.ingest(
        args.paths,
        recursive=not args.no_recursive,
        force=args.force,
        contextual=not args.no_context,
        topics_mode=args.topics,
        dry_run=args.dry_run,
    )
    summary = res.summary()
    if args.json:
        _print(summary)
        return 0 if res.files_failed == 0 else 1

    print("\n=== Ingestion completata ===")
    print(f"File visti:        {res.files_seen}")
    print(f"Indicizzati:       {res.files_ingested}")
    print(f"Saltati (duplicati): {res.files_skipped}")
    print(f"Errori:            {res.files_failed}")
    print(f"Chunk nuovi:       {res.chunks_new} (gia' presenti: {res.chunks_existing})")
    print(f"Contesti generati: {res.contexts_generated}")
    print(f"Tempo:             {res.seconds:.1f}s")
    for d in res.documents:
        print(f"  + «{d['title']}» [{d['type']}] {d['chunks']} chunk  id={d['doc_id']}")
    for s in res.skipped:
        print(f"  = saltato {s['file']} ({s['reason']})")
    for e in res.errors:
        print(f"  ! {e}")
    return 0 if res.files_failed == 0 else 1


def cmd_query(args, cfg) -> int:
    r = _retriever(cfg)
    out = r.search(
        args.question,
        k=args.k,
        use_topics=not args.no_topics,
        use_rerank=not args.no_rerank,
        doc_ids=args.doc,
        include_derived=not args.no_derived,
    )
    if args.json:
        _print(out)
        return 0
    meta = out["meta"]
    print(f"\nQuery: {out['query']}")
    print(
        f"Topic query: {meta['query_topics']} {meta['topic_labels']} | "
        f"filtro applicato: {meta['topic_filter_applied']} | reranker: {meta['reranker']}"
    )
    print(f"Candidati: dense={meta['dense_hits']} bm25={meta['bm25_hits']} fusi={meta['candidates']}\n")
    print(_fmt_results(out["results"]))
    return 0


def cmd_ask(args, cfg) -> int:
    r = _retriever(cfg)
    out = r.answer(
        args.question,
        k=args.k,
        save=not args.no_save,
        promote=args.promote,
        use_topics=not args.no_topics,
        use_rerank=not args.no_rerank,
        doc_ids=args.doc,
        include_derived=not args.no_derived,
    )
    if args.json:
        _print({k: v for k, v in out.items() if k != "results"})
        return 0
    print("\n=== Risposta ===")
    print(out["answer"])
    ameta = (out.get("meta") or {}).get("answer") or {}
    if ameta.get("finalized"):
        print(
            "\n(il modello aveva scritto ragionamento/bozza: la risposta e' stata "
            "riscritta come versione finale)",
            file=sys.stderr,
        )
    if ameta.get("truncated"):
        print(
            f"\n!! Risposta troncata dal modello (done_reason={ameta.get('done_reason')}, "
            f"continuazioni={ameta.get('continuations', 0)}). "
            "Alza answer.max_tokens in config.yaml.",
            file=sys.stderr,
        )
    print("\n=== Fonti ===")
    for c in out["citations"]:
        print(f"[{c['n']}] {c['citation']}  (score {c['score']})")
    if out.get("knowledge_id"):
        print(f"\nRisposta salvata con id: {out['knowledge_id']}")
    promo = out.get("promoted")
    if promo:
        if promo.get("already"):
            print(f"Conoscenza derivata gia' presente: doc_id={promo.get('doc_id')}")
        else:
            print(f"Promossa nell'indice come conoscenza derivata: doc_id={promo.get('doc_id')}")
    return 0


def cmd_topics(args, cfg) -> int:
    from .llm import LLM
    from .topics import TopicModel

    tm = TopicModel(cfg, LLM(cfg))
    if args.action == "status":
        st = tm.status()
        if args.json:
            _print(st)
        else:
            print("\n=== Topic model ===")
            print(f"Addestrato: {st['trained']} | chunk nel corpus: {st['corpus_chunks']} | "
                  f"documenti: {st['corpus_docs']} | min_docs: {st['min_docs']}")
            if st["model"]:
                m = st["model"]
                print(f"Versione: {m['version']} | k={m['n_topics']} | coerenza={m['coherence']} | "
                      f"modalita'={m.get('mode')} | creato={m.get('created_at')}")
            print(f"Versioni: {', '.join(st['versions']) or 'nessuna'}")
        return 0

    if args.action == "show":
        table = tm.topic_table()
        if args.json:
            _print(table)
        else:
            print("\n=== Topic ===")
            for row in table:
                print(f"[{row['topic']:02d}] {row['label']}")
                print(f"     {', '.join(row['top_words'])}")
        return 0

    if args.action == "rebuild":
        meta = tm.fit()
        if not meta:
            print("Impossibile addestrare LDA: corpus insufficiente.")
            return 1
        print(f"Modello LDA ricostruito: {meta['version']} k={meta['n_topics']} "
              f"coerenza={meta['coherence']} docs={meta['n_docs']}")
        from .ingest import Ingestor

        updated = Ingestor(cfg).reassign_all_topics()
        print(f"Topic riassegnati a {updated} chunk.")
        return 0

    if args.action == "relabel":
        meta = tm.relabel()
        if not meta:
            print("Nessun modello da etichettare.")
            return 1
        print(f"Etichette rigenerate per {meta['version']}:")
        for i, label in sorted(meta.get("labels", {}).items(), key=lambda kv: int(kv[0])):
            print(f"  [{i}] {label}")
        return 0
    return 1


SHELL_HELP = """
Comandi disponibili:
  <domanda>            risponde usando l'indice
  /k N                 numero di fonti da usare (default dal config)
  /topics on|off       filtro per topic
  /rerank on|off       rerank dei candidati
  /derived on|off      includi la conoscenza derivata
  /doc <doc_id>|off    limita a un documento
  /save on|off         salva le risposte nel knowledge store
  /promote on|off      indicizza automaticamente le risposte
  /sources             mostra le fonti dell'ultima risposta
  /stats               stato dell'indice
  /version             versione del progetto e ultime modifiche
  /help                questo aiuto
  /exit                esci (anche Ctrl-D)
"""


def cmd_shell(args, cfg) -> int:
    """REPL: i modelli vengono caricati una volta e riusati per ogni domanda.

    Ogni invocazione della CLI e' un processo nuovo, quindi `ask` ricarica
    embedder e reranker a ogni domanda. Con la shell il costo di caricamento
    (~2-6 s) si paga una volta sola.
    """
    from .knowledge import KnowledgeStore
    from .query import Retriever

    print("Carico modelli e indici...")
    retriever = Retriever(cfg)
    state = {
        "k": args.k,
        "topics": not args.no_topics,
        "rerank": not args.no_rerank,
        "derived": not args.no_derived,
        "save": not args.no_save,
        "promote": False,
        "doc": None,
    }
    last: dict = {}

    try:
        import readline  # noqa: F401  (history con le frecce)
    except Exception:  # noqa: BLE001
        pass

    print("Pronto. Scrivi una domanda, oppure /help per i comandi.\n")
    while True:
        try:
            line = input("rag> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            parts = line[1:].split()
            cmd = parts[0].lower() if parts else ""
            arg = parts[1].lower() if len(parts) > 1 else ""
            if cmd in {"exit", "quit", "q"}:
                break
            if cmd in {"help", "h", "?"}:
                print(SHELL_HELP)
                continue
            if cmd == "k":
                try:
                    state["k"] = int(arg)
                    print(f"k = {state['k']}")
                except ValueError:
                    print("Uso: /k 8")
                continue
            if cmd in {"topics", "rerank", "derived", "save", "promote"}:
                if arg in {"on", "off"}:
                    state[cmd] = arg == "on"
                    print(f"{cmd} = {state[cmd]}")
                else:
                    print(f"Uso: /{cmd} on|off")
                continue
            if cmd == "doc":
                state["doc"] = None if arg in {"off", "none", ""} else parts[1]
                print(f"doc = {state['doc'] or 'tutti'}")
                continue
            if cmd == "sources":
                if not last:
                    print("Nessuna risposta ancora.")
                else:
                    for c in last.get("citations", []):
                        print(f"[{c['n']}] {c['citation']}  (score {c['score']})")
                continue
            if cmd == "stats":
                from .store import VectorStore

                print(f"Punti in Qdrant: {VectorStore(cfg, retriever.embedder.dim).count()}")
                continue
            if cmd == "version":
                from .versioning import summary as version_summary

                info = version_summary()
                print(f"Versione: {info['version']} ({info['date'] or 'n/d'})")
                for change in info["changes"]:
                    print(f"  - {change}")
                for problem in info["problems"]:
                    print(f"  !! {problem}")
                continue
            print(f"Comando sconosciuto: /{cmd} (usa /help)")
            continue

        try:
            out = retriever.answer(
                line,
                k=state["k"],
                save=state["save"],
                promote=state["promote"],
                use_topics=state["topics"],
                use_rerank=state["rerank"],
                doc_ids=[state["doc"]] if state["doc"] else None,
                include_derived=state["derived"],
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Errore: {exc}")
            continue
        last = out
        print("\n" + out["answer"] + "\n")
        ameta = (out.get("meta") or {}).get("answer") or {}
        if ameta.get("truncated"):
            print(
                f"!! Risposta troncata (done_reason={ameta.get('done_reason')}, "
                f"continuazioni={ameta.get('continuations', 0)}): alza answer.max_tokens.\n"
            )
        for c in out.get("citations", []):
            print(f"[{c['n']}] {c['citation']}  (score {c['score']})")
        if out.get("knowledge_id"):
            print(f"\n(id risposta: {out['knowledge_id']})")
        if out.get("promoted"):
            print(f"(promossa nell'indice: doc_id={out['promoted'].get('doc_id')})")
        print()

    print("Sessione chiusa.")
    return 0


def cmd_inspect(args, cfg) -> int:
    """Mostra cosa contiene davvero un file e cosa ne estrae la pipeline."""
    from .extract import epub_diagnostics, extract_document
    from .utils import human_size

    path = Path(args.path).expanduser().resolve()
    if not path.exists():
        print(f"File inesistente: {path}", file=sys.stderr)
        return 1

    report: dict = {"file": str(path), "size": path.stat().st_size}
    if path.suffix.lower() == ".epub":
        report["epub"] = epub_diagnostics(path)

    try:
        doc = extract_document(path)
        report["extraction"] = {
            "ok": True,
            "title": doc.title,
            "author": doc.author,
            "type": doc.doc_type,
            "sections": len(doc.sections),
            "chars": doc.n_chars,
            "warnings": doc.warnings,
            "first_sections": [
                {
                    "chapter": s.chapter,
                    "page": s.page,
                    "chars": len(s.text),
                    "preview": s.text[: args.preview],
                }
                for s in doc.sections[:5]
            ],
        }
    except Exception as exc:  # noqa: BLE001
        report["extraction"] = {"ok": False, "error": str(exc)}

    if args.json:
        _print(report)
        return 0 if report["extraction"].get("ok") else 2

    print(f"\n=== {path.name} ({human_size(report['size'])}) ===")
    epub = report.get("epub")
    if epub:
        print(f"Voci nello zip: {epub.get('zip_entries')} | HTML: {len(epub.get('html_files', []))} | "
              f"immagini: {len(epub.get('image_files', []))} | DRM: {epub.get('has_encryption')}")
        print(f"Caratteri di testo totali: {epub.get('total_chars')}")
        if epub.get("looks_scanned"):
            print("!! Sembra un EPUB di immagini scannerizzate: serve OCR.")
        for row in epub.get("per_file", [])[:8]:
            print(f"  {row['name']:<45} {row['bytes']:>8} B  {row['chars']:>7} car.")
        if len(epub.get("per_file", [])) > 8:
            print(f"  ... e altri {len(epub['per_file']) - 8} file")
    ext = report["extraction"]
    print()
    if ext.get("ok"):
        print(f"Estrazione OK: «{ext['title']}» di {ext['author'] or 'n/d'} | "
              f"{ext['sections']} sezioni | {ext['chars']} caratteri")
        for w in ext.get("warnings", []):
            print(f"  avviso: {w}")
        for i, sec in enumerate(ext.get("first_sections", []), 1):
            print(f"\n[{i}] capitolo={sec['chapter']} pagina={sec['page']} ({sec['chars']} car.)")
            print(f"    {sec['preview']}")
        return 0
    print(f"Estrazione FALLITA: {ext.get('error')}")
    return 2


def cmd_knowledge(args, cfg) -> int:
    from .knowledge import KnowledgeStore, promote_answer, unpromote_answer

    ks = KnowledgeStore(cfg)
    if args.action == "list":
        items = ks.list(limit=args.limit)
        if args.json:
            _print(items)
        else:
            print(f"\n=== Risposte salvate ({len(items)}) ===")
            for it in items:
                flag = " [promossa]" if it.get("promoted") else ""
                print(f"- {it['id']}{flag}  {it.get('created_at', '')}")
                print(f"  Q: {it['question'][:140]}")
                print(f"  A: {it['answer'][:160]}")
        return 0
    if args.action == "show":
        if not args.id:
            print("Specifica un id.")
            return 1
        rec = ks.get(args.id)
        if not rec:
            print("Risposta non trovata.")
            return 1
        _print(rec) if args.json else print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0
    if args.action == "promote":
        if not args.id:
            print("Specifica un id.")
            return 1
        res = promote_answer(cfg, args.id)
        _print(res) if args.json else print(
            f"Promossa: doc_id={res['doc_id']} chunk_id={res.get('chunk_id')} (gia' promossa: {res['already']})"
        )
        return 0
    if args.action == "unpromote":
        if not args.id:
            print("Specifica un id.")
            return 1
        res = unpromote_answer(cfg, args.id)
        _print(res) if args.json else print(f"Rimossa la conoscenza derivata: {res['doc_id']}")
        return 0
    if args.action == "delete":
        if not args.id:
            print("Specifica un id.")
            return 1
        ok = ks.delete(args.id)
        print("Eliminata." if ok else "Non trovata.")
        return 0 if ok else 1
    if args.action == "stats":
        _print(ks.stats()) if args.json else print(json.dumps(ks.stats(), ensure_ascii=False, indent=2))
        return 0
    return 1


def cmd_docs(args, cfg) -> int:
    from .store import Catalog

    cat = Catalog(cfg.get_path("paths.catalog"))
    if args.action == "list":
        docs = cat.list()
        if args.json:
            _print(docs)
        else:
            print(f"\n=== Documenti ({len(docs)}) ===")
            for d in docs:
                print(f"- {d['doc_id']}  «{d['title']}»  [{d.get('doc_type')}]  "
                      f"{d.get('n_chunks')} chunk  {d.get('status')}")
                print(f"  {d.get('source_path')}")
        return 0
    if args.action == "delete":
        if not args.id:
            print("Specifica un doc_id.")
            return 1
        from .ingest import Ingestor

        res = Ingestor(cfg).delete_document(args.id)
        _print(res) if args.json else print(f"Documento eliminato: {res}")
        return 0
    return 1


def cmd_stats(args, cfg) -> int:
    from .bm25 import BM25Index
    from .knowledge import KnowledgeStore
    from .store import Catalog, VectorStore
    from .topics import TopicModel

    cat = Catalog(cfg.get_path("paths.catalog"))
    bm25 = BM25Index(cfg)
    topics = TopicModel(cfg)
    ks = KnowledgeStore(cfg)
    out = {
        "catalog": cat.stats(),
        "bm25": bm25.stats(),
        "knowledge": ks.stats(),
        "topics": {k: v for k, v in topics.status().items() if k != "model"},
    }
    try:
        from .embeddings import Embedder

        out["qdrant"] = VectorStore(cfg, Embedder(cfg).dim).info()
    except Exception as exc:  # noqa: BLE001
        out["qdrant"] = {"error": str(exc)}
    _print(out) if args.json else print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_doctor(args, cfg) -> int:
    import importlib

    checks = {}
    for mod in ("qdrant_client", "sklearn", "numpy", "joblib", "yaml", "requests",
                "pypdf", "ebooklib", "rank_bm25", "sentence_transformers", "torch"):
        try:
            m = importlib.import_module(mod)
            checks[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:  # noqa: BLE001
            checks[mod] = f"MISSING ({exc.__class__.__name__})"

    from .llm import LLM
    from .versioning import summary as version_summary

    llm = LLM(cfg)
    probe = llm.thinking_probe() if llm.provider == "ollama" else None
    out = {"packages": checks, "llm": llm.health(), "version": version_summary(), "config": {
        "collection": cfg.get_path("qdrant.collection", "library"),
        "qdrant_mode": cfg.get_path("qdrant.mode", "local"),
        "embedding_model": cfg.get_path("embeddings.model", "n/d"),
        "reranker_model": cfg.get_path("reranker.model", "n/d"),
    }}
    if probe is not None:
        out["thinking"] = probe
    try:
        from .embeddings import Embedder
        from .store import VectorStore

        emb = Embedder(cfg)
        out["embedder"] = emb.info()
        out["qdrant"] = VectorStore(cfg, emb.dim).info()
    except Exception as exc:  # noqa: BLE001
        out["embedder_error"] = str(exc)

    if args.json:
        _print(out)
    else:
        print("\n=== Doctor ===")
        for k, v in checks.items():
            print(f"  {k:24s} {v}")
        print(f"\nLLM: {out['llm']}")
        probe = out.get("thinking")
        if probe:
            verdict = probe.get("verdict")
            values = probe.get("values")
            if verdict == "disattivabile":
                print("Reasoning: disattivato correttamente (`think: false` onorato)")
            elif verdict == "non_disattivabile":
                print(
                    "Reasoning: NON disattivabile su questo modello "
                    f"(`thinking.values` = {values})."
                )
                print(
                    "  Ollama accetta `think: false` e riversa il ragionamento in "
                    "`content`: e' un bug noto (ollama#12917, ollama#13154)."
                )
                print(
                    "  Rimedio definitivo: usa la variante instruct, es. "
                    "`ollama pull qwen3:4b-instruct` e `llm.model: qwen3:4b-instruct`."
                )
                print(
                    "  In alternativa `llm.think: auto` invia `think: true` e legge "
                    "solo `message.thinking`: la risposta resta pulita."
                )
            elif verdict == "ignorato":
                print(
                    "Reasoning: `think: false` IGNORATO dal server, il ragionamento "
                    "finisce nella risposta."
                )
                print(
                    "  Rimedi: aggiorna Ollama, usa la variante instruct del modello, "
                    "oppure lascia `answer.finalize: true`."
                )
            else:
                print(f"Reasoning: non determinabile ({probe.get('note') or 'nessun dato'})")
            if probe.get("sample"):
                print(f"  esempio di `content` con think: false: {probe['sample'][:100]!r}")
            if probe.get("supported") is False:
                print("  (il modello non dichiara supporto al reasoning)")
        print(f"Embedder: {out.get('embedder', out.get('embedder_error'))}")
        print(f"Qdrant: {out.get('qdrant')}")
        ver = out["version"]
        print(f"Versione: {ver['version']} ({ver['kind'] or 'n/d'}, {ver['date'] or 'n/d'})")
        for problem in ver["problems"]:
            print(f"  !! {problem}")
    return 0


def cmd_version(args, cfg) -> int:
    """Mostra, incrementa o verifica la versione del progetto."""
    from . import versioning as v

    action = (args.action or "show").lower()

    if action == "bump":
        flags = [k for k in ("major", "minor", "patch") if getattr(args, k, False)]
        if len(flags) > 1:
            print("Errore: scegli un solo tipo di bump (--major, --minor o --patch).", file=sys.stderr)
            return 2
        kind = flags[0] if flags else v.DEFAULT_KIND
        message = args.message
        if not message:
            print(
                "Attenzione: nessun -m/--message, uso una descrizione generica.",
                file=sys.stderr,
            )
            message = "Modifica senza descrizione."
        info = v.bump(kind, message)
        if args.json:
            _print(info)
        else:
            print(f"Versione: {info['old']} -> {info['new']}  [{kind}]")
            for name, changed in info["changed"].items():
                print(f"  {'aggiornato' if changed else 'invariato ':10s} {name}")
            print(f"  changelog  {info['changelog']}")
        return 0

    if action == "set":
        if not args.to:
            print("Errore: usa --to 1.6.0 per impostare una versione esplicita.", file=sys.stderr)
            return 2
        try:
            v.parse_version(args.to)
        except v.VersionError as exc:
            print(f"Errore: {exc}", file=sys.stderr)
            return 2
        old = v.read_version()
        changed = v.write_version(args.to)
        v.add_changelog_entry(
            args.to,
            "patch",
            args.message or f"Versione impostata manualmente (da {old}).",
        )
        if args.json:
            _print({"old": old, "new": args.to, "changed": changed})
        else:
            print(f"Versione impostata: {old} -> {args.to}")
            for name, ch in changed.items():
                print(f"  {'aggiornato' if ch else 'invariato ':10s} {name}")
        return 0

    if action == "log":
        entries = v.changelog_entries(limit=args.limit if args.limit > 0 else None)
        if args.json:
            _print(entries)
            return 0
        if not entries:
            print("Changelog vuoto.")
            return 0
        for entry in entries:
            date = f" - {entry['date']}" if entry["date"] else ""
            print(f"[{entry['version']}]{date}")
            if entry["kind"]:
                print(f"  {entry['kind']}")
            for change in entry["changes"]:
                print(f"  - {change}")
            print()
        return 0

    if action == "check":
        problems = v.check_consistency()
        if args.json:
            _print({"version": v.read_version(), "problems": problems})
        elif problems:
            print(f"Versione {v.read_version()}: problemi trovati")
            for problem in problems:
                print(f"  !! {problem}")
        else:
            print(f"Versione {v.read_version()}: tutto allineato (VERSION, __init__.py, pyproject.toml, CHANGELOG).")
        return 1 if problems else 0

    # show
    info = v.summary()
    if args.json:
        _print(info)
        return 0
    print(f"Versione: {info['version']}")
    if info["kind"] or info["date"]:
        print(f"Ultima modifica: {info['date'] or 'n/d'} ({info['kind'] or 'n/d'})")
    for change in info["changes"]:
        print(f"  - {change}")
    for problem in info["problems"]:
        print(f"  !! {problem}")
    recent = v.changelog_entries(limit=args.limit)
    if recent:
        print("\nUltime versioni:")
        for entry in recent:
            print(f"  {entry['version']:8s} {entry['date']:12s} {entry['kind']}")
    return 0


def cmd_web(args, cfg) -> int:
    from .web.server import run

    host = args.host or str(cfg.get_path("web.host", "127.0.0.1"))
    port = args.port if args.port is not None else cfg.get_path("web.port", None)
    https = bool(args.https or cfg.get_path("web.https", False))
    cert = args.cert or cfg.get_path("web.cert", None)
    key = args.key or cfg.get_path("web.key", None)
    if port is not None and not (1 <= int(port) <= 65535):
        print(f"Porta non valida: {port}")
        return 2
    return run(
        cfg,
        host=host,
        port=int(port) if port is not None else None,
        https=https,
        certfile=cert,
        keyfile=key,
        save_answers=args.save,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.quiet:
        cfg.setdefault("logging", {})["level"] = "WARNING"
    setup_logging(cfg)

    handlers = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "ask": cmd_ask,
        "topics": cmd_topics,
        "knowledge": cmd_knowledge,
        "docs": cmd_docs,
        "stats": cmd_stats,
        "doctor": cmd_doctor,
        "inspect": cmd_inspect,
        "shell": cmd_shell,
        "web": cmd_web,
        "version": cmd_version,
    }
    try:
        return handlers[args.command](args, cfg)
    except KeyboardInterrupt:
        print("\nInterrotto.")
        return 130
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger("rag.cli").exception("Errore")
        print(f"Errore: {exc}", file=sys.stderr)
        return 1
