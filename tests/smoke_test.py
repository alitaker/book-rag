"""Smoke test end-to-end senza modelli pesanti (LLM stub + embedding hashing).

Verifica: estrazione PDF/EPUB, chunking, contextual retrieval (stub), dedup
file/contenuto, LDA fit + update incrementale, filtro topic, hybrid retrieval,
rerank, risposta con citazioni, salvataggio e promozione della conoscenza.

Esecuzione:
    python tests/smoke_test.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from rag.config import load_config  # noqa: E402
from rag.ingest import Ingestor  # noqa: E402
from rag.knowledge import KnowledgeStore, promote_answer  # noqa: E402
from rag.query import Retriever  # noqa: E402
from rag.store import Catalog, VectorStore  # noqa: E402
from rag.topics import TopicModel  # noqa: E402

WORK = ROOT / ".tmp_smoke"

DOCS = {
    "giardinaggio": {
        "title": "Manuale di Giardinaggio Pratico",
        "author": "Luca Verdi",
        "sentences": [
            "L'irrigazione delle piante va fatta al mattino presto per limitare l'evaporazione dell'acqua.",
            "Il terreno ideale per l'orto deve essere sciolto, ricco di humus e ben drenato.",
            "La potatura delle rose si esegue a fine inverno, eliminando i rami secchi e malati.",
            "Il concime organico va distribuito sulla superficie e leggermente interrato.",
            "La semina delle verdure segue il calendario stagionale e la temperatura del suolo.",
            "Le piante aromatiche come basilico e rosmarino richiedono sole e poca acqua.",
            "La pacciamatura con paglia mantiene l'umidita' e riduce le erbe infestanti.",
            "Il compost si ottiene dalla decomposizione di scarti vegetali e residui organici.",
            "Le malattie fungine si prevengono con la rotazione delle colture e buona ventilazione.",
            "L'orto sinergico combina specie diverse per favorire la biodiversita' del suolo.",
        ],
    },
    "astronomia": {
        "title": "Viaggio nell'Universo",
        "author": "Marta Stelle",
        "sentences": [
            "Le stelle nascono da nubi di gas e polvere che collassano per effetto della gravita'.",
            "Le galassie sono immense strutture di stelle, gas e materia oscura legate insieme.",
            "Il telescopio spaziale osserva la luce infrarossa emessa dagli oggetti piu' lontani.",
            "I pianeti del sistema solare orbitano attorno al Sole seguendo leggi fisiche precise.",
            "Le orbite ellittiche furono descritte da Keplero all'inizio del diciassettesimo secolo.",
            "L'universo si espande e la radiazione cosmica di fondo ne conserva la memoria antica.",
            "I buchi neri hanno una gravita' cosi' intensa che nemmeno la luce puo' sfuggire.",
            "Le supernove disperdono nell'ambiente gli elementi chimici prodotti dalle stelle.",
            "La materia oscura non emette luce ma influenza la rotazione delle galassie.",
            "Le onde gravitazionali sono increspature dello spaziotempo generate da eventi estremi.",
        ],
    },
    "cucina": {
        "title": "La Cucina Italiana di Casa",
        "author": "Anna Forno",
        "sentences": [
            "La pasta fresca si prepara con farina e uova e va lasciata riposare prima di stenderla.",
            "Il forno deve essere preriscaldato a duecento gradi per una cottura uniforme.",
            "La ricetta del sugo tradizionale prevede pomodoro, olio, aglio e basilico fresco.",
            "Gli ingredienti di qualita' fanno la differenza in ogni piatto della tradizione.",
            "La cottura al dente richiede di scolare la pasta qualche minuto prima del tempo.",
            "Il risotto si manteca con burro e formaggio per ottenere una consistenza cremosa.",
            "Il pane fatto in casa richiede lievitazione lenta e un forno molto caldo.",
            "Le verdure di stagione conservano aroma e nutrienti se cotte brevemente.",
            "La pizza napoletana usa farina forte, pomodoro San Marzano e mozzarella di bufala.",
            "I dolci al cucchiaio si servono freddi e possono essere preparati in anticipo.",
        ],
    },
}


def make_pdf(path: Path, title: str, author: str, sentences: list[str]) -> None:
    paragraphs = []
    for i in range(0, len(sentences), 2):
        block = " ".join(sentences[i:i + 2])
        paragraphs.append(f"<p>{block} {block}</p>")
    html = f"""<html><head><meta charset="utf-8"><style>
    body {{ font-family: serif; font-size: 13pt; line-height: 1.5; }}
    h1 {{ font-size: 20pt; }} .page {{ page-break-after: always; }}
    </style></head><body>
    <div class="page"><h1>{title}</h1><p>{author}</p></div>
    <div class="page">{''.join(paragraphs[:3])}</div>
    <div class="page">{''.join(paragraphs[3:])}</div>
    </body></html>"""
    html_path = path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    subprocess.run(
        ["wkhtmltopdf", "-q", "--title", title, str(html_path), str(path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    html_path.unlink()


def make_epub(path: Path, title: str, author: str, sentences: list[str]) -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier(f"id-{title}")
    book.set_title(title)
    book.set_language("it")
    book.add_author(author)
    chapters = []
    for idx in range(0, len(sentences), 5):
        c = epub.EpubHtml(title=f"Capitolo {idx // 5 + 1}", file_name=f"chap_{idx}.xhtml", lang="it")
        body = "".join(f"<p>{s}</p>" for s in sentences[idx:idx + 5])
        c.content = f"<html><body><h2>Capitolo {idx // 5 + 1}</h2>{body}</body></html>"
        book.add_item(c)
        chapters.append(c)
    book.toc = tuple(chapters)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + chapters
    epub.write_epub(str(path), book)


def build_fixtures() -> dict:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    files = {}
    for key, spec in DOCS.items():
        if key == "astronomia":
            p = WORK / f"{key}.epub"
            make_epub(p, spec["title"], spec["author"], spec["sentences"])
        else:
            p = WORK / f"{key}.pdf"
            make_pdf(p, spec["title"], spec["author"], spec["sentences"])
        files[key] = p
    return files


def build_config() -> Path:
    cfg = {
        "paths": {
            "data_dir": "./data",
            "qdrant_path": "./data/qdrant",
            "models_dir": "./data/models",
            "knowledge_dir": "./data/knowledge",
            "cache_dir": "./data/cache",
            "catalog": "./data/catalog.json",
        },
        "qdrant": {"mode": "local", "collection": "smoke", "distance": "Cosine"},
        "llm": {"provider": "stub", "model": "stub", "concurrency": 2, "language": "it"},
        "embeddings": {"provider": "hashing", "fallback_dim": 512, "normalize": True},
        "reranker": {"enabled": True, "provider": "embedding", "top_n": 6},
        "chunking": {"size": 420, "overlap": 80, "min_chars": 60},
        "contextual": {"enabled": True, "cache": True, "skip_short_chunks": 0},
        "topics": {
            "enabled": True,
            "n_topics": 3,
            "min_docs": 6,
            "min_df": 1,
            "max_df": 1.0,
            "incremental": True,
            "quality_threshold": -1.0,
            "drift_threshold": 1.0,
            "query_top_k": 2,
            "min_topic_prob": 0.05,
            "label_topics": False,
            "top_words": 8,
        },
        "retrieval": {"dense_limit": 20, "bm25_limit": 20, "final_k": 5,
                      "min_topic_candidates": 2, "include_derived": True},
        "answer": {"save": True, "max_contexts": 4},
        "logging": {"level": "WARNING", "file": "./data/rag.log"},
    }
    path = WORK / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def check(cond: bool, msg: str) -> None:
    status = "OK " if cond else "FAIL"
    print(f"[{status}] {msg}")
    if not cond:
        raise AssertionError(msg)


def main() -> int:
    files = build_fixtures()
    cfg = load_config(build_config())
    print(f"Workspace test: {WORK}")

    # --- ingestion progressiva: primi due documenti --------------------
    ing = Ingestor(cfg)
    r1 = ing.ingest([str(files["giardinaggio"]), str(files["astronomia"])], progress=False)
    check(r1.files_ingested == 2, f"ingeriti 2 documenti (chunk nuovi: {r1.chunks_new})")
    check(r1.chunks_new > 0, "prodotti chunk")
    check(r1.contexts_generated > 0, "contextual retrieval applicato")

    tm = TopicModel(cfg)
    st = tm.status()
    check(st["trained"], f"LDA addestrato ({st['corpus_chunks']} chunk, k={st['model']['n_topics'] if st['model'] else '-'})")
    check(len(tm.topic_table()) == 3, "3 topic presenti")

    # --- terzo documento: aggiornamento incrementale -------------------
    r2 = ing.ingest([str(files["cucina"])], progress=False)
    check(r2.files_ingested == 1, "terzo documento ingerito")
    st2 = TopicModel(cfg).status()
    check(st2["corpus_docs"] == 3, f"corpus LDA con 3 documenti ({st2['corpus_chunks']} chunk)")
    check(st2["model"]["version"] != st["model"]["version"], "modello LDA versionato dopo update")

    # --- deduplicazione ------------------------------------------------
    r3 = ing.ingest([str(files["giardinaggio"])], progress=False)
    check(r3.files_skipped == 1 and r3.chunks_new == 0, "re-ingest stesso file: skip per file_hash")

    dup = WORK / "copia_giardinaggio.pdf"
    shutil.copy(files["giardinaggio"], dup)
    r4 = ing.ingest([str(dup)], progress=False)
    check(r4.files_skipped == 1, "copia con altro nome: skip per content_hash")

    # --- retrieval ------------------------------------------------------
    ret = Retriever(cfg)
    q = ret.search("irrigazione delle piante e potatura delle rose", k=5)
    check(len(q["results"]) > 0, "query restituisce risultati")
    titles = [r["payload"].get("doc_title") for r in q["results"]]
    print("    risultati:", titles)
    check(any("giardinaggio" in (t or "").lower() for t in titles), "il documento di giardinaggio e' tra i risultati")
    check(all(r.get("citation") for r in q["results"]), "ogni risultato ha una citazione")
    check(all(r["payload"].get("page") or r["payload"].get("chapter") for r in q["results"]),
          "citazioni con pagina o capitolo")

    # --- risposta + conoscenza incrementale ----------------------------
    out = ret.answer("Come si irrigano le piante dell'orto?", k=4)
    check(bool(out["answer"]), "risposta generata")
    check(len(out["citations"]) > 0, "risposta con citazioni")
    check(out["knowledge_id"] is not None, "risposta salvata nel knowledge store")

    ks = KnowledgeStore(cfg)
    check(ks.stats()["answers"] == 1, "1 risposta persistita")

    promoted = promote_answer(cfg, out["knowledge_id"])
    check(promoted["promoted"], f"risposta promossa a conoscenza ({promoted['doc_id']})")

    cat = Catalog(cfg.get_path("paths.catalog"))
    check(any(d.get("doc_type") == "knowledge" for d in cat.list()), "documento derivato in catalogo")

    # query forzata sul documento derivato
    derived = ret.search("irrigazione piante", k=3, doc_ids=[promoted["doc_id"]])
    check(len(derived["results"]) == 1, "il chunk derivato e' interrogabile")
    check(derived["results"][0]["payload"]["kind"] == "derived", "kind=derived nel payload")
    check(derived["results"][0]["payload"].get("derived_from"), "provenienza derivata registrata")

    # --- persistenza: nuovi oggetti rileggono lo stato -----------------
    tm2 = TopicModel(cfg)
    check(tm2.current_meta() is not None, "modello LDA ricaricabile da disco")
    check(VectorStore(cfg, ret.embedder.dim).count() > 0, "punti Qdrant persistenti")

    # --- cancellazione documento --------------------------------------
    doc_id = cat.list()[0]["doc_id"]
    before = VectorStore(cfg, ret.embedder.dim).count()
    Ingestor(cfg).delete_document(doc_id)
    after = VectorStore(cfg, ret.embedder.dim).count()
    check(after < before, f"cancellazione documento rimuove chunk ({before} -> {after})")

    # --- versioning: i metadati del progetto devono essere allineati ------
    from rag.versioning import check_consistency, read_version

    problems = check_consistency()
    check(not problems, f"versioning allineato ({read_version()})" + (f": {problems}" if problems else ""))

    print("\n=== SMOKE TEST SUPERATO ===")
    print(json.dumps({"chunks": after, "topics": tm2.status()["model"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
