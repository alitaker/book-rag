"""Test della promozione delle risposte a conoscenza derivata.

Verifica la logica di decisione (`Retriever._should_promote`) senza caricare
embedder/reranker/LLM: l'oggetto Retriever viene costruito con `__new__` e gli
si assegna solo la configurazione.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import Config, load_config  # noqa: E402
from rag.query import Retriever  # noqa: E402

CHECKS = 0
FAILS: list[str] = []


def check(label: str, cond: bool) -> None:
    global CHECKS
    CHECKS += 1
    if cond:
        print(f"  ok  {label}")
    else:
        FAILS.append(label)
        print(f"  FAIL {label}")


def make_retriever(auto_promote: bool, min_conf: float = 0.0) -> Retriever:
    cfg = Config({"answer": {"auto_promote": auto_promote, "min_confidence_to_promote": min_conf}})
    r = Retriever.__new__(Retriever)
    r.cfg = cfg
    return r


RECORD = {"id": "ans-1"}
CITES = [{"score": 0.66}, {"score": 0.55}]


def main() -> int:
    print("[1] promozione esplicita")
    r = make_retriever(auto_promote=False)
    check("--promote con risposta e id -> True", r._should_promote(True, "testo", RECORD, CITES))
    check("--promote senza risposta -> False", not r._should_promote(True, "", RECORD, CITES))
    check("--promote senza id -> False", not r._should_promote(True, "testo", {}, CITES))
    check("--promote senza citazioni -> True (forzata)", r._should_promote(True, "testo", RECORD, []))

    print("[2] auto_promote disattivato")
    r = make_retriever(auto_promote=False)
    check("non promuove senza flag", not r._should_promote(False, "testo", RECORD, CITES))

    print("[3] auto_promote attivo")
    r = make_retriever(auto_promote=True, min_conf=0.0)
    check("promuove con score >= soglia", r._should_promote(False, "testo", RECORD, CITES))
    check("non promuove senza citazioni", not r._should_promote(False, "testo", RECORD, []))
    check("non promuove senza risposta", not r._should_promote(False, "", RECORD, CITES))
    check("non promuove senza id", not r._should_promote(False, "testo", {}, CITES))

    print("[4] soglia di confidenza")
    r = make_retriever(auto_promote=True, min_conf=0.70)
    check("0.66 < 0.70 -> non promuove", not r._should_promote(False, "testo", RECORD, CITES))
    r = make_retriever(auto_promote=True, min_conf=0.65)
    check("0.66 >= 0.65 -> promuove", r._should_promote(False, "testo", RECORD, CITES))
    r = make_retriever(auto_promote=True, min_conf=0.66)
    check("soglia esattamente uguale -> promuove", r._should_promote(False, "testo", RECORD, CITES))

    print("[5] score mancanti o nulli")
    r = make_retriever(auto_promote=True, min_conf=0.5)
    check("score None -> 0.0, non promuove", not r._should_promote(False, "t", RECORD, [{"score": None}]))
    check("chiave score assente -> 0.0", not r._should_promote(False, "t", RECORD, [{}]))

    print("[6] config.yaml contiene le chiavi")
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    check("answer.auto_promote esiste", cfg.get_path("answer.auto_promote", "MISSING") != "MISSING")
    check(
        "answer.min_confidence_to_promote esiste",
        cfg.get_path("answer.min_confidence_to_promote", "MISSING") != "MISSING",
    )

    print()
    if FAILS:
        print(f"FALLITI {len(FAILS)}/{CHECKS}: {FAILS}")
        return 1
    print(f"OK: {CHECKS}/{CHECKS} controlli superati")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
