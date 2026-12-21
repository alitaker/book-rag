"""Test di robustezza dell'estrazione EPUB (casi che rompono i parser ingenui).

Copre:
- EPUB normale;
- `<head>` non chiuso e `<body>` assente (bug classico: tutto il testo scartato);
- `<script>` non chiuso;
- EPUB composto da sole immagini (deve fallire con messaggio che cita l'OCR);
- EPUB con HTML non dichiarato come ITEM_DOCUMENT (fallback sullo zip).

Uso: python tests/epub_extraction_test.py
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.extract import epub_diagnostics, extract_document  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / ".tmp_epub_test"
FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(f"[{'OK ' if cond else 'FAIL'}] {msg}")
    if not cond:
        FAILED.append(msg)


def make_epub(name: str, chapters: list[str], wrapper=None) -> Path:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier(name)
    book.set_title(f"Test {name}")
    book.set_language("it")
    book.add_author("Autore Test")
    items = []
    for i, text in enumerate(chapters):
        c = epub.EpubHtml(title=f"Capitolo {i + 1}", file_name=f"chap_{i + 1}.xhtml", lang="it")
        body = wrapper(text) if wrapper else f"<p>{text}</p>"
        c.content = f"<html><head><title>Cap {i + 1}</title></head><body>{body}</body></html>"
        book.add_item(c)
        items.append(c)
    book.toc = tuple(items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + items
    out = WORK / f"{name}.epub"
    epub.write_epub(str(out), book)
    return out


def rewrite_entry(src: Path, dst: Path, suffix: str, data: bytes) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for item in zin.infolist():
            payload = data if item.filename.endswith(suffix) else zin.read(item.filename)
            zout.writestr(item, payload)


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    # 1. normale
    p = make_epub("normale", [
        "Il primo capitolo parla della potatura delle rose in inverno.",
        "Il secondo capitolo descrive la raccolta delle mele in autunno.",
    ])
    doc = extract_document(p)
    check(len(doc.sections) == 2, "EPUB normale: 2 sezioni")
    check("potatura" in doc.text, "EPUB normale: testo presente")
    check(doc.title == "Test normale", "EPUB normale: titolo dai metadati")

    # 2. head non chiuso, niente body
    src = make_epub("senza_body", ["segnaposto"])
    rewrite_entry(
        src, WORK / "senza_body2.epub", "chap_1.xhtml",
        b"<html><head><title>Titolo</title><p>Paragrafo dopo head senza body.</p>",
    )
    doc = extract_document(WORK / "senza_body2.epub")
    check("Paragrafo dopo head" in doc.text, "head non chiuso: il testo non viene scartato")

    # 3. script non chiuso
    src = make_epub("script_rotto", ["segnaposto"])
    rewrite_entry(
        src, WORK / "script_rotto2.epub", "chap_1.xhtml",
        b"<html><body><script>var x=1;<p>Testo visibile dopo script rotto.</p></body></html>",
    )
    doc = extract_document(WORK / "script_rotto2.epub")
    check("Testo visibile" in doc.text, "script non chiuso: il testo successivo resta")

    # 4. solo immagini -> errore esplicito con OCR
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("scan")
    book.set_title("Solo Immagini")
    book.set_language("it")
    book.add_item(epub.EpubItem(
        uid="img1", file_name="page1.png", media_type="image/png",
        content=b"\x89PNG\r\n\x1a\n" + b"\x00" * 200,
    ))
    c = epub.EpubHtml(title="Pagina 1", file_name="p1.xhtml", lang="it")
    c.content = '<html><body><img src="page1.png"/></body></html>'
    book.add_item(c)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", c]
    scan = WORK / "solo_immagini.epub"
    epub.write_epub(str(scan), book)

    diag = epub_diagnostics(scan)
    check(len(diag["image_files"]) >= 1, "diagnostica: immagini rilevate")
    check(diag["looks_scanned"], "diagnostica: riconosciuto come scannerizzato")
    try:
        extract_document(scan)
        check(False, "EPUB di sole immagini: deve fallire")
    except ValueError as exc:
        check("OCR" in str(exc), "EPUB di sole immagini: errore cita l'OCR")

    # 5. HTML non dichiarato come ITEM_DOCUMENT -> fallback zip
    src = make_epub("fallback", ["Testo recuperato dallo zip anche senza item dichiarati."])
    fb = WORK / "fallback2.epub"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(fb, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".xhtml"):
                data = data.replace(b"application/xhtml+xml", b"text/plain")
            zout.writestr(item, data)
    try:
        doc = extract_document(fb)
        check("recuperato dallo zip" in doc.text, "fallback zip: testo recuperato")
    except ValueError:
        check(False, "fallback zip: estrazione fallita")

    print()
    if FAILED:
        print(f"=== {len(FAILED)} TEST FALLITI ===")
        for f in FAILED:
            print(" -", f)
        return 1
    print("=== TEST ESTRAZIONE EPUB SUPERATO ===")
    return 0


if __name__ == "__main__":
    code = main()
    shutil.rmtree(WORK, ignore_errors=True)
    raise SystemExit(code)
