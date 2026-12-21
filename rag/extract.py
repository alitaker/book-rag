"""Estrazione testo e metadati da PDF, EPUB (e TXT/MD come bonus).

L'obiettivo e' produrre una lista di `Section` con riferimenti verificabili
(pagina per i PDF, capitolo per gli EPUB) cosi' che ogni chunk possa citare
esattamente da dove proviene.
"""
from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, List, Optional

from .utils import normalize_for_hash, normalize_text, sha256_file, sha256_text, stable_id

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".epub", ".txt", ".md"}


@dataclass
class Section:
    text: str
    index: int
    page: Optional[int] = None
    chapter: Optional[str] = None
    chapter_index: Optional[int] = None


@dataclass
class Document:
    doc_id: str
    title: str
    author: Optional[str]
    doc_type: str
    source_path: str
    file_hash: str
    content_hash: str
    sections: List[Section] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())

    @property
    def n_chars(self) -> int:
        return sum(len(s.text) for s in self.sections)


class _HTMLTextExtractor(HTMLParser):
    """Estrae testo leggibile da HTML mantenendo i confini di blocco.

    Gestisce il markup malformato tipico degli EPUB convertiti: `<head>` non
    chiuso, `<script>`/`<style>` annidati, entita' non valide. Il vecchio
    contatore unico di "skip" si bloccava su un `<head>` senza chiusura e
    scartava l'intero body (testo estratto = 0).
    """

    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "blockquote", "pre", "table", "ul", "ol",
        "td", "th", "figcaption", "hr", "dd", "dt",
    }
    SKIP_TAGS = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._skip_stack: List[str] = []
        self._in_head = False

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag == "body":
            # il body chiude di fatto l'head, anche se manca </head>
            self._in_head = False
        elif tag == "head":
            self._in_head = True
        elif self._in_head and tag not in {"title", "meta", "link", "base", "style", "script"}:
            # head non chiuso e nessun <body>: il primo elemento di contenuto
            # chiude comunque la testata
            self._in_head = False
        if tag in self.SKIP_TAGS:
            self._skip_stack.append(tag)
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag.lower() in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "head":
            self._in_head = False
        if tag in self.SKIP_TAGS and self._skip_stack:
            # rimuove l'ultima occorrenza, non solo la cima (markup annidato)
            for i in range(len(self._skip_stack) - 1, -1, -1):
                if self._skip_stack[i] == tag:
                    del self._skip_stack[i]
                    break
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_head or self._skip_stack:
            return
        if data.strip():
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n\s*\n+", "\n\n", raw)
        return normalize_text(html.unescape(raw))


def html_to_text(markup: str) -> str:
    """HTML -> testo. Se il parser non cava nulla, usa uno strip regex."""
    if not markup:
        return ""
    parser = _HTMLTextExtractor()
    try:
        parser.feed(markup)
        parser.close()
        text = parser.text()
    except Exception as exc:  # noqa: BLE001
        log.debug("HTMLParser fallito (%s), uso fallback regex", exc)
        text = ""
    if len(text) >= 20:
        return text
    # fallback: rimuove script/style e tag, poi normalizza
    cleaned = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", markup)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return normalize_text(cleaned)


def _decode_bytes(data: bytes) -> str:
    """Decodifica un file XHTML provando le codifiche piu' comuni."""
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="ignore")


_HTML_SUFFIXES = (".xhtml", ".html", ".htm", ".xml")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".svg")


def _zip_html_entries(path: Path) -> List[tuple[str, bytes]]:
    """Legge direttamente dallo zip tutti i file HTML/XHTML (fallback)."""
    import zipfile

    entries: List[tuple[str, bytes]] = []
    try:
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                low = name.lower()
                if low.endswith(_HTML_SUFFIXES) and not low.startswith("meta-inf/"):
                    try:
                        entries.append((name, zf.read(name)))
                    except Exception:  # noqa: BLE001
                        continue
    except Exception as exc:  # noqa: BLE001
        log.debug("Lettura zip fallita per %s: %s", path, exc)
    return entries


def epub_diagnostics(path: Path) -> dict:
    """Raccoglie informazioni strutturali su un EPUB (per `rag inspect`)."""
    import zipfile

    info: dict = {"file": str(path), "size": path.stat().st_size if path.exists() else 0}
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"non e' uno zip valido: {exc}"
        return info

    info["zip_entries"] = len(names)
    info["html_files"] = [n for n in names if n.lower().endswith(_HTML_SUFFIXES)]
    info["image_files"] = [n for n in names if n.lower().endswith(_IMAGE_SUFFIXES)]
    info["has_encryption"] = any(n.lower().startswith("meta-inf/encryption") for n in names)
    info["has_container"] = "META-INF/container.xml" in names

    per_file = []
    total_chars = 0
    for name, data in _zip_html_entries(path):
        text = html_to_text(_decode_bytes(data))
        total_chars += len(text)
        per_file.append({"name": name, "bytes": len(data), "chars": len(text), "preview": text[:120]})
    info["per_file"] = per_file
    info["total_chars"] = total_chars
    info["looks_scanned"] = total_chars < 500 and len(info["image_files"]) > 0
    return info


def _clean_title(value: Optional[str], fallback: str) -> str:
    if not value:
        return fallback
    value = normalize_text(str(value))
    # alcuni PDF hanno titoli tipo "Microsoft Word - documento.docx"
    value = re.sub(r"^(Microsoft (Word|PowerPoint)|untitled)\s*[-–:]\s*", "", value, flags=re.I)
    if len(value) < 3 or value.lower() in {"untitled", "document", "senza titolo"}:
        return fallback
    return value


def _extract_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    meta = reader.metadata or {}
    title = _clean_title(getattr(meta, "title", None), path.stem.replace("_", " ").strip())
    author = getattr(meta, "author", None)
    sections: List[Section] = []
    warnings: List[str] = []

    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"pagina {i + 1}: {exc}")
            text = ""
        text = normalize_text(text)
        if text:
            sections.append(Section(text=text, index=len(sections), page=i + 1))

    if not sections:
        warnings.append("nessun testo estraibile: PDF scansionato? serve OCR")

    # molti PDF non hanno DC:Title: usa la prima riga della prima pagina se
    # sembra un titolo (corto, non una frase, poche parole).
    fallback_title = path.stem.replace("_", " ").strip()
    if title == fallback_title and sections and sections[0].page == 1:
        lines = [ln.strip() for ln in sections[0].text.split("\n") if ln.strip()]
        if lines:
            candidate = lines[0]
            words = candidate.split()
            if 3 <= len(candidate) <= 120 and len(words) <= 14 and not candidate.endswith((".", ":", ";")):
                title = candidate
                if not author and len(lines) > 1:
                    maybe_author = lines[1]
                    if 2 <= len(maybe_author.split()) <= 6 and not any(ch.isdigit() for ch in maybe_author):
                        author = maybe_author
                warnings.append("titolo inferito dalla prima pagina (metadati PDF assenti)")

    file_hash = sha256_file(path)
    content_hash = sha256_text(normalize_for_hash("\n".join(s.text for s in sections)))
    return Document(
        doc_id=stable_id("doc", file_hash),
        title=title,
        author=str(author).strip() if author else None,
        doc_type="pdf",
        source_path=str(path),
        file_hash=file_hash,
        content_hash=content_hash,
        sections=sections,
        metadata={"pages": len(reader.pages)},
        warnings=warnings,
    )


def _extract_epub(path: Path) -> Document:
    import ebooklib
    from ebooklib import epub

    warnings: List[str] = []
    book = None
    try:
        book = epub.read_epub(str(path), options={"ignore_ncx": True})
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"lettura ebooklib fallita ({exc}), provo a leggere lo zip")

    def _meta(field_name: str) -> Optional[str]:
        if book is None:
            return None
        try:
            values = book.get_metadata("DC", field_name)
            if values:
                return str(values[0][0])
        except Exception:  # noqa: BLE001
            pass
        return None

    title = _clean_title(_meta("title"), path.stem.replace("_", " ").strip())
    author = _meta("creator")

    # mappa href -> titolo capitolo dal TOC
    toc_titles: dict[str, str] = {}

    def walk_toc(items) -> None:  # noqa: ANN001
        for item in items:
            if isinstance(item, (list, tuple)):
                walk_toc(item)
            else:
                href = getattr(item, "href", None)
                name = getattr(item, "title", None)
                if href and name:
                    toc_titles[href.split("#")[0]] = normalize_text(name)

    if book is not None:
        try:
            walk_toc(book.toc)
        except Exception:  # noqa: BLE001
            pass

    def _build(candidates: List[tuple[str, bytes]]) -> List[Section]:
        out: List[Section] = []
        for name, raw in candidates:
            low = name.lower()
            if "nav" in low or "toc" in low or low.endswith("cover.xhtml"):
                continue
            try:
                text = html_to_text(_decode_bytes(raw))
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"{name}: {exc}")
                continue
            if len(text) < 20:
                continue
            chapter = toc_titles.get(name) or toc_titles.get(name.split("/")[-1])
            if not chapter:
                base = Path(name).stem
                chapter = None if re.fullmatch(r"(chapter|part|section|index)[_-]?\d*", base, re.I) else base
            out.append(
                Section(text=text, index=len(out), chapter=chapter, chapter_index=len(out))
            )
        return out

    # 1) tentativo con gli item dichiarati da ebooklib
    candidates: List[tuple[str, bytes]] = []
    if book is not None:
        try:
            for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                try:
                    candidates.append((item.get_name(), item.get_content()))
                except Exception:  # noqa: BLE001
                    continue
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"enumerazione item fallita: {exc}")

    sections = _build(candidates)

    # 2) fallback: leggi tutti gli HTML direttamente dallo zip
    if not sections:
        zip_entries = _zip_html_entries(path)
        if zip_entries:
            if candidates:
                warnings.append(
                    f"ebooklib ha restituito {len(candidates)} documenti senza testo utile; "
                    f"riletti {len(zip_entries)} file HTML dallo zip"
                )
            sections = _build(zip_entries)

    # 3) diagnosi esplicita se ancora nulla
    if not sections:
        diag = epub_diagnostics(path)
        n_html = len(diag.get("html_files", []))
        n_img = len(diag.get("image_files", []))
        total = diag.get("total_chars", 0)
        if diag.get("has_encryption"):
            raise ValueError(
                "EPUB protetto da DRM (META-INF/encryption.xml): il testo non e' estraibile. "
                "Rimuovi il DRM legalmente o usa una copia non protetta."
            )
        if n_html == 0:
            raise ValueError(
                f"EPUB senza file HTML/XHTML ({diag.get('zip_entries', 0)} voci nello zip). "
                "Il file potrebbe essere un EPUB malformato o un altro formato rinominato."
            )
        if total < 500 and n_img > 0:
            raise ValueError(
                f"EPUB composto da immagini scannerizzate ({n_img} immagini, {total} caratteri "
                f"di testo su {n_html} file HTML): serve OCR (es. ocrmypdf/tesseract) prima "
                "dell'ingestion."
            )
        raise ValueError(
            f"Nessun testo estratto da {path.name}: {n_html} file HTML, {total} caratteri "
            f"totali, {n_img} immagini. Verifica il file con `python -m rag inspect`."
        )

    file_hash = sha256_file(path)
    content_hash = sha256_text(normalize_for_hash("\n".join(s.text for s in sections)))
    return Document(
        doc_id=stable_id("doc", file_hash),
        title=title,
        author=author,
        doc_type="epub",
        source_path=str(path),
        file_hash=file_hash,
        content_hash=content_hash,
        sections=sections,
        metadata={"chapters": len(sections)},
        warnings=warnings,
    )


def _extract_plain(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = normalize_text(raw)
    # capitoli markdown
    sections: List[Section] = []
    if path.suffix.lower() == ".md":
        parts = re.split(r"(?m)^(#{1,3})\s+(.+)$", raw)
        if len(parts) > 1:
            buffer: List[str] = []
            current_title: Optional[str] = None
            for i in range(1, len(parts), 3):
                level, heading = parts[i], parts[i + 1]
                body = parts[i + 2] if i + 2 < len(parts) else ""
                if buffer and current_title is not None:
                    sections.append(
                        Section(text=normalize_text("\n".join(buffer)), index=len(sections), chapter=current_title)
                    )
                    buffer = []
                current_title = normalize_text(heading)
                buffer.append(body)
            if buffer:
                sections.append(
                    Section(text=normalize_text("\n".join(buffer)), index=len(sections), chapter=current_title)
                )
    if not sections and text:
        sections = [Section(text=text, index=0)]

    file_hash = sha256_file(path)
    content_hash = sha256_text(normalize_for_hash("\n".join(s.text for s in sections)))
    return Document(
        doc_id=stable_id("doc", file_hash),
        title=_clean_title(None, path.stem.replace("_", " ").strip()),
        author=None,
        doc_type=path.suffix.lower().lstrip("."),
        source_path=str(path),
        file_hash=file_hash,
        content_hash=content_hash,
        sections=sections,
    )


def extract_document(path: str | Path) -> Document:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Formato non supportato: {ext} (supportati: {sorted(SUPPORTED_EXTENSIONS)})")
    log.info("Estrazione %s", path.name)
    if ext == ".pdf":
        doc = _extract_pdf(path)
    elif ext == ".epub":
        doc = _extract_epub(path)
    else:
        doc = _extract_plain(path)
    if not doc.sections:
        detail = f" ({'; '.join(doc.warnings)})" if doc.warnings else ""
        raise ValueError(f"Nessun testo estratto da {path.name}{detail}")
    return doc


def discover_files(paths: Iterable[str | Path], recursive: bool = True) -> List[Path]:
    found: List[Path] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            found.extend(sorted(q for q in p.glob(pattern) if q.suffix.lower() in SUPPORTED_EXTENSIONS))
        elif p.is_file():
            found.append(p)
        else:
            log.warning("Percorso inesistente: %s", p)
    # dedup preservando l'ordine
    seen: set[str] = set()
    unique: List[Path] = []
    for p in found:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique
