"""Chunking con rispetto dei confini di frase e sovrapposizione controllata."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from .extract import Document, Section
from .utils import chunk_id, normalize_text, split_sentences

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    index: int
    page: Optional[int] = None
    chapter: Optional[str] = None
    chapter_index: Optional[int] = None
    char_start: int = 0
    char_end: int = 0
    # popolati in seguito
    context: Optional[str] = None
    contextual_text: Optional[str] = None
    topics: List[int] = field(default_factory=list)
    topic_weights: dict = field(default_factory=dict)

    def retrieval_text(self) -> str:
        """Testo usato per embedding/BM25: contesto + chunk (Contextual Retrieval)."""
        if self.context:
            return f"{self.context}\n\n{self.text}"
        return self.text


def _split_section(section: Section, size: int, overlap: int, respect_sentences: bool) -> List[tuple[str, int, int]]:
    text = normalize_text(section.text)
    if not text:
        return []
    if len(text) <= size:
        return [(text, 0, len(text))]

    units = split_sentences(text) if respect_sentences else [text]
    if respect_sentences and len(units) == 1:
        # frase unica enorme: fallback a split per parola
        words = text.split()
        units = []
        buf: List[str] = []
        for w in words:
            buf.append(w)
            if sum(len(x) + 1 for x in buf) >= size:
                units.append(" ".join(buf))
                buf = []
        if buf:
            units.append(" ".join(buf))

    pieces: List[tuple[str, int, int]] = []
    buf: List[str] = []
    buf_len = 0
    cursor = 0
    start = 0

    def flush() -> tuple[str, int, int]:
        nonlocal buf, buf_len, start
        chunk_text = " ".join(buf).strip()
        result = (chunk_text, start, start + len(chunk_text))
        # prepara la sovrapposizione: ultime frasi fino a `overlap` caratteri
        if overlap > 0 and buf:
            tail: List[str] = []
            tail_len = 0
            for sent in reversed(buf):
                if tail_len + len(sent) > overlap and tail:
                    break
                tail.insert(0, sent)
                tail_len += len(sent) + 1
            buf = tail
            buf_len = tail_len
            start = max(0, result[2] - tail_len)
        else:
            buf = []
            buf_len = 0
            start = result[2]
        return result

    for sent in units:
        sent_len = len(sent)
        if buf_len + sent_len + 1 > size and buf:
            pieces.append(flush())
        if not buf:
            start = cursor
        buf.append(sent)
        buf_len += sent_len + 1
        cursor += sent_len + 1

    if buf:
        chunk_text = " ".join(buf).strip()
        # evita di duplicare l'ultimo pezzo se e' solo sovrapposizione
        if not pieces or chunk_text not in pieces[-1][0]:
            pieces.append((chunk_text, start, start + len(chunk_text)))

    return pieces


def chunk_document(doc: Document, size: int = 1200, overlap: int = 200,
                   min_chars: int = 80, respect_sentences: bool = True) -> List[Chunk]:
    chunks: List[Chunk] = []
    seen: set[str] = set()
    for section in doc.sections:
        for text, c_start, c_end in _split_section(section, size, overlap, respect_sentences):
            text = text.strip()
            if len(text) < min_chars:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=chunk_id(doc.doc_id, idx, text),
                    doc_id=doc.doc_id,
                    text=text,
                    index=idx,
                    page=section.page,
                    chapter=section.chapter,
                    chapter_index=section.chapter_index,
                    char_start=c_start,
                    char_end=c_end,
                )
            )
    return chunks
