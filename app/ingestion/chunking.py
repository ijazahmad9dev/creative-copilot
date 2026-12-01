"""Chunking that preserves *where* text came from, so answers can cite it.

* PDF  -> chunks never span pages; locator is "p.N".
* Text -> locator is "lines A-B" (1-based); the nearest preceding Markdown heading is
  prepended to the chunk so a rule keeps its section context.
* Video chunks are built in `video.py` (locator is a timestamp range).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 900


@dataclass
class Chunk:
    text: str
    locator: str
    page: int | None = None


def _split_long(text: str, max_chars: int) -> list[str]:
    """Break an oversized block on line boundaries, then sentences, then hard-wrap."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    for unit in text.split("\n"):
        if len(unit) <= max_chars:
            parts.append(unit)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", unit):
            while len(sent) > max_chars:
                parts.append(sent[:max_chars])
                sent = sent[max_chars:]
            parts.append(sent)
    out, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) + 1 > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def _pack(blocks: list[tuple[str, int, int]], max_chars: int) -> list[tuple[str, int, int]]:
    """Greedily merge consecutive (text, start, end) blocks up to max_chars."""
    out: list[tuple[str, int, int]] = []
    cur: tuple[str, int, int] | None = None
    for text, s, e in blocks:
        if cur and len(cur[0]) + len(text) + 2 <= max_chars:
            cur = (cur[0] + "\n\n" + text, cur[1], e)
        else:
            if cur:
                out.append(cur)
            cur = (text, s, e)
    if cur:
        out.append(cur)
    return out


def chunk_pdf_pages(pages: list[tuple[int, str]], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, text in pages:
        text = text.strip()
        if not text:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        blocks = [(piece, page_no, page_no) for p in paras for piece in _split_long(p, max_chars)]
        chunks += [Chunk(t, f"p.{page_no}", page_no) for t, _, _ in _pack(blocks, max_chars)]
    return chunks


def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    lines = text.splitlines()
    blocks: list[tuple[str, int, int]] = []
    headings: list[tuple[int, str]] = []  # (line_no, heading) in order
    start, buf = None, []

    def flush(end: int) -> None:
        nonlocal start, buf
        if buf:
            para = "\n".join(buf).strip()
            if para:
                for piece in _split_long(para, max_chars):
                    blocks.append((piece, start, end))
        start, buf = None, []

    for no, line in enumerate(lines, start=1):
        if re.match(r"^#{1,6}\s+\S", line):
            headings.append((no, line.lstrip("# ").strip()))
        if line.strip():
            if start is None:
                start = no
            buf.append(line)
        else:
            flush(no - 1)
    flush(len(lines))

    def heading_for(line_no: int) -> str | None:
        h = None
        for n, title in headings:
            if n <= line_no:
                h = title
        return h

    chunks = []
    for t, s, e in _pack(blocks, max_chars):
        h = heading_for(s)
        if h and h not in t.split("\n", 1)[0]:
            t = f"[Section: {h}]\n{t}"
        chunks.append(Chunk(t, f"lines {s}-{e}" if s != e else f"line {s}"))
    return chunks
