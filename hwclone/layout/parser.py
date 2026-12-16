"""Markdown-ish document parser (PLAN §3.6 / §4).

Supported: ATX headings, paragraphs (soft line breaks joined), list items (one paragraph each),
inline ``$...$`` math (``\\$`` is a literal dollar), display ``$$...$$`` (may span lines),
fenced ```circuit / ```plot / ```drawing blocks, ``---pagebreak---`` / ``\\newpage``.
``**bold**``, ``*em*`` and inline backticks are stripped: handwriting has no bold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class TextRun:
    text: str


@dataclass
class MathRun:
    latex: str


Run = TextRun | MathRun


@dataclass
class Heading:
    level: int
    runs: list[Run]


@dataclass
class Paragraph:
    runs: list[Run]


@dataclass
class MathBlock:
    latex: str


@dataclass
class CircuitBlock:
    src: str


@dataclass
class PlotBlock:
    src: str


@dataclass
class DrawingBlock:
    src: str


@dataclass
class PageBreak:
    pass


Block = Heading | Paragraph | MathBlock | CircuitBlock | PlotBlock | DrawingBlock | PageBreak


@dataclass
class Document:
    blocks: list[Block] = field(default_factory=list)


_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*```\s*(\w*)\s*$")
_LIST = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+(.*)$")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EM = re.compile(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])")
_PAGEBREAKS = {"---pagebreak---", "\\newpage", "\\pagebreak"}


def _strip_markup(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = _BOLD.sub(lambda m: m.group(2), text)
    text = _EM.sub(lambda m: m.group(1), text)
    return text.replace("**", "")


def parse_inline(text: str) -> list[Run]:
    """Split a paragraph string into text and math runs."""
    runs: list[Run] = []
    buf: list[str] = []
    i, n = 0, len(text)

    def flush() -> None:
        if buf:
            s = _strip_markup("".join(buf))
            if s:
                runs.append(TextRun(s))
            buf.clear()

    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if c == "$" and i + 1 < n and not text[i + 1].isspace() and text[i + 1] != "$":
            # find closing unescaped $, preceded by non-space, not followed by a digit
            j = i + 1
            end = -1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "$":
                    if not text[j - 1].isspace() and not (j + 1 < n and text[j + 1].isdigit()):
                        end = j
                    break
                j += 1
            if end > 0:
                flush()
                runs.append(MathRun(text[i + 1 : end].strip()))
                i = end + 1
                continue
        buf.append(c)
        i += 1
    flush()
    return runs


def parse_document(text: str) -> Document:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    para: list[str] = []

    def flush_para() -> None:
        if para:
            joined = " ".join(s.strip() for s in para).strip()
            para.clear()
            if joined:
                runs = parse_inline(joined)
                if runs:
                    blocks.append(Paragraph(runs))

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        m = _FENCE.match(line)
        if m:
            flush_para()
            lang = m.group(1).lower()
            body: list[str] = []
            i += 1
            while i < n and not _FENCE.match(lines[i]):
                body.append(lines[i])
                i += 1
            i += 1  # closing fence (or EOF)
            src = "\n".join(body).strip("\n")
            if lang == "circuit":
                blocks.append(CircuitBlock(src))
            elif lang == "plot":
                blocks.append(PlotBlock(src))
            elif lang in {"drawing", "svg"}:
                if lang == "svg" and not src.lstrip().startswith("<"):
                    raise ValueError("Paste an <svg> document inside the svg block.")
                blocks.append(DrawingBlock(src))
            elif src.strip():
                blocks.append(Paragraph([TextRun(" ".join(s.strip() for s in body if s.strip()))]))
            continue

        if stripped in _PAGEBREAKS:
            flush_para()
            blocks.append(PageBreak())
            i += 1
            continue

        if stripped.startswith("$$"):
            flush_para()
            rest = stripped[2:]
            if "$$" in rest:
                blocks.append(MathBlock(rest.split("$$", 1)[0].strip()))
                i += 1
                continue
            body = [rest]
            i += 1
            while i < n and "$$" not in lines[i]:
                body.append(lines[i])
                i += 1
            if i < n:
                body.append(lines[i].split("$$", 1)[0])
                i += 1
            blocks.append(MathBlock(" ".join(s.strip() for s in body).strip()))
            continue

        if not stripped:
            flush_para()
            i += 1
            continue

        m = _HEADING.match(line)
        if m:
            flush_para()
            blocks.append(Heading(len(m.group(1)), parse_inline(m.group(2))))
            i += 1
            continue

        m = _LIST.match(line)
        if m and not stripped.startswith("**"):
            flush_para()
            para.append("- " + m.group(1))
            i += 1
            # continuation lines (indented, non-blank, not another construct)
            while (
                i < n
                and lines[i].startswith((" ", "\t"))
                and lines[i].strip()
                and not _LIST.match(lines[i])
            ):
                para.append(lines[i])
                i += 1
            flush_para()
            continue

        para.append(line)
        i += 1
    flush_para()
    return Document(blocks)
