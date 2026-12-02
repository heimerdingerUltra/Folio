"""Markdown and HTML files as the same typed blocks the PDF parser produces.

A PDF has to be reverse-engineered from glyph positions. Markdown and HTML
already state their structure, so parsing them is a matter of reading it
faithfully: headings with their level, paragraphs, lists, tables, code,
captions. The result is a :class:`ParsedDocument`, which the chunker, the
quality metrics and the exports take without knowing where it came from.

These formats have no pages: every block is on page 1.

Only the standard library is used. The Markdown reader covers the common
syntax (CommonMark headings, fenced code, pipe tables, lists, block quotes,
YAML front matter); it is not a full CommonMark implementation.
"""

from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from pdf_chunking.pdf_layout_extraction import (
    ParsedDocument,
    PdfExtractionConfig,
    PdfExtractionError,
    TextBlock,
    assign_section_paths,
    extract_pdf_document,
)
from pdf_chunking.text_normalization import normalize_pdf_text

#: File extension -> format, for every kind of document the pipeline reads.
DOCUMENT_FORMATS: dict[str, str] = {
    ".pdf": "pdf",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
}

_WHITESPACE_RE = re.compile(r"\s+")
_CHARSET_RE = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)

# ---------------------------------------------------------------- Markdown
_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*\n", re.DOTALL)
_FRONT_MATTER_TITLE_RE = re.compile(r"^title\s*:\s*(.+?)\s*$", re.MULTILINE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_ATX_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^ {0,3}(=+|-+)\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_RULE_RE = re.compile(r"^ {0,3}([-*_])(?:\s*\1){2,}\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+(.*)$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_IMAGE_ONLY_RE = re.compile(r"^\s*!\[([^\]]*)\]\([^)]*\)\s*$")
_INLINE_PATTERNS = (
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),  # image -> its alternative text
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),  # link -> its text
    (re.compile(r"\[([^\]]+)\]\[[^\]]*\]"), r"\1"),  # reference link -> its text
    (re.compile(r"\[\^[^\]]+\]"), ""),  # footnote reference
    (re.compile(r"<[^>\s][^>]*>"), ""),  # inline HTML tag
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # strong
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"\1"),  # emphasis with *
    (re.compile(r"(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])"), r"\1"),  # emphasis with _, not snake_case
    (re.compile(r"~~(.+?)~~"), r"\1"),  # strikethrough
    (re.compile(r"`+([^`]+)`+"), r"\1"),  # inline code
    (re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])"), r"\1"),  # backslash escape
)

# -------------------------------------------------------------------- HTML
_SKIPPED_ELEMENTS = frozenset(
    {"script", "style", "noscript", "template", "svg", "nav", "footer", "aside", "form", "button", "iframe"}
)
_HEADING_ELEMENTS = {f"h{level}": level for level in range(1, 7)}
_PARAGRAPH_BREAKS = frozenset(
    {"p", "div", "section", "article", "main", "header", "blockquote", "dl", "dt", "dd", "figure", "ul", "ol",
     "table", "pre", "hr", "address", "details", "summary"}
)  # fmt: skip


def read_text_file(path: Path) -> str:
    """Read a text document, whatever its encoding.

    Args:
        path: A Markdown or HTML file.

    Returns:
        The decoded text with Unix line endings. UTF-8 is tried first, then the
        charset an HTML ``<meta>`` tag declares, then Windows-1252.

    Raises:
        PdfExtractionError: If the file is missing, empty or binary.
    """
    if not path.is_file():
        raise PdfExtractionError(f"File not found: {path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise PdfExtractionError(f"File is empty: {path.name}")
    if b"\x00" in raw[:4096]:
        raise PdfExtractionError(f"Not a text file: {path.name}")
    declared = _CHARSET_RE.search(raw[:4096])
    for encoding in ("utf-8-sig", declared.group(1).decode("ascii") if declared else None, "cp1252"):
        if encoding:
            try:
                return raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
            except (UnicodeDecodeError, LookupError):
                continue
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _clean_inline_markdown(text: str) -> str:
    """Remove inline Markdown syntax and keep the words."""
    for pattern, replacement in _INLINE_PATTERNS:
        text = pattern.sub(replacement, text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _split_table_row(line: str) -> list[str]:
    """Cells of one Markdown table row."""
    cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [_clean_inline_markdown(cell) for cell in cells]


class _BlockList:
    """Blocks of a document under construction, in reading order."""

    def __init__(self) -> None:
        """Start with no block."""
        self.blocks: list[TextBlock] = []

    def add(self, text: str, block_type: str = "paragraph", heading_level: int = 0) -> None:
        """Append a block unless its text is empty once normalised."""
        lines = [normalize_pdf_text(line) for line in text.split("\n")]
        lines = [line for line in lines if line]
        if not lines:
            return
        order = float(len(self.blocks))
        self.blocks.append(
            TextBlock(
                text="\n".join(lines),
                block_type=block_type,
                page_number=1,
                bbox=(0.0, order, 0.0, order + 1.0),  # no geometry: the position is the reading order
                lines=lines,
                heading_level=heading_level,
            )
        )


def _finish_document(path: Path, blocks: list[TextBlock], declared_title: str, file_format: str) -> ParsedDocument:
    """Choose the title, assign section paths and count the blocks.

    When the document has exactly one level-1 heading and it comes first, that
    heading is the title: it becomes a ``title`` block, so sections start at
    the next level instead of all sitting under the title.
    """
    if not any(block.block_type != "heading" for block in blocks):
        raise PdfExtractionError(f"{path.name}: no text content found.")
    top_level = [index for index, block in enumerate(blocks) if block.block_type == "heading" and block.heading_level == 1]
    first_heading = next((index for index, block in enumerate(blocks) if block.block_type == "heading"), None)
    title = declared_title
    if len(top_level) == 1 and top_level[0] == first_heading:
        heading = blocks[top_level[0]]
        heading.block_type, heading.heading_level = "title", 0
        title = title or heading.text
    elif not title and top_level:
        title = blocks[top_level[0]].text
    assign_section_paths(blocks)
    stats: dict[str, Any] = {f"blocks_{kind}": count for kind, count in Counter(b.block_type for b in blocks).items()}
    stats.update(format=file_format, characters=sum(len(block.text) for block in blocks))
    return ParsedDocument(
        source_document=path.name,
        title=normalize_pdf_text(title) or path.stem.replace("_", " "),
        page_count=1,
        blocks=blocks,
        stats=stats,
    )


def extract_markdown_document(path: Path | str) -> ParsedDocument:
    """Parse a Markdown file into typed blocks.

    Args:
        path: The Markdown file.

    Returns:
        The document: headings with their level, paragraphs (a list is one
        paragraph with an item per line), pipe tables with one row per line
        and cells separated by `` | ``, fenced code and ``$$`` math as ``code``
        and ``equation`` blocks, stand-alone images as ``caption`` blocks
        holding their alternative text.

    Raises:
        PdfExtractionError: If the file is missing, empty, binary or has no text.
    """
    path = Path(path)
    source = read_text_file(path)
    declared_title = ""
    front_matter = _FRONT_MATTER_RE.match(source)
    if front_matter:
        found = _FRONT_MATTER_TITLE_RE.search(front_matter.group(1))
        declared_title = found.group(1).strip("\"'") if found else ""
        source = source[front_matter.end() :]
    lines = _HTML_COMMENT_RE.sub("", source).split("\n")

    out = _BlockList()
    paragraph: list[str] = []
    list_items: list[str] = []

    def flush() -> None:
        """Emit the paragraph or list being collected."""
        if paragraph:
            out.add(_clean_inline_markdown(" ".join(paragraph)))
            paragraph.clear()
        if list_items:
            out.add("\n".join(list_items))
            list_items.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        fence = _FENCE_RE.match(line)
        if fence:
            flush()
            marker = fence.group(1)
            body = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith(marker[0] * len(marker)):
                body.append(lines[index].rstrip())
                index += 1
            out.add("\n".join(body), "code")
        elif stripped.startswith("$$"):
            flush()
            body = [stripped[2:]]
            while not body[-1].rstrip().endswith("$$") and index + 1 < len(lines):
                index += 1
                body.append(lines[index].strip())
            out.add("\n".join(body).rstrip().removesuffix("$$"), "equation")
        # A line of dashes under a paragraph underlines a heading; on its own it is a rule.
        elif paragraph and not list_items and _SETEXT_UNDERLINE_RE.match(line):
            text = _clean_inline_markdown(" ".join(paragraph))
            paragraph.clear()
            out.add(text, "heading", 1 if stripped.startswith("=") else 2)
        elif not stripped or _RULE_RE.match(line):
            flush()
        elif heading := _ATX_HEADING_RE.match(line):
            flush()
            out.add(_clean_inline_markdown(heading.group(2)), "heading", len(heading.group(1)))
        elif "|" in line and index + 1 < len(lines) and _TABLE_SEPARATOR_RE.match(lines[index + 1]):
            flush()
            rows = [_split_table_row(line)]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(_split_table_row(lines[index]))
                index += 1
            index -= 1
            out.add("\n".join(" | ".join(row) for row in rows), "table")
        elif image := _IMAGE_ONLY_RE.match(line):
            flush()
            out.add(_clean_inline_markdown(image.group(1)), "caption")
        elif item := _LIST_ITEM_RE.match(line):
            if paragraph:
                flush()
            list_items.append(_clean_inline_markdown(item.group(1)))
        elif list_items and line.startswith((" ", "\t")):
            list_items[-1] += " " + _clean_inline_markdown(stripped)  # continuation of the item above
        else:
            if list_items:
                flush()
            paragraph.append(stripped.lstrip("> ").strip() if stripped.startswith(">") else stripped)
        index += 1
    flush()
    return _finish_document(path, out.blocks, declared_title, "markdown")


class _HtmlBlockParser(HTMLParser):
    """Collect the visible text of an HTML page as typed blocks."""

    def __init__(self) -> None:
        """Start outside any element."""
        super().__init__(convert_charrefs=True)
        self.out = _BlockList()
        self.title = ""
        self._text: list[str] = []
        self._skip_depth = 0
        self._in_title = False
        self._heading_level = 0
        self._pre_depth = 0
        self._caption_depth = 0
        self._list_items: list[str] = []
        self._in_item = False
        self._table_depth = 0
        self._rows: list[list[str]] = []
        self._cells: list[str] = []

    def _take_text(self) -> str:
        """Return and clear the text collected since the last block boundary."""
        text = "".join(self._text)
        self._text.clear()
        return text if self._pre_depth else _WHITESPACE_RE.sub(" ", text).strip()

    def _flush(self, block_type: str = "paragraph", heading_level: int = 0) -> None:
        """Emit the collected text as one block."""
        self.out.add(self._take_text(), block_type, heading_level)

    def _flush_list(self) -> None:
        """Emit the list items collected so far as one paragraph, one item per line."""
        if self._list_items:
            self.out.add("\n".join(self._list_items))
            self._list_items.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open an element: a block boundary ends the text collected so far."""
        if tag in _SKIPPED_ELEMENTS:
            self._skip_depth += 1
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        elif tag == "br":
            self._text.append("\n" if self._pre_depth else " ")
        elif tag == "img" and self._caption_depth == 0 and not self._table_depth:
            alternative = dict(attrs).get("alt") or ""
            if alternative.strip() and not "".join(self._text).strip():
                self.out.add(alternative, "caption")
        elif self._table_depth and tag in ("td", "th"):
            self._take_text()
        elif self._table_depth and tag == "tr":
            self._cells = []
        elif tag == "table":
            self._flush()
            self._flush_list()
            self._table_depth += 1
        elif self._table_depth:
            return  # inside a table, only rows and cells are boundaries
        elif tag in _HEADING_ELEMENTS:
            self._flush()
            self._flush_list()
            self._heading_level = _HEADING_ELEMENTS[tag]
        elif tag == "li":
            if self._in_item:  # an item left open, or a nested list item
                self._list_items.append(self._take_text())
            else:
                self._flush()
            self._in_item = True
        elif tag in ("figcaption", "caption"):
            self._flush()
            self._caption_depth += 1
        elif tag == "pre":
            self._flush()
            self._pre_depth += 1
        elif tag in _PARAGRAPH_BREAKS and not self._in_item:
            self._flush()
            if tag not in ("ul", "ol"):
                self._flush_list()

    def handle_endtag(self, tag: str) -> None:
        """Close an element and emit the block it delimits."""
        if tag in _SKIPPED_ELEMENTS:
            self._skip_depth = max(self._skip_depth - 1, 0)
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = False
        elif self._table_depth and tag in ("td", "th"):
            self._cells.append(self._take_text())
        elif self._table_depth and tag == "tr":
            if any(self._cells):
                self._rows.append(self._cells)
            self._cells = []
        elif tag == "caption" and self._table_depth:
            self._caption_depth = max(self._caption_depth - 1, 0)
            self.out.add(self._take_text(), "caption")
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if not self._table_depth:
                self.out.add("\n".join(" | ".join(row) for row in self._rows), "table")
                self._rows = []
                self._text.clear()
        elif self._table_depth:
            return
        elif tag in _HEADING_ELEMENTS:
            self._flush("heading", self._heading_level or _HEADING_ELEMENTS[tag])
            self._heading_level = 0
        elif tag == "li":
            if self._in_item:
                self._list_items.append(self._take_text())
                self._list_items = [item for item in self._list_items if item]
            self._in_item = False
        elif tag in ("ul", "ol"):
            if self._in_item:
                self._list_items.append(self._take_text())
                self._list_items = [item for item in self._list_items if item]
                self._in_item = False
            self._flush_list()
        elif tag == "figcaption":
            self._caption_depth = max(self._caption_depth - 1, 0)
            self._flush("caption")
        elif tag == "pre":
            self._flush("code")
            self._pre_depth = max(self._pre_depth - 1, 0)
        elif tag in _PARAGRAPH_BREAKS and not self._in_item:
            self._flush()

    def handle_data(self, data: str) -> None:
        """Collect visible text."""
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self._text.append(data)

    def close(self) -> None:
        """Emit whatever is left at the end of the page."""
        super().close()
        if self._in_item:
            self._list_items.append(self._take_text())
        self._flush_list()
        self._flush()


def extract_html_document(path: Path | str) -> ParsedDocument:
    """Parse an HTML page into typed blocks.

    Scripts, styles, navigation, footers, sidebars and forms are ignored.

    Args:
        path: The HTML file.

    Returns:
        The document: ``h1`` to ``h6`` as headings, block elements as
        paragraphs, a list as one paragraph with an item per line, a table
        with one row per line and cells separated by `` | ``, ``pre`` as
        ``code``, ``figcaption``, table ``caption`` and the alternative text
        of stand-alone images as ``caption`` blocks. The title is the
        ``<title>`` element, or else the first ``h1``.

    Raises:
        PdfExtractionError: If the file is missing, empty, binary or has no text.
    """
    path = Path(path)
    parser = _HtmlBlockParser()
    parser.feed(read_text_file(path))
    parser.close()
    return _finish_document(path, parser.out.blocks, _WHITESPACE_RE.sub(" ", parser.title).strip(), "html")


def extract_document(path: Path | str, config: PdfExtractionConfig | None = None) -> ParsedDocument:
    """Parse one document with the parser of its format.

    Args:
        path: A PDF, Markdown (``.md``, ``.markdown``) or HTML (``.html``, ``.htm``) file.
        config: PDF extraction options; ignored for the other formats.

    Returns:
        The parsed document.

    Raises:
        PdfExtractionError: If the format is not supported or the file cannot be parsed.
    """
    path = Path(path)
    file_format = DOCUMENT_FORMATS.get(path.suffix.lower())
    if file_format == "pdf":
        return extract_pdf_document(path, config)
    if file_format == "markdown":
        return extract_markdown_document(path)
    if file_format == "html":
        return extract_html_document(path)
    raise PdfExtractionError(
        f"Unsupported file type {path.suffix or '(none)'!r}: {path.name}. "
        f"Supported: {', '.join(sorted(DOCUMENT_FORMATS))}."
    )
