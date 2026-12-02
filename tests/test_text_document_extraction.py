"""Markdown and HTML inputs: parsing, and the pipeline over a folder of mixed formats."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pdf_chunking import command_line
from pdf_chunking.chunk_record_schema import ChunkRecord
from pdf_chunking.chunking_pipeline import find_input_documents
from pdf_chunking.pdf_layout_extraction import PdfExtractionError
from pdf_chunking.text_document_extraction import (
    extract_document,
    extract_html_document,
    extract_markdown_document,
    read_text_file,
)

MARKDOWN = """---
title: "Field Notes"
author: someone
---

# Field Notes

An opening paragraph with **bold**, _emphasis_, `code`, a [link](https://example.org)
and a snake_case_name that must stay intact.

## Setup

Install it first:

```bash
pip install thing
thing --run
```

- first item
- second item
  continued on the next line
1. numbered item

| Name | Value |
|------|------:|
| alpha | 1 |
| beta \\| gamma | 2 |

![Figure 1: the system](diagram.png)

Results
-------

<!-- a comment that must disappear -->
> A quoted line.

$$
E = mc^2
$$
"""

HTML = """<!DOCTYPE html>
<html><head><title>Quarterly  Report</title><style>p { color: red; }</style>
<script>var hidden = "do not read";</script></head>
<body>
<nav><a href="/">Home</a> <a href="/about">About</a></nav>
<h1>Quarterly Report</h1>
<p>Revenue grew by 12&nbsp;% <b>year over year</b>.<br>Costs were flat.</p>
<h2>Details</h2>
<ul><li>North: up</li><li>South: <em>down</em></li></ul>
<table><caption>Table 1: Regions</caption>
<tr><th>Region</th><th>Change</th></tr>
<tr><td>North</td><td>+4</td></tr>
</table>
<pre>line one
  line two</pre>
<figure><img src="chart.png" alt="A chart"><figcaption>Figure 1: Revenue by region.</figcaption></figure>
<div>Loose text in a div.</div>
<footer>Copyright notice</footer>
</body></html>
"""


def blocks_of(document, kind: str) -> list[str]:
    return [block.text for block in document.blocks if block.block_type == kind]


class TestMarkdown:
    @pytest.fixture
    def document(self, tmp_path: Path):
        path = tmp_path / "notes.md"
        path.write_text(MARKDOWN, encoding="utf-8")
        return extract_markdown_document(path)

    def test_title_comes_from_the_front_matter_and_the_single_h1_is_not_a_section(self, document) -> None:
        assert document.title == "Field Notes" and document.page_count == 1
        assert blocks_of(document, "title") == ["Field Notes"]
        assert blocks_of(document, "heading") == ["Setup", "Results"]

    def test_inline_syntax_is_removed_and_words_are_kept(self, document) -> None:
        opening = blocks_of(document, "paragraph")[0]
        assert opening == (
            "An opening paragraph with bold, emphasis, code, a link and a snake_case_name that must stay intact."
        )

    def test_code_and_math_keep_their_lines(self, document) -> None:
        assert blocks_of(document, "code") == ["pip install thing\nthing --run"]
        assert blocks_of(document, "equation") == ["E = mc^2"]

    def test_a_list_is_one_paragraph_with_an_item_per_line(self, document) -> None:
        assert "first item\nsecond item continued on the next line\nnumbered item" in blocks_of(document, "paragraph")

    def test_a_table_has_one_row_per_line_without_the_separator(self, document) -> None:
        assert blocks_of(document, "table") == ["Name | Value\nalpha | 1\nbeta | gamma | 2"]

    def test_images_comments_and_quotes(self, document) -> None:
        assert blocks_of(document, "caption") == ["Figure 1: the system"]
        text = " ".join(block.text for block in document.blocks)
        assert "comment" not in text and "A quoted line." in blocks_of(document, "paragraph")

    def test_blocks_carry_their_section(self, document) -> None:
        by_text = {block.text: block.section_path for block in document.blocks}
        assert by_text["pip install thing\nthing --run"] == ("Setup",)
        assert by_text["A quoted line."] == ("Results",)

    def test_several_top_level_headings_stay_sections(self, tmp_path: Path) -> None:
        path = tmp_path / "two.md"
        path.write_text("# One\n\ntext one.\n\n# Two\n\ntext two.\n", encoding="utf-8")
        document = extract_markdown_document(path)
        assert document.title == "One" and blocks_of(document, "heading") == ["One", "Two"]


class TestHtml:
    @pytest.fixture
    def document(self, tmp_path: Path):
        path = tmp_path / "report.html"
        path.write_text(HTML, encoding="utf-8")
        return extract_html_document(path)

    def test_title_and_headings(self, document) -> None:
        assert document.title == "Quarterly Report"
        assert blocks_of(document, "title") == ["Quarterly Report"] and blocks_of(document, "heading") == ["Details"]

    def test_scripts_styles_navigation_and_footer_are_ignored(self, document) -> None:
        text = " ".join(block.text for block in document.blocks)
        for hidden in ("do not read", "color: red", "Home", "About", "Copyright"):
            assert hidden not in text

    def test_paragraphs_entities_and_line_breaks(self, document) -> None:
        paragraphs = blocks_of(document, "paragraph")
        assert "Revenue grew by 12 % year over year. Costs were flat." in paragraphs
        assert "Loose text in a div." in paragraphs

    def test_list_table_code_and_captions(self, document) -> None:
        assert "North: up\nSouth: down" in blocks_of(document, "paragraph")
        assert blocks_of(document, "table") == ["Region | Change\nNorth | +4"]
        assert blocks_of(document, "code") == ["line one\nline two"]
        assert blocks_of(document, "caption") == ["Table 1: Regions", "A chart", "Figure 1: Revenue by region."]

    def test_declared_charset_is_used(self, tmp_path: Path) -> None:
        path = tmp_path / "latin.html"
        path.write_bytes('<html><head><meta charset="iso-8859-1"></head><body><p>Café crème.</p></body></html>'.encode("latin-1"))
        assert blocks_of(extract_html_document(path), "paragraph") == ["Café crème."]


class TestErrors:
    def test_empty_binary_and_textless_files_are_rejected(self, tmp_path: Path) -> None:
        empty, binary, bare = tmp_path / "empty.md", tmp_path / "binary.html", tmp_path / "bare.html"
        empty.write_text("  \n", encoding="utf-8")
        binary.write_bytes(b"\x00\x01\x02 not text")
        bare.write_text("<html><body><script>x()</script></body></html>", encoding="utf-8")
        with pytest.raises(PdfExtractionError, match="empty"):
            read_text_file(empty)
        with pytest.raises(PdfExtractionError, match="Not a text file"):
            extract_html_document(binary)
        with pytest.raises(PdfExtractionError, match="no text content"):
            extract_html_document(bare)

    def test_unsupported_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "notes.txt"
        path.write_text("plain text", encoding="utf-8")
        with pytest.raises(PdfExtractionError, match="Unsupported file type"):
            extract_document(path)


class TestMixedFolder:
    @pytest.fixture
    def folder(self, tmp_path: Path, simple_pdf: Path) -> Path:
        folder = tmp_path / "documents"
        folder.mkdir()
        shutil.copy(simple_pdf, folder / "paper.pdf")
        (folder / "notes.md").write_text(MARKDOWN, encoding="utf-8")
        (folder / "report.HTML").write_text(HTML, encoding="utf-8")
        (folder / "ignored.txt").write_text("not a supported format", encoding="utf-8")
        return folder

    @staticmethod
    def run(*args: object) -> int:
        return command_line.main([str(a) for a in args] + ["--table-detection", "heuristic", "--log-level", "ERROR"])

    def test_supported_formats_are_found_whatever_the_case_of_the_extension(self, folder: Path) -> None:
        assert [path.name for path in find_input_documents(folder)] == ["notes.md", "paper.pdf", "report.HTML"]

    def test_one_dataset_for_all_formats(self, folder: Path, tmp_path: Path) -> None:
        output = tmp_path / "results.json"
        assert self.run("--input", folder, "--output", output, "--export-structure") == 0
        records = json.loads(output.read_text(encoding="utf-8"))
        for record in records:
            ChunkRecord.model_validate(record)
        assert {record["source_document"] for record in records} == {"notes.md", "paper.pdf", "report.HTML"}
        markdown = [record for record in records if record["source_document"] == "notes.md"]
        assert {record["page_number"] for record in markdown} == {1}
        assert any(record["content_type"] == "table" for record in markdown)
        assert any(record["section"] == "Setup" and "pip install thing" in record["chunk_text"] for record in markdown)

        report = json.loads((tmp_path / "results.run_report.json").read_text(encoding="utf-8"))
        assert {entry["source_document"]: entry["format"] for entry in report["documents"]} == {
            "notes.md": "markdown", "paper.pdf": "pdf", "report.HTML": "html",
        }  # fmt: skip
        assert (tmp_path / "results.documents" / "notes.md").read_text(encoding="utf-8").startswith("# Field Notes")

    def test_two_files_with_the_same_stem_do_not_share_chunk_ids(self, folder: Path, tmp_path: Path) -> None:
        (folder / "paper.md").write_text("# Paper\n\nSame stem as the PDF.\n", encoding="utf-8")
        output = tmp_path / "results.json"
        assert self.run("--input", folder, "--output", output) == 1  # partial: one file is refused
        records = json.loads(output.read_text(encoding="utf-8"))
        assert len({record["chunk_id"] for record in records}) == len(records)
        report = json.loads((tmp_path / "results.run_report.json").read_text(encoding="utf-8"))
        refused = [entry for entry in report["documents"] if entry["status"] != "ok"]
        assert [entry["source_document"] for entry in refused] == ["paper.pdf"] and "same chunk ids" in refused[0]["error"]
