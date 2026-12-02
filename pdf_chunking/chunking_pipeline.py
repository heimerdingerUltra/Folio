"""Fluent pipeline: PDFs -> validated chunk dataset -> run report -> dashboard.

Each stage returns the pipeline itself, so a run reads as the list of its
steps (see ``command_line``). Stages only fill attributes; nothing is hidden in
module state, which keeps every stage testable on its own.
"""

from __future__ import annotations

import logging
import platform
import time
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import pymupdf

from pdf_chunking import __version__
from pdf_chunking.chunk_dataset_export import write_chunk_dataset, write_json_file
from pdf_chunking.chunk_quality_metrics import compute_chunk_quality_report, summarize_token_lengths
from pdf_chunking.chunk_record_schema import ChunkRecord, validate_chunk_dataset
from pdf_chunking.chunking_strategies import ChunkingConfig, chunk_parsed_document, slugify_document_name
from pdf_chunking.document_structure import export_structured_document
from pdf_chunking.opendataloader_extraction import extract_pdf_documents_with_opendataloader
from pdf_chunking.pdf_layout_extraction import (
    NoTextLayerError,
    ParsedDocument,
    PdfExtractionConfig,
    PdfExtractionError,
    extract_pdf_document,
)
from pdf_chunking.performance_dashboard import write_performance_dashboard
from pdf_chunking.text_document_extraction import DOCUMENT_FORMATS, extract_document

logger = logging.getLogger(__name__)

EXIT_CODE_BY_STATUS = {"success": 0, "partial": 1, "failed": 2}
_REPORTED_PACKAGES = ("pymupdf", "pymupdf-layout", "rapidocr", "opendataloader-pdf", "pydantic", "tiktoken", "scikit-learn")

PdfParser = Literal["pymupdf", "opendataloader"]


@dataclass(frozen=True)
class ChunkingPipelineConfig:
    """Everything needed to reproduce a run.

    Attributes:
        input_path: Folder of documents (PDF, Markdown, HTML), or a single file.
        output_path: Chunk dataset (``.json``, ``.jsonl`` or ``.csv``).
        pdf_parser: ``pymupdf`` (this repository's layout logic) or
            ``opendataloader`` (OpenDataLoader PDF, needs Java).
        extraction: PDF extraction options (``pymupdf`` parser only).
        chunking: Chunking options.
        benchmark_against_fixed_windows: Also chunk with the naive baseline,
            score it, and export it for the retrieval benchmark.
        export_structure: Also write, per document, its section tree (JSON),
            a Markdown rendering and its figures as images.
        workers: Processes used to parse PDFs (``pymupdf`` parser only).
    """

    input_path: Path
    output_path: Path
    pdf_parser: PdfParser = "pymupdf"
    extraction: PdfExtractionConfig = field(default_factory=PdfExtractionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    benchmark_against_fixed_windows: bool = False
    export_structure: bool = False
    workers: int = 1

    def _sibling(self, suffix: str) -> Path:
        """A path next to the output file, with ``suffix`` appended to its stem."""
        return self.output_path.with_name(self.output_path.stem + suffix)

    @property
    def run_report_path(self) -> Path:
        """Where the JSON run report is written."""
        return self._sibling(".run_report.json")

    @property
    def dashboard_path(self) -> Path:
        """Where the HTML dashboard is written."""
        return self._sibling(".dashboard.html")

    @property
    def structured_documents_dir(self) -> Path:
        """Folder of the per-document structure, Markdown and figure images."""
        return self._sibling(".documents")

    @property
    def fixed_window_baseline_path(self) -> Path:
        """Where the fixed-window baseline dataset is written."""
        return self._sibling(".fixed_window_baseline" + self.output_path.suffix)


def find_input_documents(input_path: Path) -> list[Path]:
    """List the documents under ``input_path`` (a folder or one file), sorted.

    Args:
        input_path: A folder, searched without recursion for files whose extension is one of
            :data:`~pdf_chunking.text_document_extraction.DOCUMENT_FORMATS` (PDF, Markdown,
            HTML; case-insensitive), or a single file, returned as is whatever its extension.

    Returns:
        The document paths, sorted by file name without regard to case.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
    """
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    return sorted(
        (path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in DOCUMENT_FORMATS),
        key=lambda path: path.name.lower(),
    )


#: Former name, from when the pipeline read PDFs only.
find_pdf_files = find_input_documents


def _installed_version(package: str) -> str:
    """Installed version of ``package``, or ``"not installed"``."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _drain_mupdf_warnings() -> list[str]:
    """MuPDF buffers its repair messages; collect them for the report."""
    try:
        text = pymupdf.TOOLS.mupdf_warnings()
    except Exception:  # noqa: BLE001 - diagnostic only
        return []
    return sorted({line.strip() for line in text.splitlines() if line.strip()})[:10]


def _extract_and_time(path: Path, config: PdfExtractionConfig) -> tuple[ParsedDocument | PdfExtractionError, float]:
    """Parse one document in a worker process; errors are returned, not raised."""
    started = time.perf_counter()
    try:
        result: ParsedDocument | PdfExtractionError = extract_document(path, config)
    except PdfExtractionError as error:
        result = error
    except Exception as error:  # noqa: BLE001 - must cross the process boundary as a plain error
        result = PdfExtractionError(f"Unexpected {type(error).__name__}: {error}")
    return result, time.perf_counter() - started


class ChunkingPipeline:
    """PDF folder -> chunk dataset, one chainable stage at a time.

    Example:
        >>> ChunkingPipeline(config).discover_pdfs().extract_documents().chunk_documents()
    """

    def __init__(self, config: ChunkingPipelineConfig) -> None:
        """Create a pipeline with empty state; stages fill it in order."""
        self.config = config
        self.started_at = datetime.now(timezone.utc)
        self._clock = time.perf_counter()
        self.pdf_paths: list[Path] = []
        self.document_reports: list[dict[str, Any]] = []
        self.parsed_documents: list[ParsedDocument] = []
        self.chunks: list[ChunkRecord] = []
        self.validation: dict[str, Any] = {}
        self.quality: dict[str, Any] = {}
        self.fixed_window_quality: dict[str, Any] | None = None
        self.run_report: dict[str, Any] = {}

    # ------------------------------------------------------------- stages

    def discover_pdfs(self) -> ChunkingPipeline:
        """Find the PDFs to process."""
        self.pdf_paths = find_input_documents(self.config.input_path)
        by_format = Counter(DOCUMENT_FORMATS.get(path.suffix.lower(), "other") for path in self.pdf_paths)
        logger.info(
            "Found %d document(s) in %s (%s)",
            len(self.pdf_paths),
            self.config.input_path,
            ", ".join(f"{count} {name}" for name, count in sorted(by_format.items())) or "none",
        )
        return self

    def extract_documents(self) -> ChunkingPipeline:
        """Parse every document; a bad file is recorded and skipped, never fatal.

        Chunk ids are built from the file name without its extension, so two
        files that differ only by extension (``report.pdf``, ``report.md``)
        would produce the same ids: the second one is reported and skipped.
        """
        # MuPDF would otherwise print repair messages straight to stderr.
        pymupdf.TOOLS.mupdf_display_errors(False)
        pymupdf.TOOLS.mupdf_display_warnings(False)
        precomputed = self._extract_batch_with_opendataloader() or self._extract_in_parallel()
        first_with_slug: dict[str, str] = {}
        for path in self.pdf_paths:
            entry: dict[str, Any] = {"source_document": path.name, "status": "ok", "error": None}
            entry["format"] = DOCUMENT_FORMATS.get(path.suffix.lower(), "unsupported")
            started = time.perf_counter()
            seconds_elsewhere = 0.0
            try:
                same_ids_as = first_with_slug.setdefault(slugify_document_name(path.name), path.name)
                if same_ids_as != path.name:
                    raise PdfExtractionError(
                        f"{path.name} would get the same chunk ids as {same_ids_as}; rename one of them."
                    )
                if precomputed is None or path.name not in precomputed:
                    document = extract_document(path, self.config.extraction)
                else:
                    result, seconds_elsewhere = precomputed[path.name]
                    if isinstance(result, PdfExtractionError):
                        raise result
                    document = result
            except NoTextLayerError as error:
                entry.update(status="no_text_layer", error=str(error))
            except PdfExtractionError as error:
                entry.update(status="failed", error=str(error))
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the batch
                entry.update(status="failed", error=f"Unexpected {type(error).__name__}: {error}")
                logger.debug("Traceback for %s", path.name, exc_info=True)
            else:
                self.parsed_documents.append(document)
                entry.update(
                    title=document.title,
                    pages=document.page_count,
                    extraction=document.stats,
                    warnings=document.warnings,
                )
            entry["extraction_seconds"] = round(time.perf_counter() - started + seconds_elsewhere, 3)
            if parser_warnings := _drain_mupdf_warnings():
                entry["parser_warnings"] = parser_warnings
            if entry["status"] != "ok":
                logger.error("%s: %s", path.name, entry["error"])
            self.document_reports.append(entry)
        return self

    def _extract_in_parallel(self) -> dict[str, tuple[ParsedDocument | PdfExtractionError, float]] | None:
        """Parse the documents in worker processes; ``None`` when one process is enough.

        The largest files are submitted first so that they do not end up
        queued behind each other. Results are keyed by file name: the order
        of the dataset does not depend on which worker finishes first.
        """
        workers = min(self.config.workers, len(self.pdf_paths))
        if self.config.pdf_parser != "pymupdf" or workers < 2:
            return None
        largest_first = sorted(self.pdf_paths, key=lambda path: -path.stat().st_size)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {path.name: pool.submit(_extract_and_time, path, self.config.extraction) for path in largest_first}
            return {name: future.result() for name, future in futures.items()}

    def _extract_batch_with_opendataloader(
        self,
    ) -> dict[str, tuple[ParsedDocument | PdfExtractionError, float]] | None:
        """Parse all PDFs in one JVM run; ``None`` when the PyMuPDF parser is selected.

        Markdown and HTML files are not sent to OpenDataLoader; they are
        parsed by their own readers whatever the PDF parser.
        """
        pdf_paths = [path for path in self.pdf_paths if path.suffix.lower() == ".pdf"]
        if self.config.pdf_parser != "opendataloader" or not pdf_paths:
            return None
        started = time.perf_counter()
        try:
            # 'cluster' recovered 9 tables with text against 3 for the default method
            # (benchmarks/opendataloader_comparison.json).
            results = extract_pdf_documents_with_opendataloader(pdf_paths, table_method="cluster")
        except PdfExtractionError as error:  # backend unavailable: every file fails the same way
            results = {path.name: error for path in pdf_paths}
        # The JVM start is shared by the batch; spread it so per-file timings add up.
        seconds_per_pdf = (time.perf_counter() - started) / len(pdf_paths)
        return {name: (result, seconds_per_pdf) for name, result in results.items()}

    def chunk_documents(self) -> ChunkingPipeline:
        """Chunk every parsed document with the configured strategy."""
        entries = {entry["source_document"]: entry for entry in self.document_reports}
        for document in self.parsed_documents:
            entry = entries[document.source_document]
            started = time.perf_counter()
            try:
                chunks, rejected = chunk_parsed_document(document, self.config.chunking)
            except Exception as error:  # noqa: BLE001 - keep the other documents
                entry.update(status="failed", error=f"Chunking failed: {type(error).__name__}: {error}")
                logger.error("%s: %s", document.source_document, entry["error"])
                continue
            self.chunks.extend(chunks)
            entry.update(
                chunking_seconds=round(time.perf_counter() - started, 3),
                chunks=len(chunks),
                chunks_rejected_by_validation=rejected,
                token_length=summarize_token_lengths([chunk.token_count for chunk in chunks]),
            )
            logger.info(
                "%-32s %3d pages -> %4d chunks  (extract %.1fs, chunk %.2fs)",
                document.source_document,
                document.page_count,
                len(chunks),
                entry["extraction_seconds"],
                entry["chunking_seconds"],
            )
            for warning in document.warnings:
                logger.warning("%s: %s", document.source_document, warning)
        return self

    def validate_chunks(self) -> ChunkingPipeline:
        """Check ids, indices and the token budget across the whole dataset."""
        self.validation = validate_chunk_dataset(self.chunks, max_tokens=self.config.chunking.max_tokens)
        if not self.validation["is_valid"]:
            logger.warning("Dataset validation found problems: %s", self.validation["errors"][:3])
        return self

    def measure_chunk_quality(self) -> ChunkingPipeline:
        """Compute size, boundary, table and cohesion metrics."""
        chunking = self.config.chunking
        self.quality = compute_chunk_quality_report(
            self.parsed_documents, self.chunks, chunking.min_tokens, chunking.max_tokens
        )
        return self

    def benchmark_against_fixed_windows(self) -> ChunkingPipeline:
        """Score and export the naive fixed-window baseline (if enabled)."""
        if not self.config.benchmark_against_fixed_windows or not self.parsed_documents:
            return self
        baseline = replace(self.config.chunking, strategy="fixed")
        baseline_chunks = [
            chunk
            for document in self.parsed_documents
            for chunk in chunk_parsed_document(document, baseline)[0]
        ]
        self.fixed_window_quality = compute_chunk_quality_report(
            self.parsed_documents, baseline_chunks, baseline.min_tokens, baseline.max_tokens
        )
        write_chunk_dataset(baseline_chunks, self.config.fixed_window_baseline_path)
        logger.info("Wrote %d baseline chunks to %s", len(baseline_chunks), self.config.fixed_window_baseline_path)
        return self

    def export_structured_documents(self) -> ChunkingPipeline:
        """Write the section tree, Markdown and figure images of each document (if enabled)."""
        if not self.config.export_structure:
            return self
        paths = {path.name: path for path in self.pdf_paths}
        entries = {entry["source_document"]: entry for entry in self.document_reports}
        for document in self.parsed_documents:
            try:
                entries[document.source_document]["structured_export"] = export_structured_document(
                    paths[document.source_document], document, self.config.structured_documents_dir
                )
            except Exception as error:  # noqa: BLE001 - an optional export must not fail the run
                logger.warning("%s: structured export failed: %s", document.source_document, error)
        logger.info("Wrote structured documents to %s", self.config.structured_documents_dir)
        return self

    def export_chunk_dataset(self) -> ChunkingPipeline:
        """Write the chunks in the format given by the output extension."""
        if self.chunks:
            path = write_chunk_dataset(self.chunks, self.config.output_path)
            logger.info("Wrote %d chunks to %s", len(self.chunks), path)
        else:
            logger.error("No chunks produced; nothing written to %s", self.config.output_path)
        return self

    def write_run_report(self) -> ChunkingPipeline:
        """Write the JSON run report: config, timings, quality, errors."""
        duration = time.perf_counter() - self._clock
        failed = [entry for entry in self.document_reports if entry["status"] != "ok"]
        pages = sum(entry.get("pages", 0) for entry in self.document_reports)
        extraction_seconds = sum(entry.get("extraction_seconds", 0) for entry in self.document_reports)
        chunking_seconds = sum(entry.get("chunking_seconds", 0) for entry in self.document_reports)
        processing_seconds = extraction_seconds + chunking_seconds
        self.run_report = {
            "run": {
                "run_id": uuid.uuid4().hex[:12],
                "status": self.status,
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "duration_seconds": round(duration, 3),
                "output_file": str(self.config.output_path) if self.chunks else None,
            },
            "config": {
                "input_path": str(self.config.input_path),
                "output_path": str(self.config.output_path),
                "pdf_parser": self.config.pdf_parser,
                "extraction": asdict(self.config.extraction),
                "chunking": asdict(self.config.chunking),
            },
            "environment": {
                "pipeline": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                **{package: _installed_version(package) for package in _REPORTED_PACKAGES},
            },
            "summary": {
                "documents_found": len(self.pdf_paths),
                "documents_processed": len(self.parsed_documents),
                "documents_failed": len(failed),
                "error_rate": round(len(failed) / len(self.pdf_paths), 3) if self.pdf_paths else None,
                "pages": pages,
                "chunks": len(self.chunks),
                "tokens": sum(chunk.token_count for chunk in self.chunks),
                "chunks_per_document": summarize_token_lengths(
                    [entry["chunks"] for entry in self.document_reports if "chunks" in entry]
                ),
                "extraction_seconds": round(extraction_seconds, 3),
                "chunking_seconds": round(chunking_seconds, 3),
                "pages_per_second": round(pages / processing_seconds, 2) if processing_seconds else None,
            },
            "quality": self.quality,
            "validation": self.validation,
            "documents": self.document_reports,
        }
        if self.fixed_window_quality is not None:
            self.run_report["baseline_quality"] = self.fixed_window_quality
        path = write_json_file(self.run_report, self.config.run_report_path)
        logger.info("Wrote run report to %s", path)
        logger.info(
            "Run %s: %d/%d documents, %d chunks, %.1fs",
            self.status,
            len(self.parsed_documents),
            len(self.pdf_paths),
            len(self.chunks),
            duration,
        )
        return self

    def render_performance_dashboard(self) -> ChunkingPipeline:
        """Render the run report (plus any benchmark results) as HTML."""
        try:
            path = write_performance_dashboard(self.run_report, self.config.dashboard_path, Path("benchmarks"))
            logger.info("Wrote dashboard to %s", path)
        except Exception as error:  # noqa: BLE001 - a rendering bug must not fail the run
            logger.warning("Could not render the dashboard: %s", error)
        return self

    # ------------------------------------------------------------ outcome

    @property
    def status(self) -> str:
        """``success``, ``partial`` (some documents failed) or ``failed``."""
        if not self.chunks:
            return "failed"
        if len(self.parsed_documents) < len(self.pdf_paths):
            return "partial"
        return "success"

    @property
    def exit_code(self) -> int:
        """0 = all documents processed, 1 = some failed, 2 = nothing exported."""
        return EXIT_CODE_BY_STATUS[self.status]
