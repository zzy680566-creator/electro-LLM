import csv
import json
import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path("tools").resolve()))

from tools import fulltext_ingest
from tools.fulltext_ingest import ConvertedDocument, LiteratureRow, ingest_one, load_downloaded_rows


def make_test_root() -> Path:
    root = Path("data/fulltext/test/fulltext_ingest_filters") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def write_pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4\nminimal test pdf\n%%EOF\n")


def write_manifest(path: Path, rows: list[dict]) -> None:
    fields = [
        "doi",
        "title",
        "status",
        "method",
        "source_url",
        "pdf_url",
        "file_path",
        "content_type",
        "bytes_written",
        "error",
        "batch_id",
        "ingest_status",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_load_downloaded_rows_filters_by_batch_path_prefix_and_ingest_status():
    root = make_test_root()
    try:
        keep_pdf = root / "clean_todo" / "keep.pdf"
        other_batch_pdf = root / "clean_todo" / "other_batch.pdf"
        other_path_pdf = root / "downloads" / "other_path.pdf"
        ingested_pdf = root / "clean_todo" / "already_ingested.pdf"
        for path in [keep_pdf, other_batch_pdf, other_path_pdf, ingested_pdf]:
            write_pdf(path)

        manifest = root / "download_manifest.csv"
        write_manifest(
            manifest,
            [
                {
                    "title": "Keep",
                    "status": "downloaded",
                    "method": "local-pdf-no-doi",
                    "source_url": str(keep_pdf),
                    "file_path": str(keep_pdf),
                    "batch_id": "clean_todo_2026_06_24",
                    "ingest_status": "pending",
                },
                {
                    "title": "Other batch",
                    "status": "downloaded",
                    "method": "local-pdf-no-doi",
                    "source_url": str(other_batch_pdf),
                    "file_path": str(other_batch_pdf),
                    "batch_id": "other_batch",
                    "ingest_status": "pending",
                },
                {
                    "title": "Other path",
                    "status": "downloaded",
                    "method": "local-pdf-no-doi",
                    "source_url": str(other_path_pdf),
                    "file_path": str(other_path_pdf),
                    "batch_id": "clean_todo_2026_06_24",
                    "ingest_status": "pending",
                },
                {
                    "title": "Already ingested",
                    "status": "downloaded",
                    "method": "local-pdf-no-doi",
                    "source_url": str(ingested_pdf),
                    "file_path": str(ingested_pdf),
                    "batch_id": "clean_todo_2026_06_24",
                    "ingest_status": "ingested",
                },
            ],
        )

        rows = load_downloaded_rows(
            manifest,
            batch_id="clean_todo_2026_06_24",
            file_path_prefix=root / "clean_todo",
            only_ingest_status="pending",
        )

        assert [row.file_path for row in rows] == [str(keep_pdf)]
        assert rows[0].title == "Keep"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ingest_one_optionally_cleans_markdown_before_chunking(monkeypatch):
    root = make_test_root()
    try:
        pdf_path = root / "clean_todo" / "vendor.pdf"
        write_pdf(pdf_path)
        raw_dir = root / "raw"
        markdown_dir = root / "markdown"
        cleaned_dir = root / "cleaned_markdown"
        report_dir = root / "clean_reports"
        for path in [raw_dir, markdown_dir, cleaned_dir, report_dir]:
            path.mkdir(parents=True)

        noisy_markdown = """
# Technical Support Center: SDS-PAGE Troubleshooting

Author: BenchChem Technical Support Team.
Date: April 2026
Compound of Interest
Compound Name: Sodium dodecyl sulfate
CAS No.: 12738-53-3
Cat. No.: B089199
Get Quote

Q1: What causes vertical streaking in SDS-PAGE gel lanes?
Vertical streaking is often caused by overloaded samples. Reduce the protein load.
"""

        def fake_pdf_to_markdown(path, converters, assets_dir, stem):
            return ConvertedDocument(markdown=noisy_markdown, converter="marker", assets=[])

        monkeypatch.setattr(fulltext_ingest, "pdf_to_markdown", fake_pdf_to_markdown)

        result, chunks = ingest_one(
            row=LiteratureRow(
                record_id="vendor_pdf",
                title="Vendor PDF",
                doi="",
                pmid="",
                url=str(pdf_path),
                source="download-manifest",
                recommendation="downloaded",
                raw={},
                file_path=str(pdf_path),
            ),
            raw_dir=raw_dir,
            markdown_dir=markdown_dir,
            timeout=45,
            user_agent="test",
            assets_dir=root / "assets",
            chunk_size=1800,
            chunk_overlap=180,
            pdf_converters=["marker"],
            include_abstract_fallback=False,
            fetch_remote=False,
            clean_markdown_profile="vendor_faq_guide",
            cleaned_markdown_dir=cleaned_dir,
            clean_report_dir=report_dir,
        )

        cleaned_markdown = Path(result.markdown_path)
        raw_markdown = markdown_dir / cleaned_markdown.name
        report_path = report_dir / f"{cleaned_markdown.stem}.clean_report.json"

        assert result.fetch_status == "ok"
        assert result.markdown_path == str(cleaned_markdown)
        assert "Get Quote" in raw_markdown.read_text(encoding="utf-8")
        assert "Get Quote" not in cleaned_markdown.read_text(encoding="utf-8")
        assert all("Get Quote" not in chunk["text"] for chunk in chunks)
        assert json.loads(report_path.read_text(encoding="utf-8"))["profile"] == "vendor_faq_guide"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_marker_config_disables_pdftext_multiprocessing_on_windows_sandbox():
    config = fulltext_ingest.marker_converter_config()

    assert config["pdftext_workers"] == 1
    assert config["disable_tqdm"] is True


def test_marker_runtime_sets_loky_cpu_count_without_shell_probe(monkeypatch):
    root = make_test_root()
    try:
        monkeypatch.delenv("LOKY_MAX_CPU_COUNT", raising=False)
        monkeypatch.setenv("MARKER_TMP_DIR", str(root / "marker_tmp"))
        monkeypatch.setenv("MODEL_CACHE_DIR", str(root / "model_cache"))

        fulltext_ingest.ensure_marker_runtime_dirs()

        assert fulltext_ingest.os.environ["LOKY_MAX_CPU_COUNT"] == "1"
    finally:
        shutil.rmtree(root, ignore_errors=True)
