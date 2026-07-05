import json
import shutil
import uuid
from pathlib import Path

from tools.download_public_sources import (
    DownloadResult,
    html_to_markdown,
    load_sources,
    safe_filename,
    write_manifest,
)


def make_test_root() -> Path:
    root = Path("data/raw/test/download_public_sources") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def test_load_sources_keeps_only_rows_with_urls():
    root = make_test_root()
    try:
        source_path = root / "sources.jsonl"
        source_path.write_text(
            "\n".join(
                [
                    json.dumps({"source_id": "ok", "url": "https://example.test/a.pdf", "download_kind": "pdf"}),
                    json.dumps({"source_id": "needs_capture", "url": "", "download_kind": "pdf"}),
                ]
            ),
            encoding="utf-8",
        )

        sources = load_sources(source_path, include_unresolved=False)

        assert [source.source_id for source in sources] == ["ok"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_html_to_markdown_removes_scripts_and_keeps_page_text():
    html = """
    <html><head><title>Ignored</title><script>alert(1)</script></head>
    <body><nav>Navigation</nav><main><h1>Protocol</h1><p>Load samples slowly.</p></main></body></html>
    """

    markdown = html_to_markdown(html)

    assert "Protocol" in markdown
    assert "Load samples slowly." in markdown
    assert "alert" not in markdown
    assert "Navigation" not in markdown


def test_write_manifest_records_checksum():
    root = make_test_root()
    try:
        out = root / "manifest.csv"
        result = DownloadResult(
            source_id="thermo",
            status="downloaded",
            file_path="data/raw/test/thermo.pdf",
            sha256="ABC123",
            bytes_written=10,
        )

        write_manifest(out, [result])

        text = out.read_text(encoding="utf-8-sig")
        assert "source_id,status" in text
        assert "ABC123" in text
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_safe_filename_is_stable_and_keeps_extension():
    name = safe_filename("Thermo Fisher: Protein Gel Guide", ".pdf")

    assert name.endswith(".pdf")
    assert ":" not in name
    assert "Thermo_Fisher" in name
