import json
import shutil
import uuid
from pathlib import Path

from tools.discover_public_sources import (
    builtin_landing_sources,
    discover_from_html,
    download_source_row,
    is_download_ready,
    load_landing_sources,
    load_queries,
    score_candidate,
    search_url,
    write_outputs,
)


def make_test_root() -> Path:
    root = Path("data/raw/test/discover_public_sources") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def test_discover_from_html_extracts_and_scores_relevant_links():
    html = """
    <html><body>
      <a href="/docs/sds-page-troubleshooting.pdf">SDS-PAGE troubleshooting handbook</a>
      <a href="/cart">Cart</a>
    </body></html>
    """

    candidates = discover_from_html(
        html,
        page_url="https://vendor.example/protein-gel-electrophoresis.html",
        vendor="Example Vendor",
        source_id="example_landing",
        min_score=0.25,
        include_low_score=False,
    )

    assert len(candidates) == 1
    assert candidates[0].url == "https://vendor.example/docs/sds-page-troubleshooting.pdf"
    assert candidates[0].recommended_action == "download_now"
    assert "SDS-PAGE" in candidates[0].matched_terms
    assert candidates[0].download_kind == "pdf"


def test_score_candidate_rejects_low_value_commerce_links():
    candidate = score_candidate(
        url="https://vendor.example/cart",
        title="Shopping cart",
        vendor="Example Vendor",
        source_id="example",
        source_page="https://vendor.example",
    )

    assert candidate.recommended_action == "skip_low_value"
    assert candidate.total_score < 0.25


def test_load_landing_sources_keeps_resource_pages_and_direct_pdfs():
    root = make_test_root()
    try:
        path = root / "sources.jsonl"
        path.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "source_id": "landing",
                            "vendor": "Thermo",
                            "url": "https://example.test/landing.html",
                            "download_kind": "html",
                            "source_type": "vendor_resource_page",
                        }
                    ),
                    json.dumps(
                        {
                            "source_id": "pdf",
                            "vendor": "Thermo",
                            "url": "https://example.test/guide.pdf",
                            "download_kind": "pdf",
                            "source_type": "vendor_pdf",
                        }
                    ),
                    json.dumps({"source_id": "missing", "url": ""}),
                ]
            ),
            encoding="utf-8",
        )

        sources = load_landing_sources(path)

        assert [source.source_id for source in sources] == ["landing", "pdf"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_write_outputs_creates_jsonl_and_csv():
    root = make_test_root()
    try:
        candidate = score_candidate(
            url="https://vendor.example/protein-gel-electrophoresis-handbook.pdf",
            title="Protein gel electrophoresis handbook",
            vendor="Example Vendor",
            source_id="example",
            source_page="https://vendor.example",
        )
        jsonl_path = root / "candidates.jsonl"
        csv_path = root / "candidates.csv"

        write_outputs([candidate], jsonl_path, csv_path, download_ready_only=True)

        row = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
        assert row["url"] == candidate.url
        assert row["status"] == "download_now"
        assert "total_score" not in row
        assert "total_score" in csv_path.read_text(encoding="utf-8-sig")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_load_queries_ignores_comments_and_blank_lines():
    root = make_test_root()
    try:
        path = root / "queries.txt"
        path.write_text("# comment\n\nsite:example.test SDS-PAGE\n", encoding="utf-8")

        assert load_queries(path) == ["site:example.test SDS-PAGE"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_search_url_encodes_query():
    url = search_url("site:example.test SDS-PAGE")

    assert url.startswith("https://www.bing.com/search?")
    assert "SDS-PAGE" in url


def test_builtin_landing_sources_are_available_without_local_jsonl():
    sources = builtin_landing_sources()

    assert sources
    assert any(source.vendor == "Thermo Fisher Scientific" for source in sources)


def test_download_ready_filter_excludes_search_review_records():
    candidate = score_candidate(
        url="https://vendor.example/protein-gel-electrophoresis-handbook.pdf",
        title="Protein gel electrophoresis handbook",
        vendor="Example Vendor",
        source_id="example",
        source_page="https://vendor.example",
    )

    assert is_download_ready(candidate)
    row = download_source_row(candidate)
    assert row["download_kind"] == "pdf"
    assert row["url"] == candidate.url
