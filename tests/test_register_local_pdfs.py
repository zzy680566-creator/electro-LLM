import shutil
import uuid
from pathlib import Path

from tools.register_local_pdfs import MANIFEST_FIELDS, merge_manifest, move_records_to_dir, scan_pdfs


def make_test_root() -> Path:
    root = Path("data/fulltext/test/register_local_pdfs") / uuid.uuid4().hex
    root.mkdir(parents=True)
    return root


def write_pdf(path: Path) -> None:
    path.write_bytes(b"%PDF-1.4\nminimal test pdf\n%%EOF\n")


def test_move_records_to_dir_moves_only_registered_pdfs():
    root = make_test_root()
    staging = root / "new_downloads"
    downloads = root / "downloads"
    staging.mkdir(parents=True)

    try:
        registered_pdf = staging / "10.1234_example.paper.pdf"
        unmatched_pdf = staging / "unmatched.pdf"
        write_pdf(registered_pdf)
        write_pdf(unmatched_pdf)

        records, skipped = scan_pdfs(staging, ["10.1234/example.paper"], [], 0.82)
        moved = move_records_to_dir(records, downloads)

        assert [record.path for record in moved] == [downloads / registered_pdf.name]
        assert (downloads / registered_pdf.name).exists()
        assert not registered_pdf.exists()
        assert unmatched_pdf.exists()
        assert skipped
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_scan_pdfs_can_register_no_doi_pdf_when_enabled():
    root = make_test_root()
    try:
        pdf_path = root / "Local electrophoresis handbook.pdf"
        write_pdf(pdf_path)

        records, skipped = scan_pdfs(root, [], [], 0.82, allow_no_doi=True)

        assert skipped == []
        assert len(records) == 1
        assert records[0].doi == ""
        assert records[0].method == "local-pdf-no-doi"
        assert records[0].title == "Local electrophoresis handbook"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_merge_manifest_keys_no_doi_pdfs_by_file_path():
    root = make_test_root()
    try:
        first_pdf = root / "First local paper.pdf"
        second_pdf = root / "Second local paper.pdf"
        write_pdf(first_pdf)
        write_pdf(second_pdf)
        records, _ = scan_pdfs(root, [], [], 0.82, allow_no_doi=True)

        rows, changed = merge_manifest({}, records)

        assert changed == 2
        assert {row["file_path"] for row in rows} == {str(first_pdf), str(second_pdf)}
        assert {row["doi"] for row in rows} == {""}
        assert {row["method"] for row in rows} == {"local-pdf-no-doi"}
        assert {row["source_url"] for row in rows} == {str(first_pdf), str(second_pdf)}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_merge_manifest_marks_new_records_pending_with_batch_id():
    root = make_test_root()
    try:
        pdf_path = root / "Local batch paper.pdf"
        write_pdf(pdf_path)
        records, _ = scan_pdfs(root, [], [], 0.82, allow_no_doi=True)

        rows, changed = merge_manifest({}, records, batch_id="clean_todo_2026_06_24")

        assert changed == 1
        assert "batch_id" in MANIFEST_FIELDS
        assert "ingest_status" in MANIFEST_FIELDS
        assert rows[0]["batch_id"] == "clean_todo_2026_06_24"
        assert rows[0]["ingest_status"] == "pending"
    finally:
        shutil.rmtree(root, ignore_errors=True)
