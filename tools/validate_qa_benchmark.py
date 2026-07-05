#!/usr/bin/env python3
"""Validate electrophoresis QA benchmark JSONL files."""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean


REQUIRED_FIELDS = {
    "id",
    "question",
    "answer",
    "quote",
    "doi",
    "title",
    "gold_chunk_ids",
    "source_chunk_type",
    "type",
    "difficulty",
    "requires_table",
    "requires_figure",
    "answerable",
    "needs_review",
    "quality_notes",
}

TARGET_TYPES = {
    "text_fact": 0.15,
    "method_condition": 0.20,
    "result_fact": 0.15,
    "table_numeric": 0.15,
    "figure_caption": 0.15,
    "lane_band_marker": 0.10,
    "comparison_explanation": 0.10,
}

TARGET_DIFFICULTY = {
    "easy": 0.25,
    "medium": 0.50,
    "hard": 0.25,
}

UNANSWERABLE_ANSWER = "Insufficient evidence in the provided literature chunks."

UNIT_PATTERN = (
    r"%|degC|degrees? C|°C|V/cm|mA/cm\^?2|µg/cm2|μg/cm2|ug/cm2|"
    r"µg/ml|μg/ml|ug/ml|kDa|mM|nM|kV|mA|cm|mm|nm|min|bp|kb|µg|μg|ug|V|C|M|h|s"
)

NUMBER_RE = re.compile(
    rf"(?<![A-Za-z])(?P<value>\d+(?:[.,]\d+)?)(?:\s*(?P<unit>{UNIT_PATTERN})(?![A-Za-z]))?",
    flags=re.I,
)

BANNED_TEMPLATE_RE = re.compile(
    r"这段证据|该证据|相关信息|核心事实|关键电泳条件|相关数值信息|"
    r"caption\s*描述|结果部分支持|说明了什么|what does this evidence|key electrophoresis condition",
    flags=re.I,
)

METADATA_RE = re.compile(
    r"\bdoi\b|\bauthors?\b|\btitle\b|\bjournal\b|\byear\b|作者|题名|标题|期刊|年份",
    flags=re.I,
)

TABLE_ENTITY_RE = re.compile(
    r"Table|表|Band|Albumin|Alpha|Beta|Gamma|Fraction|Variety|Protein|Compound|"
    r"Marker|Phenotype|Glu|BF|row|No\.|standard|serum",
    flags=re.I,
)

TABLE_FIELD_RE = re.compile(
    r"Mol\.?\s*Wt|molecular weight|Rf|Relative Front|Band\s*%|Lane\s*%|"
    r"normal range|AGE|CZE|migration time|MTExp|pH|concentration|observed|"
    r"expected|radius|radii|subunit|score|kDa|%",
    flags=re.I,
)

FIGURE_OBJECT_RE = re.compile(
    r"Figure|Fig\.?|panel|lane|band|marker|sample|gel|profile|electropherogram|"
    r"variety|treatment|buffer|concentration|peak|object|group",
    flags=re.I,
)

LANE_BAND_RE = re.compile(
    r"\blane\b|\bbands?\b|\bmarker\b|\bMW\b|molecular weight|kDa|bp|泳道|条带",
    flags=re.I,
)


@dataclass
class ValidationIssue:
    item_id: str
    reason: str
    detail: str


@dataclass
class ValidationResult:
    total: int
    valid_count: int
    issues: list[ValidationIssue] = field(default_factory=list)
    type_counts: dict[str, int] = field(default_factory=dict)
    difficulty_counts: dict[str, int] = field(default_factory=dict)
    doi_counts: dict[str, int] = field(default_factory=dict)
    quote_lengths: list[int] = field(default_factory=list)
    discarded_counts: dict[str, int] = field(default_factory=dict)
    semantic_by_id: dict[str, list[str]] = field(default_factory=dict)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def issue_counts(self) -> collections.Counter:
        return collections.Counter(issue.reason for issue in self.issues)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an electrophoresis QA benchmark JSONL file.")
    parser.add_argument("--benchmark", required=True, help="Benchmark JSONL path.")
    parser.add_argument("--chunks", required=True, help="Source chunks JSONL path.")
    parser.add_argument("--report", required=True, help="Markdown validation report path.")
    parser.add_argument("--review-report", help="Markdown human-review helper report path.")
    parser.add_argument("--max-per-doi", type=int, default=3)
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    chunks_path = Path(args.chunks)
    report_path = Path(args.report)
    review_path = Path(args.review_report) if args.review_report else report_path.with_name(
        "electrophoresis_qa_benchmark_review.md"
    )

    items = read_jsonl(benchmark_path)
    chunks = load_chunks(chunks_path)
    result = validate_items(items, chunks, max_per_doi=args.max_per_doi, check_distribution=True)
    write_report(report_path, result, benchmark_path, chunks_path)
    write_review_report(review_path, items, result)
    print_summary(result)
    if result.issue_count:
        raise SystemExit(1)


def load_chunks(path: Path) -> dict[str, dict]:
    chunks: dict[str, dict] = {}
    for item in read_jsonl(path):
        chunk_id = str(item.get("chunk_id", ""))
        if not chunk_id:
            continue
        metadata = item.get("metadata") or {}
        chunks[chunk_id] = {
            "text": str(item.get("text", "")),
            "doi": str(metadata.get("doi") or item.get("doi") or ""),
            "title": str(item.get("title", "")),
            "chunk_type": str(metadata.get("chunk_type") or ""),
        }
    return chunks


def read_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise ValueError(f"JSONL item at {path}:{line_number} is not an object")
            items.append(value)
    return items


def validate_items(
    items: list[dict],
    chunks_by_id: dict[str, dict],
    max_per_doi: int = 3,
    check_distribution: bool = False,
) -> ValidationResult:
    issues: list[ValidationIssue] = []
    semantic_by_id: dict[str, list[str]] = {}
    type_counts = collections.Counter(str(item.get("type", "")) for item in items)
    difficulty_counts = collections.Counter(str(item.get("difficulty", "")) for item in items)
    doi_counts = collections.Counter(str(item.get("doi", "")) for item in items if item.get("answerable", True))
    quote_lengths = [len(str(item.get("quote", ""))) for item in items if item.get("answerable", True)]

    seen_ids: set[str] = set()
    question_fingerprints: dict[str, str] = {}

    for item in items:
        item_id = str(item.get("id", "<missing-id>"))
        item_issues: list[ValidationIssue] = []

        missing = sorted(REQUIRED_FIELDS - set(item))
        if missing:
            item_issues.append(issue(item_id, "missing_required_field", ",".join(missing)))

        if item_id in seen_ids:
            item_issues.append(issue(item_id, "duplicate_id", item_id))
        seen_ids.add(item_id)

        if not isinstance(item.get("gold_chunk_ids"), list):
            item_issues.append(issue(item_id, "gold_chunk_ids_not_list", "gold_chunk_ids must be a list"))

        question = str(item.get("question", ""))
        answer = str(item.get("answer", ""))
        quote = str(item.get("quote", ""))
        answerable = bool(item.get("answerable", True))

        if is_metadata_question(question):
            item_issues.append(issue(item_id, "metadata_question", question))
        if re.search(r"chunk[_ -]?id|gold_chunk", question, flags=re.I):
            item_issues.append(issue(item_id, "question_exposes_chunk_id", question))

        fingerprint = question_fingerprint(question)
        previous = question_fingerprints.get(fingerprint)
        if previous:
            item_issues.append(issue(item_id, "duplicate_or_highly_similar_question", previous))
        else:
            question_fingerprints[fingerprint] = item_id

        gold_ids = [str(value) for value in item.get("gold_chunk_ids", []) if str(value)]
        gold_texts = [chunks_by_id[chunk_id]["text"] for chunk_id in gold_ids if chunk_id in chunks_by_id]
        if answerable:
            if not gold_ids:
                item_issues.append(issue(item_id, "missing_gold_chunk", "no gold_chunk_ids"))
            if len(gold_texts) != len(gold_ids):
                missing_ids = [chunk_id for chunk_id in gold_ids if chunk_id not in chunks_by_id]
                item_issues.append(issue(item_id, "gold_chunk_not_found", ",".join(missing_ids)))
            if quote:
                if not any(quote in text for text in gold_texts):
                    item_issues.append(issue(item_id, "quote_not_in_gold_chunk", preview(quote)))
                source_too_short = gold_texts and max(len(text) for text in gold_texts) < 80
                if len(quote) < 80 and not source_too_short:
                    item_issues.append(issue(item_id, "quote_too_short", str(len(quote))))
            else:
                item_issues.append(issue(item_id, "missing_quote", "answerable item must have quote"))

            missing_numbers = numbers_missing_from_quote(answer, quote)
            if missing_numbers:
                item_issues.append(issue(item_id, "answer_number_missing_from_quote", ",".join(missing_numbers)))
        else:
            if answer != UNANSWERABLE_ANSWER:
                item_issues.append(issue(item_id, "invalid_unanswerable_answer", answer))
            if quote:
                item_issues.append(issue(item_id, "unanswerable_has_quote", preview(quote)))

        semantic_reasons = semantic_issues(item, quote, gold_texts)
        if semantic_reasons:
            semantic_by_id[item_id] = semantic_reasons
            for reason in semantic_reasons:
                item_issues.append(issue(item_id, "semantic_quality_fail", reason))

        issues.extend(item_issues)

    for doi, count in doi_counts.items():
        if doi and count > max_per_doi:
            issues.append(issue(f"doi:{doi}", "doi_count_exceeds_limit", f"{count}>{max_per_doi}"))

    if check_distribution:
        issues.extend(validate_distributions(items, type_counts, difficulty_counts))

    invalid_ids = {validation_issue.item_id for validation_issue in issues if not validation_issue.item_id.startswith(("doi:", "distribution:"))}
    valid_count = sum(1 for item in items if str(item.get("id", "<missing-id>")) not in invalid_ids)
    return ValidationResult(
        total=len(items),
        valid_count=valid_count,
        issues=issues,
        type_counts=dict(type_counts),
        difficulty_counts=dict(difficulty_counts),
        doi_counts=dict(doi_counts),
        quote_lengths=quote_lengths,
        semantic_by_id=semantic_by_id,
    )


def semantic_issues(item: dict, quote: str, gold_texts: list[str] | None = None) -> list[str]:
    if not item.get("answerable", True):
        return []
    question = str(item.get("question", ""))
    answer = str(item.get("answer", ""))
    qa_type = str(item.get("type", ""))
    difficulty = str(item.get("difficulty", ""))
    title = str(item.get("title", ""))
    combined_source = " ".join(gold_texts or [])
    reasons: list[str] = []

    if BANNED_TEMPLATE_RE.search(question):
        reasons.append("question_contains_banned_template")
    if is_overgeneric_question(question):
        reasons.append("question_is_overgeneric")
    if answer_copies_quote(answer, quote):
        reasons.append("answer_copies_quote")
    if "..." in title:
        reasons.append("title_is_truncated")
    if re.search(r"这段证据|该证据|相关信息", question):
        reasons.append("question_mentions_artificial_evidence")

    if qa_type == "table_numeric":
        if not re.search(r"\bTable\s*\d+|表\s*\d+", question, flags=re.I):
            reasons.append("table_numeric_missing_table_number")
        if not TABLE_ENTITY_RE.search(question):
            reasons.append("table_numeric_missing_row_or_entity")
        if not TABLE_FIELD_RE.search(question):
            reasons.append("table_numeric_missing_column_field")
        if "table" not in str(item.get("source_chunk_type", "")).lower():
            reasons.append("table_numeric_not_from_table_chunk")

    if qa_type == "figure_caption":
        if not re.search(r"\bFig(?:ure)?\.?\s*\d+|图\s*\d+", question, flags=re.I):
            reasons.append("figure_caption_missing_figure_number")
        if not FIGURE_OBJECT_RE.search(question):
            reasons.append("figure_caption_missing_figure_object")
        if not item.get("requires_figure", False):
            reasons.append("figure_caption_requires_figure_false")

    if qa_type == "lane_band_marker":
        lane_text = " ".join([question, quote, combined_source])
        if not LANE_BAND_RE.search(lane_text):
            reasons.append("lane_band_marker_without_lane_band_marker_evidence")

    if difficulty == "hard":
        gold_count = len(item.get("gold_chunk_ids") or [])
        if gold_count < 2 and len(quote) < 180:
            reasons.append("hard_question_has_only_short_single_quote")

    return reasons


def validate_distributions(
    items: list[dict],
    type_counts: collections.Counter,
    difficulty_counts: collections.Counter,
    tolerance: float = 0.12,
) -> list[ValidationIssue]:
    answerable_total = sum(1 for item in items if item.get("answerable", True))
    answerable_type_counts = collections.Counter(str(item.get("type", "")) for item in items if item.get("answerable", True))
    answerable_difficulty_counts = collections.Counter(
        str(item.get("difficulty", "")) for item in items if item.get("answerable", True)
    )
    issues: list[ValidationIssue] = []
    if not answerable_total:
        return issues
    for type_name, target in TARGET_TYPES.items():
        actual = answerable_type_counts.get(type_name, 0) / answerable_total
        if abs(actual - target) > tolerance:
            issues.append(issue("distribution:type", "type_distribution_out_of_tolerance", f"{type_name}:{actual:.2f} target {target:.2f}"))
    for difficulty, target in TARGET_DIFFICULTY.items():
        actual = answerable_difficulty_counts.get(difficulty, 0) / answerable_total
        if abs(actual - target) > tolerance:
            issues.append(
                issue("distribution:difficulty", "difficulty_distribution_out_of_tolerance", f"{difficulty}:{actual:.2f} target {target:.2f}")
            )
    return issues


def is_metadata_question(question: str) -> bool:
    return bool(METADATA_RE.search(question))


def is_overgeneric_question(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", question).strip()
    if len(normalized) < 18:
        return True
    generic_patterns = [
        r"what\s+is\s+the\s+key\s+information\??$",
        r"what\s+does\s+the\s+caption\s+describe\??$",
        r"what\s+does\s+the\s+result\s+show\??$",
        r"what\s+is\s+the\s+relevant\s+numeric\s+information\??$",
        r"请概括|总结这段|概括.*证据",
    ]
    return any(re.search(pattern, normalized, flags=re.I) for pattern in generic_patterns)


def answer_copies_quote(answer: str, quote: str) -> bool:
    normalized_answer = compact(answer)
    normalized_quote = compact(quote)
    if len(normalized_answer) < 140 or not normalized_quote:
        return False
    if normalized_answer in normalized_quote:
        return True
    ratio = difflib.SequenceMatcher(None, normalized_answer, normalized_quote).quick_ratio()
    return ratio > 0.82


def question_fingerprint(question: str) -> str:
    normalized = re.sub(r"\s+", " ", question.lower()).strip()
    normalized = re.sub(r"[?？。.!；;，,]+$", "", normalized)
    return normalized


def numbers_missing_from_quote(answer: str, quote: str) -> list[str]:
    answer_numbers = number_tokens(answer)
    quote_numbers = number_tokens(quote)
    quote_values = {token[0] for token in quote_numbers}
    relaxed_quote_values = {value.replace(",", ".") for value in re.findall(r"\d+(?:[.,]\d+)?", normalize_number_text(quote))}
    quote_units = {token[1] for token in quote_numbers if token[1]}
    quote_text = normalize_number_text(quote)
    missing = []
    for value, unit, raw in answer_numbers:
        if (value, unit, raw) in quote_numbers:
            continue
        unit_supported = not unit or unit in quote_units or unit in quote_text
        if (value in quote_values or value in relaxed_quote_values) and unit_supported:
            continue
        missing.append(raw)
    return sorted(set(missing))


def normalize_numbers(text: str) -> set[str]:
    return {raw for _, _, raw in number_tokens(text)}


def number_tokens(text: str) -> set[tuple[str, str, str]]:
    normalized = normalize_number_text(text)
    values: set[tuple[str, str, str]] = set()
    for match in NUMBER_RE.finditer(normalized):
        value = match.group("value").replace(",", ".")
        unit = normalize_unit(match.group("unit") or "")
        raw = value + unit
        values.add((value, unit, raw))
    return values


def normalize_number_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<sup>\s*2\s*</sup>", "2", text, flags=re.I)
    text = text.replace("μ", "µ")
    return text.lower()


def normalize_unit(unit: str) -> str:
    return re.sub(r"\s+", "", unit.lower().replace("μ", "µ"))


def write_report(path: Path, result: ValidationResult, benchmark_path: Path, chunks_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    issue_counts = result.issue_counts
    quote_lengths = result.quote_lengths or [0]
    answerable = sum(result.type_counts.get(type_name, 0) for type_name in TARGET_TYPES)
    unanswerable = result.total - answerable
    lines = [
        "# Electrophoresis QA Benchmark Report",
        "",
        f"- Benchmark: `{benchmark_path}`",
        f"- Source chunks: `{chunks_path}`",
        f"- Total QA: {result.total}",
        f"- Answerable QA: {answerable}",
        f"- Unanswerable QA: {unanswerable}",
        f"- Validation pass rate: {result.valid_count}/{result.total} = {safe_percent(result.valid_count, result.total)}",
        f"- Semantic quality failures: {len(result.semantic_by_id)}",
        "",
        "## Type Distribution",
        "",
        "| Type | Count |",
        "|---|---:|",
    ]
    for type_name, count in sorted(result.type_counts.items()):
        lines.append(f"| `{type_name}` | {count} |")
    lines.extend(["", "## Difficulty Distribution", "", "| Difficulty | Count |", "|---|---:|"])
    for difficulty, count in sorted(result.difficulty_counts.items()):
        lines.append(f"| `{difficulty}` | {count} |")
    lines.extend(["", "## DOI Distribution", "", "| DOI | Count |", "|---|---:|"])
    for doi, count in sorted(result.doi_counts.items(), key=lambda item: (-item[1], item[0]))[:40]:
        lines.append(f"| `{doi}` | {count} |")
    lines.extend(
        [
            "",
            "## Quote Length Statistics",
            "",
            f"- Min: {min(quote_lengths)}",
            f"- Mean: {mean(quote_lengths):.1f}",
            f"- Max: {max(quote_lengths)}",
            "",
            "## Validation Issues",
            "",
            "| Reason | Count |",
            "|---|---:|",
        ]
    )
    if issue_counts:
        for reason, count in issue_counts.most_common():
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("| none | 0 |")
    lines.extend(
        [
            "",
            "## Discarded Candidate Reasons",
            "",
            "| Reason | Count |",
            "|---|---:|",
        ]
    )
    if result.discarded_counts:
        for reason, count in collections.Counter(result.discarded_counts).most_common():
            lines.append(f"| `{reason}` | {count} |")
    else:
        lines.append("| none | 0 |")
    lines.extend(
        [
            "",
            "## Human Review Recommendations",
            "",
            "- Review all hard questions and all unanswerable questions before using this as a final benchmark.",
            "- Spot-check table and figure questions against the original PDF images when possible.",
            "- Promote only items with semantic_quality_pass=true in the auxiliary review report.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def write_review_report(path: Path, items: list[dict], result: ValidationResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Electrophoresis QA Benchmark Human Review Helper",
        "",
        "| id | type | difficulty | question | answer | quote | semantic_quality_pass | failure_reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in items:
        item_id = str(item.get("id", ""))
        failures = result.semantic_by_id.get(item_id, [])
        lines.append(
            "| {id} | {type} | {difficulty} | {question} | {answer} | {quote} | {passed} | {failure} |".format(
                id=md_cell(item_id),
                type=md_cell(str(item.get("type", ""))),
                difficulty=md_cell(str(item.get("difficulty", ""))),
                question=md_cell(str(item.get("question", ""))),
                answer=md_cell(str(item.get("answer", ""))),
                quote=md_cell(preview(str(item.get("quote", "")), 300)),
                passed="true" if not failures else "false",
                failure=md_cell("; ".join(failures)),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def print_summary(result: ValidationResult) -> None:
    print(f"Total QA: {result.total}")
    print(f"Valid QA: {result.valid_count}")
    print(f"Issues: {result.issue_count}")
    if result.issue_count:
        for reason, count in result.issue_counts.most_common():
            print(f"  {reason}: {count}")


def safe_percent(part: int, total: int) -> str:
    if not total:
        return "0.0%"
    return f"{part / total:.1%}"


def issue(item_id: str, reason: str, detail: str) -> ValidationIssue:
    return ValidationIssue(item_id=item_id, reason=reason, detail=detail)


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def preview(text: str, limit: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def md_cell(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).replace("|", "\\|").strip()


if __name__ == "__main__":
    main()
