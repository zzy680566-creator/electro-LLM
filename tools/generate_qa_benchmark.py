#!/usr/bin/env python3
"""Generate a curated electrophoresis QA benchmark from repaired RAG chunks."""

from __future__ import annotations

import argparse
import collections
import json
import re
from dataclasses import dataclass
from pathlib import Path

from validate_qa_benchmark import (
    TARGET_TYPES,
    UNANSWERABLE_ANSWER,
    load_chunks,
    semantic_issues,
    validate_items,
    write_report,
    write_review_report,
)


DEFAULT_CHUNKS = "data/processed/literature_marker_chunks_repaired.jsonl"
DEFAULT_OUT = "data/eval/qa_benchmark/electrophoresis_qa_benchmark.jsonl"
DEFAULT_REPORT = "data/eval/qa_benchmark/electrophoresis_qa_benchmark_report.md"
DEFAULT_REVIEW = "data/eval/qa_benchmark/electrophoresis_qa_benchmark_review.md"


LOW_VALUE_RE = re.compile(
    r"^\s*(references|bibliography|acknowledg|article info|keywords?)\b|^\s*(doi|title)\s*:",
    flags=re.I,
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doi: str
    title: str
    section: str
    chunk_type: str
    text: str
    auto_type: str


@dataclass(frozen=True)
class QASpec:
    qa_type: str
    difficulty: str
    chunk_id: str
    question: str
    answer: str
    quote_terms: tuple[str, ...]
    requires_table: bool = False
    requires_figure: bool = False
    max_quote_len: int = 1600


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an electrophoresis QA benchmark from repaired chunks.")
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    parser.add_argument("--review-report", default=DEFAULT_REVIEW)
    parser.add_argument("--max-answerable", type=int, default=50)
    parser.add_argument("--unanswerable-count", type=int, default=5)
    parser.add_argument("--max-per-doi", type=int, default=3)
    args = parser.parse_args()

    chunks = {chunk.chunk_id: chunk for chunk in read_chunks(Path(args.chunks))}
    answerable, discarded = build_answerable_items(chunks, args.max_answerable, args.max_per_doi)
    unanswerable = build_unanswerable_items(args.unanswerable_count)
    items = assign_ids(answerable + unanswerable)

    out_path = Path(args.out)
    report_path = Path(args.report)
    review_path = Path(args.review_report)
    write_jsonl(out_path, items)

    chunk_map = load_chunks(Path(args.chunks))
    result = validate_items(items, chunk_map, max_per_doi=args.max_per_doi, check_distribution=True)
    result.discarded_counts = dict(discarded)
    write_report(report_path, result, out_path, Path(args.chunks))
    write_review_report(review_path, items, result)

    print(f"Chunks read: {len(chunks)}")
    print(f"Answerable QA written: {len(answerable)}")
    print(f"Unanswerable QA written: {len(unanswerable)}")
    print(f"Discarded candidates: {sum(discarded.values())}")
    print(f"Validation issues: {result.issue_count}")
    print(f"Output: {out_path}")
    print(f"Report: {report_path}")
    print(f"Review report: {review_path}")
    if result.issue_count:
        raise SystemExit(1)


def read_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            metadata = item.get("metadata") or {}
            text = str(item.get("text", ""))
            chunk = Chunk(
                chunk_id=str(item.get("chunk_id", "")),
                doi=str(metadata.get("doi") or ""),
                title=str(item.get("title") or ""),
                section=str(metadata.get("section") or ""),
                chunk_type=str(metadata.get("chunk_type") or ""),
                text=text,
                auto_type=auto_chunk_type(metadata, text),
            )
            if keep_chunk(chunk):
                chunks.append(chunk)
    return chunks


def auto_chunk_type(metadata: dict, text: str) -> str:
    chunk_type = str(metadata.get("chunk_type") or "").lower()
    lowered = text.lower()
    if "table" in chunk_type:
        return "table"
    if "figure" in chunk_type or re.search(r"\b(fig|figure)\s*\.?\s*\d+", lowered):
        return "figure_caption"
    if "method" in chunk_type or re.search(r"\b(buffer|voltage|gel|electrophoresis was|capillary)\b", lowered):
        return "method"
    if "result" in chunk_type or re.search(r"\b(result|showed|revealed|observed|discussion)\b", lowered):
        return "result"
    return "general_text"


def keep_chunk(chunk: Chunk) -> bool:
    text = chunk.text.strip()
    if not chunk.chunk_id or not chunk.doi or not chunk.title:
        return False
    if len(re.sub(r"\s+", "", text)) < 120:
        return False
    if LOW_VALUE_RE.search(text):
        return False
    return True


def build_answerable_items(
    chunks: dict[str, Chunk],
    max_answerable: int,
    max_per_doi: int,
) -> tuple[list[dict], collections.Counter]:
    items: list[dict] = []
    discarded: collections.Counter = collections.Counter()
    doi_counts: collections.Counter = collections.Counter()
    type_counts: collections.Counter = collections.Counter()
    specs = benchmark_specs()

    for spec in specs:
        if len(items) >= max_answerable:
            break
        chunk = chunks.get(spec.chunk_id)
        if not chunk:
            discarded["missing_chunk"] += 1
            continue
        if doi_counts[chunk.doi] >= max_per_doi:
            discarded["doi_limit"] += 1
            continue
        quote = extract_quote(chunk.text, spec.quote_terms, max_len=spec.max_quote_len)
        if not quote:
            discarded["quote_terms_not_found"] += 1
            continue
        item = make_item(spec, chunk, quote)
        reason = reject_reason(item, chunk)
        if reason:
            discarded[reason] += 1
            continue
        items.append(item)
        doi_counts[chunk.doi] += 1
        type_counts[spec.qa_type] += 1

    for type_name in TARGET_TYPES:
        if type_counts[type_name] == 0:
            discarded[f"missing_type_{type_name}"] += 1
    return items, discarded


def make_item(spec: QASpec, chunk: Chunk, quote: str) -> dict:
    return {
        "id": "",
        "question": spec.question,
        "answer": spec.answer,
        "quote": quote,
        "doi": chunk.doi,
        "title": chunk.title,
        "gold_chunk_ids": [chunk.chunk_id],
        "source_chunk_type": chunk.chunk_type,
        "type": spec.qa_type,
        "difficulty": spec.difficulty,
        "requires_table": spec.requires_table,
        "requires_figure": spec.requires_figure,
        "answerable": True,
        "needs_review": False,
        "quality_notes": "",
    }


def reject_reason(item: dict, chunk: Chunk) -> str:
    quote = item["quote"]
    if len(quote) < 80 and len(chunk.text) >= 80:
        return "quote_too_short"
    if quote not in chunk.text:
        return "quote_not_continuous"
    if semantic_issues(item, quote, [chunk.text]):
        return "semantic_quality_fail"
    return ""


def extract_quote(text: str, terms: tuple[str, ...], max_len: int = 900) -> str:
    if not terms:
        return ""
    lowered = text.lower()
    spans: list[tuple[int, int]] = []
    for term in terms:
        index = lowered.find(term.lower())
        if index < 0:
            return ""
        spans.append((index, index + len(term)))
    start = min(span[0] for span in spans)
    end = max(span[1] for span in spans)
    start = expand_left(text, start, 180)
    end = expand_right(text, end, 220)
    if end - start > max_len:
        center = (min(span[0] for span in spans) + max(span[1] for span in spans)) // 2
        start = max(0, center - max_len // 2)
        end = min(len(text), start + max_len)
        start = boundary_left(text, start)
        end = boundary_right(text, end)
    quote = text[start:end].strip()
    if len(quote) < 80 and len(text) <= max_len:
        quote = text.strip()
    return quote


def expand_left(text: str, index: int, max_extra: int) -> int:
    lower_bound = max(0, index - max_extra)
    candidates = [text.rfind(marker, lower_bound, index) for marker in [". ", "\n", " - ", " | "]]
    candidates = [candidate for candidate in candidates if candidate >= 0]
    if candidates:
        return min(len(text), max(candidates) + 1)
    return boundary_left(text, lower_bound)


def expand_right(text: str, index: int, max_extra: int) -> int:
    upper_bound = min(len(text), index + max_extra)
    candidates = [text.find(marker, index, upper_bound) for marker in [". ", "\n", " | "]]
    candidates = [candidate for candidate in candidates if candidate >= 0]
    if candidates:
        marker = min(candidates)
        return min(len(text), marker + 1)
    return boundary_right(text, upper_bound)


def boundary_left(text: str, index: int) -> int:
    while index > 0 and not text[index - 1].isspace():
        index -= 1
    return index


def boundary_right(text: str, index: int) -> int:
    while index < len(text) and not text[index - 1].isspace():
        index += 1
    return min(index, len(text))


def build_unanswerable_items(count: int) -> list[dict]:
    questions = [
        "Can the provided literature chunks identify the official repair code for a specific customer's electrophoresis power-supply alarm E-17?",
        "Do the chunks provide a vendor part number for replacing a failed fuse in one named commercial electrophoresis power supply?",
        "Can the chunks prove that a customer's smeared SDS-PAGE bands were caused by a specific motherboard fault in their instrument?",
        "Do the chunks contain a compatibility table for every manufacturer's precast gel cassette and every electrophoresis tank model?",
        "Can the chunks map an individual instrument serial number to its warranty and maintenance history?",
    ]
    difficulties = ["easy", "medium", "medium", "hard", "hard"]
    items = []
    for index in range(count):
        items.append(
            {
                "id": "",
                "question": questions[index % len(questions)],
                "answer": UNANSWERABLE_ANSWER,
                "quote": "",
                "doi": "",
                "title": "",
                "gold_chunk_ids": [],
                "source_chunk_type": "unanswerable",
                "type": "unanswerable",
                "difficulty": difficulties[index % len(difficulties)],
                "requires_table": False,
                "requires_figure": False,
                "answerable": False,
                "needs_review": False,
                "quality_notes": "Negative sample: domain-relevant but not supported by the literature chunks.",
            }
        )
    return items


def assign_ids(items: list[dict]) -> list[dict]:
    for index, item in enumerate(items, start=1):
        item["id"] = f"electro-qa-{index:04d}"
    return items


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="\n") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def spec(*args, **kwargs) -> QASpec:
    return QASpec(*args, **kwargs)


def benchmark_specs() -> list[QASpec]:
    return [
        spec("method_condition", "easy", "10.18805/ag.d-5364:fulltext:9:method:002", "For the grass pea SDS-PAGE experiment, what sample volume, marker range, tracking dye, current, and stain were used?", "Each well received 20 µl protein sample; the marker range was 14-97 kDa; BPB at 0.02 per cent was used as tracking dye; the gel ran at 10 mA and was stained overnight with 0.025 % Coomassie brilliant blue R-250.", ("20 µl", "14- 97 kDa", "0.02 per cent", "10 mA", "0.025 %")),
        spec("lane_band_marker", "medium", "10.18805/ag.d-5364:figure-bundle:002", "In Fig 2 of the grass pea SDS-PAGE paper, which four lanes are identified and what does the extreme-left MW lane contain?", "The lanes are MW marker, Prateek, Nirmal, and Ratan; the extreme-left MW lane contains seven marker bands at 97, 66, 51, 30, 25, 20, and 14 kDa.", ("Fig 2", "four lanes", "MW (molecular weight) marker", "97, 66, 51, 30, 25, 20, 14 kDa"), requires_figure=True),
        spec("result_fact", "medium", "10.18805/ag.d-5364:fulltext:12", "In the grass pea cultivar SDS-PAGE results, how did the band counts differ among B-1(Nirmal), Prateek, and BIO L-212 (Ratan)?", "B-1(Nirmal) and Prateek each showed 26 protein bands, while BIO L-212 (Ratan) showed 27 bands; the reported molecular-weight range was 14.3 to 97.4 kDa.", ("B-1(Nirmal) and Prateek showed 26 protein bands", "27 protein bands", "14.3 to 97.4 kDa")),
        spec("comparison_explanation", "hard", "10.1016/j.pep.2021.105845:fulltext:3", "When comparing Tris-acetate and Tris-glycine SDS-PAGE for monoclonal antibodies, what advantages did the modified Tris-acetate system have?", "The modified Tris-acetate system produced sharper bands, more accurate molecular-weight determination, higher resolution, and better sub-fragment estimation closer to CE-SDS than Tris-glycine.", ("Tris-acetate system", "Tris-glycine", "sharper bands", "higher resolution", "Capillary Gel Electrophoresis")),
        spec("figure_caption", "medium", "10.1016/j.pep.2021.105845:figure-bundle:002", "In Fig. 2 of the monoclonal antibody SDS-PAGE study, what do panels a, b, and c correspond to, and what main-band positions are reported for b and c?", "Panel a is non-reduced CE-SDS, panel b is Tris-acetate non-reducing SDS-PAGE with the mAb main band at 155 kDa, and panel c is Tris-glycine non-reducing SDS-PAGE with the IgG reference main band at 182 kDa.", ("Fig. 2", "(a)", "(b)", "155 kDa", "(c)", "182 kDa"), requires_figure=True),
        spec("lane_band_marker", "hard", "10.1016/j.pep.2021.105845:figure-bundle:001", "In Fig. 1 of the monoclonal antibody gel comparison, what was the sample-loading order and what improvement was noted for IgG2 bands in Tris-acetate?", "The loading order was IgG2/LDS 4X, IgG2/SDS 5X, IgG1/LDS 4X, and IgG1/SDS 5X; the text says IgG2 bands improved in Tris-acetate compared with Tris-glycine, where they appeared distorted and smear-like.", ("Fig. 1", "1. IgG2/LDS 4X", "4. IgG1/SDS 5X", "IgG2 bands", "distorted smear like bands"), requires_figure=True, max_quote_len=1100),
        spec("method_condition", "easy", "10.20473/jipk.v2i1.11669:fulltext:3", "For the Lernaea cyprinacea SDS-PAGE experiment, what gel percentages, voltage, and stain are stated?", "The method used a 12% separating gel, a 3% stacking gel, 110 volts, and Coomassie blue staining.", ("12%", "3%", "110 volts", "Coomassie blue")),
        spec("result_fact", "medium", "10.20473/jipk.v2i1.11669:fulltext:3", "Which Lernaea cyprinacea SDS-PAGE bands were reported as thicker and clearer?", "The thicker, clearer bands were at 27.5 kDa, 23.1 kDa, and 19.8 kDa.", ("82.3", "27.5", "23.1", "19.8", "thicker")),
        spec("method_condition", "easy", "10.1002/elps.11501601222:fulltext:9:method:001", "For the DNA-fragment gel electrophoresis setup, what buffer, temperature, and electric field were used?", "GE was performed in 0.2x TBE buffer at 10 C and 1 V/cm.", ("$0.2 \\times$ TBE", "$10^{\\circ}$ C", "1 V/cm")),
        spec("result_fact", "medium", "10.1002/elps.11501601222:fulltext:9", "In the serum protein electrophoresis comparison, how did within-capillary precision in CZE compare with manual delimitation in AGE?", "CZE within-capillary CVs were 0.6-3.4%, while manual delimitation in AGE gave CVs of 3.8-8.0%.", ("within-capillary", "0.6-3.4%", "AGE", "3.8-8.0%")),
        spec("text_fact", "medium", "10.1002/elps.202200255:fulltext:4", "What problem was the new two-dimensional gel electrophoresis protocol designed to solve for basic and acidic proteins?", "It was designed to clearly visualize basic and acidic proteins at the same time by combining agarose native gel electrophoresis with SDS-PAGE or SDS agarose gel electrophoresis.", ("A new protocol", "agarose native gel electrophoresis", "basic and acidic proteins")),
        spec("method_condition", "medium", "10.1002/elps.202200255:fulltext:4", "Which buffer system and pH were used in the first-dimensional agarose native GE step of the 2D protocol?", "The first dimension used His/MES buffer at pH 6.1.", ("first-dimensional (1D) agarose native gel electrophoresis", "His/MES buffer", "pH 6.1")),
        spec("method_condition", "easy", "10.1002/elps.1150191015:fulltext:5:method:001", "In the AFM agarose gel casting setup, what spacer thickness and electrode distance were used?", "The gel was cast between microscope plates with 1 mm spacers, and the two platinum electrodes were 7.3 cm apart.", ("1 mm spacers", "two platinum electrodes", "7.3 cm")),
        spec("table_numeric", "medium", "10.1002/elps.1150191015:fulltext:9:table-row:001", "In Table 1 of the AFM agarose gel paper, what values are listed for C=0.5% in the first data row?", "For C=0.5%, the first data row lists 7.5±0.2.", ("Table 1", "C(%)", "0.5", "7.5±0.2"), requires_table=True),
        spec("method_condition", "medium", "10.1002/elps.1150120402:fulltext:1:method:001", "For discontinuous DNA gel electrophoresis, how did PAGE and agarose conditions differ in pH, temperature, ionic strength, and DNA load?", "PAGE used pH 8.9, 2 °C, 0.01 M ionic strength, and 8 µg/cm2 DNA load; agarose used pH 8.5, 25 °C, 0.04 M ionic strength, and 1 µg/cm2 DNA load.", ("pH 8.9", "2 °C", "0.01 M", "8 µg/cm<sup>2</sup>", "pH 8.5", "25 °C", "0.04 m", "1 µg/cm<sup>2</sup>")),
        spec("table_numeric", "medium", "10.1002/elps.1150120402:fulltext:8:table-row:001", "In Table 1 of the discontinuous DNA buffer-system paper, what pH and ionic strength are listed for the stacking and resolving functions?", "The stacking function is listed at pH 8.0 and ionic strength 0.01 M; the resolving function is listed at pH 8.9 and ionic strength 0.01 M.", ("Table 1", "Stacking", "8.0", "0.0 1", "Re s o I v i n g", "8.9"), requires_table=True),
        spec("figure_caption", "medium", "10.1002/elps.1150120402:fulltext:19:table-row:009:figure:049", "In Figure 4 of the discontinuous DNA electrophoresis paper, what DNA-fragment size range is assigned to the PAGE resolution result?", "The reported PAGE DNA-fragment range is written in the OCR text as 8to587 bp.", ("Figure4", "PAGEofDNAfragments", "8to587 bp"), requires_figure=True),
        spec("result_fact", "medium", "10.1002/elps.1150030203:fulltext:21", "What explanation was proposed for the T7 concentration effect observed in agarose gel electrophoresis?", "The authors attributed the effect mainly to adsorption of T7 tail fibers to agarose and possible saturation of gel binding sites.", ("concentration effect", "adsorption", "tail fibers", "agarose", "saturation")),
        spec("figure_caption", "medium", "10.1002/elps.1150030203:fulltext:19:figure:009:figure:040", "In Figure 3 of the bacteriophage agarose gel paper, what treatment was applied to one sample before electrophoresis?", "One mixture was treated with DNAase I at 50 pg/cm3 for 15 minutes at room temperature before electrophoresis.", ("Figure 3", "DNAase I", "15 min", "room temperature"), requires_figure=True),
        spec("result_fact", "hard", "10.1002/elps.1150080508:fulltext:1:method:001", "What happened to open circular lambda DNA when the electric field was raised from 0.34 V/cm to 6.0 V/cm?", "Open circular lambda DNA entered 0.2% agarose at 0.34 V/cm but stopped migrating when the field was raised to 6.0 V/cm; linear DNA continued migrating, and the arrest was attributed to threading.", ("0.2 % agarose", "0.34 V/cm", "6.0 V/cm", "Linear DNA", "threading")),
        spec("result_fact", "medium", "10.1002/elps.1150081005:fulltext:22", "What did TGVB reveal about factor B subtyping that standard VB did not?", "TGVB separated two BF F types that VB had grouped as one allotype and showed Fb1 as an intermediate, codominant allele at the BF locus.", ("TGVB", "standard VB", "two kinds of BFF", "Fb1", "codominant allele")),
        spec("figure_caption", "medium", "10.1002/elps.1150081005:figure-bundle:002", "In Figure 2 of the factor B subtyping paper, which phenotypes are assigned to lanes 1, 4, and 6?", "Lane 1 is FS, lane 4 is Fb1, and lane 6 is F.", ("Figure 2", "(1)FS", "(4)Fb1", "(6)F"), requires_figure=True),
        spec("method_condition", "easy", "10.1002/elps.1150080605:fulltext:1:method:001", "For the moving-boundary agarose gel electrophoresis setup, what pH, ionic strength, zwitterionic additive concentration, agarose concentration, and current density were used?", "The stacking setup used pH 6.50, ionic strength 0.03 m, 50 mm 3-[(3-cholamidopropyl)-dimethylammonio]-1-propane sulfonate, 0.4% agarose, and 1.2 mA/cm2.", ("pH 6.50", "0.03 m", "50 mm 3-[", "0.4 %", "1.2 mA/cm<sup>2</sup>")),
        spec("table_numeric", "medium", "10.1002/elps.1150080605:fulltext:24:table-row:001", "In Table 1 of the plant-virus moving-boundary paper, which measurement type is listed for particle radii and what unit is used?", "Table 1 lists particle radii for plant viruses, and the unit is nm.", ("Table 1", "Particle radii (nm)", "Plant virus"), requires_table=True),
        spec("text_fact", "easy", "10.1002/elps.1150120914:fulltext:3", "What practical advantage did the modified agarose-insert DNA preparation method have for PFGE?", "It reduced the required enzyme amount to about one-hundredth of the previous procedure.", ("method presented here", "amount of enzyme required", "about 1/100th")),
        spec("lane_band_marker", "hard", "10.1002/elps.1150120914:fulltext:4:figure:004", "In Figure 1 of the agarose-insert PFGE paper, which lanes correspond to previous-method and present-method DNA inserts for S. cohnii and S. warneri?", "Lanes a and c used the previous method for S. cohnii and S. warneri; lanes b and d used the present method for S. cohnii and S. warneri.", ("Figure 1", "Lane (a) S. cohnii", "(c) S. warneri", "(b) S. cohnii", "(d) S. warneri"), requires_figure=True),
        spec("table_numeric", "easy", "10.1002/elps.1150181012:fulltext:11:table-row:001", "In Table 1 of the serum protein electrophoresis comparison, what are the AGE and CZE normal ranges for Albumin?", "Albumin normal ranges are 56.0-72.00/0 by AGE and 52.0-67.0% by CZE.", ("Table 1", "Albumin", "56.0-72.00/0", "52.0-67.0%"), requires_table=True),
        spec("result_fact", "medium", "10.1002/elps.1150181012:fulltext:9", "Which method showed better quantitative precision for serum protein fractions, CZE or AGE?", "CZE showed better precision: within-capillary CVs were 0.6-3.4%, whereas manual AGE delimitation gave 3.8-8.0% CV.", ("CZE", "0.6-3.4%", "manual", "3.8-8.0%")),
        spec("comparison_explanation", "hard", "10.1002/elps.200305392:fulltext:23", "Why was VAGE proposed as an alternative to SDS-PAGE for high-molecular-weight proteins?", "VAGE was proposed because it increases mobility of very large proteins, improves isoform resolution, gives greater mechanical stability, and improves transfer efficiency.", ("substituted for SDS-PAGE", "high-molecular-weight proteins", "increased mobility", "improved resolution of isoforms", "mechanical stability", "transfer efficiency")),
        spec("result_fact", "medium", "10.1021/ac049214f:fulltext:17", "What detection limits did the hand-held chip electrophoresis instrument reach for HPTS and fluorescamine-labeled proteins?", "The LIF detector reached low-picomolar HPTS detection around 10^-11 M and nanomolar fluorescamine-labeled protein detection around 10^-9 M.", ("low-picomolar", "$10^{-11}$", "nanomolar", "$10^{-9}$")),
        spec("table_numeric", "medium", "10.1021/ac049214f:fulltext:20:table-row:002", "In Table 1 of the hand-held chip electrophoresis instrument paper, what migration time and RSD are listed for the first average constant-voltage entry?", "The first average constant-voltage entry lists 132.8 s with 1.3% RSD.", ("Table 1", "average", "132.8 (1.3)", "Constant Voltage"), requires_table=True),
        spec("result_fact", "easy", "10.1002/elps.1150040407:fulltext:3", "How many PGM1 phenotypes and allozymes were described in the conventional agarose gel electrophoresis study?", "The study described 10 PGM1 phenotypes and four allozymes, a1 through a4.", ("10 common phenotypes", "4 different allozymes", "a1, a2, a3 and a4")),
        spec("table_numeric", "medium", "10.1002/elps.1150040407:fulltext:4:table-row:001", "In Table 1 of the PGM1 subtyping paper, what observed and expected values are shown in the first phenotype row?", "The first phenotype row shows observed 211 and 40.50, and expected 208.4 and 39.99.", ("Table 1", "Phenotype", "Observed", "211", "40.50", "Expected", "208.4", "39.99"), requires_table=True),
        spec("figure_caption", "medium", "10.1002/elps.200405918:figure-bundle:003", "In Figure 3 of the protein-ligand affinity CE paper, what selector concentrations correspond to panels A-D and which enantiomer elutes first?", "Panels A-D correspond to 0, 2.0, 4.0, and 6.0 mg/mL selector, respectively; the R-enantiomer elutes first.", ("Figure 3", "(A) 0 mg/mL", "(B) 2.0 mg/mL", "(C) 4.0 mg/mL", "(D) 6.0 mg/mL", "(R)-Enantiomer"), requires_figure=True),
        spec("table_numeric", "medium", "10.1002/elps.200405918:fulltext:19:table-row:001", "In Table 1 of the protein-ligand CE paper, what migration times are listed for R- and S-propranolol in the shown row?", "The shown row lists migration time R as 4.63 min and migration time S as 5.48 min.", ("Table 1", "Mig.", "time R", "time S", "4.63", "5.48"), requires_table=True),
        spec("method_condition", "medium", "10.1002/elps.200305514:fulltext:6:method:001", "For eosin CE-LIF, what capillary dimensions, laser wavelength, voltage, temperature, and pressure-injection duration were used?", "The capillary was 58 cm total and 50 cm to the detector with 75 m inside diameter; excitation used 514.5 nm, electrophoresis used 18 kV at about 25C, and pressure injections were typically 7 s.", ("58 cm", "50 cm", "75 m", "514.5 nm", "18 kV", "25C", "7 s")),
        spec("method_condition", "easy", "10.1002/elps.1150191234:fulltext:5:method:001", "For fluorescein CE-LIF, what capillary, laser wavelength, voltage, temperature, and injection duration were used?", "The setup used a 57 cm capillary with 50 cm to the detector and 75 µm ID, a 488 nm Ar-ion laser, 30 kV, 25°C, and pressure injections typically lasting 5 s.", ("57 cm", "50 cm", "75 µm", "488 nm", "30 kV", "25°C", "5 s")),
        spec("method_condition", "easy", "10.1002/elps.1150180119:fulltext:7:method:001", "For size-based CZE of polyelectrolytes, what capillary dimensions, detection wavelength, electric-field strengths, injection condition, and temperature were used?", "The method used a 50 µm ID capillary with 19.8 cm effective and 26.4 cm total length, UV detection at 214 nm, fields of 190, 380, 760, and 1140 V/cm, pressure injection at 138 kPa for 1 s, and 25.0 °C.", ("50 µm ID", "19.8 cm", "26.4 cm", "214 nm", "190, 380, 760 and 1140 V/cm", "138 kPa", "25.0 °C")),
        spec("method_condition", "hard", "10.1002/elps.200700468:fulltext:5:method:002", "For Belladonna CE-ESI-TOF-MS optimization, what pH, ammonium-acetate concentration, organic modifier, voltage, and injection condition were selected?", "The selected conditions were pH 8.5, 60 mM ammonium acetate, 5% isopropanol, 30 kV, and anodic N2 pressure injection at 50 mbar for 15 s, about 15 nL.", ("pH 8.5", "60 mM", "5% of isopropanol", "30 kV", "50 mbar", "15 s", "15 nL")),
        spec("comparison_explanation", "medium", "10.1002/elps.200700468:fulltext:5:method:002", "Why did the Belladonna CE method choose 5% rather than 10% isopropanol as organic modifier?", "The 5% isopropanol condition was chosen because adding 10% isopropanol produced longer analysis times.", ("5% of isopropanol", "optimum parameter", "10% of isopropanol", "longer analysis times")),
        spec("result_fact", "hard", "10.1002/elps.1150170622:fulltext:12:method:001", "In the capillary-temperature calculation, why was buffer resistivity not treated as temperature constant above 200 V/cm?", "At electric fields above 200 V/cm, dTr was at least 12°C; because resistivity falls by 2%/°C, that rise would reduce buffer resistivity by 24%, so constant resistivity was not valid.", ("exceeding 200 V/cm", "12 °C", "2%/°C", "24% decrease", "temperature constant")),
        spec("figure_caption", "medium", "10.1002/elps.1150170622:fulltext:23:figure:017", "In Fig. 5 of the capillary-temperature paper, what variables were plotted and what cooling condition was assumed?", "Fig. 5 plotted E and Tr pairs for T values of 40, 45, 50, 55, and 60°C under forced air cooling at 1.0 m/s.", ("Fig. 5", "40, 45, 50, 55, and 60°C", "forced air cooling", "1.0 m/s"), requires_figure=True),
        spec("method_condition", "easy", "10.1002/elps.200500579:fulltext:13:method:001", "For the microfabricated DNA electrophoresis prerun, what buffer volume and voltage-time condition were used?", "After gel formation, 30 mL of fresh 16 TBE was added to each column tank, then 5 V was applied for a 5 min prerun.", ("30 mL", "16 TBE", "5 V", "5 min")),
        spec("text_fact", "easy", "10.1002/9780471729259.mca03ms22:fulltext:1", "What are three common purposes of SDS-PAGE according to the SDS-PAGE methods chapter?", "SDS-PAGE can determine protein subunit composition, verify sample homogeneity, and purify proteins.", ("determine protein subunit composition", "verify homogeneity", "purify proteins")),
        spec("lane_band_marker", "medium", "10.1002/9780471729259.mca03ms22:fulltext:3", "In the SDS-PAGE methods chapter, why are molecular-weight size markers commonly run next to samples?", "Markers of known molecular weight are run in a separate lane so unknown protein weights can be determined by comparing migration distance to the markers.", ("molecular weight size markers", "known molecular weight", "separate lane", "determined by comparing")),
        spec("figure_caption", "medium", "10.1002/elps.1150160158:figure-bundle:001", "In Figure 1 of the automated gel electrophoresis band-width paper, what do panels A and B compare?", "Panel A uses a 2% SeaPlaque GTG agarose gel with the discontinuous Wiltfang buffer system, while panel B uses a 1% gel with 0.2x TBE.", ("Figure 1", "2% in Panel A", "1% in Panel B", "0.2 × TBE"), requires_figure=True),
        spec("lane_band_marker", "medium", "10.1002/elps.1150120617:figure-bundle:005", "In Figure 3 of the protein quantification paper, which lanes used colloidal silver and which lanes used Bradford, and how much protein was loaded per lane?", "Lanes 1-4 used colloidal silver, lanes 5-8 used Bradford, and 50 µg protein was loaded per lane.", ("Figure 3", "colloidal silver (lanes 1–4)", "Bradford (lanes 5–8)", "50 μg"), requires_figure=True),
        spec("figure_caption", "medium", "10.1002/elps.1150090404:figure-bundle:002", "In Figure 2 of the discontinuous buffer systems paper, what gel condition was used to show pBR-ladder DNA stacking?", "The figure used a 0.5% agarose HGT-P resolving gel at 0°C with RM(1, PI)=0.400 and operative pH 7.41.", ("Figure 2", "pBR-ladder DNA", "0.5 % agarose HGT-P", "0 °C", "pH = 7.41"), requires_figure=True),
        spec("comparison_explanation", "hard", "10.1002/elps.1150070806:fulltext:10:figure:004:figure:012", "In the CSF oligoclonal-band comparison, which method was judged better for detecting oligoclonal bands and what did Figure 1 compare?", "High-resolution agarose gel electrophoresis was judged better for detecting oligoclonal bands; Figure 1 compared CSF patterns from MS and NIND patients on agarose and polyacrylamide gels.", ("Figure 1", "agarose gel", "polyacrylamide gel", "high resolution agarose gel electrophoresis is the better"), requires_figure=True),
        spec("figure_caption", "medium", "10.1002/elps.11501601160:figure-bundle:002", "In Figure 2 of the large-volume horizontal gel electrophoresis paper, which gel concentration is assigned to panel A for conalbumin stacking?", "Panel A is assigned to 3.5 %T, 20%C (Bis).", ("Figure 2", "conalbumin", "(A) 3.5 %T, 20%C"), requires_figure=True),
        spec("text_fact", "medium", "10.1016/0021-9673(91)85039-i:fulltext:12:figure:003", "In the CZE voltage-buffer optimization discussion, what assumption limited the treatment of band broadening?", "It assumed only solute molecular diffusion broadened bands in CZE.", ("band-broadening mechanism", "solute molecular diffusion", "CZE")),
        spec("comparison_explanation", "hard", "10.1002/elps.1150170413:figure-bundle:002", "How did band spreading in isoelectric His differ from 0.2x TBE as field strength increased?", "In isoelectric His, dispersion was nearly independent of field strength from 15 to 60 V/cm, while in 0.2x TBE it increased sharply with field strength.", ("is nearly independent of field strength", "15 to 60 V/cm", "0.2", "TBE", "increases sharply"), requires_figure=True),
        spec("lane_band_marker", "hard", "10.1002/elps.200390054:fulltext:7:figure:002", "For Figure 1 of the triplet-repeat DNA CE paper, what marker type and main separation conditions were used?", "Figure 1 used synthetic single-stranded DNA markers with random sequence; conditions included a DB-17 coated capillary, 32.5 cm total length, 24.0 cm effective length, 0.7% w/w MC, and 50 mM buffer.", ("Figure 1", "synthetic single-stranded DNA markers", "32.5 cm total length", "24.0 cm effective length", "0.7% w/w MC", "50 mm"), requires_figure=True),
        spec("text_fact", "medium", "10.1002/elps.1150040303:figure-bundle:002", "In Figure 2 of the moving-boundary buffer-system paper, what distinguishes cases II and III?", "Case II uses stacking and resolving gels with the same leading phase but different gel concentrations; case III uses identical gel concentration with the resolving gel formed by increased trailing-ion mobility.", ("Figure 2", "(II) Stacking gel and resolving gel", "differ in gel concentration", "(III)", "identical gel concentration"), requires_figure=True),
    ]


if __name__ == "__main__":
    main()
