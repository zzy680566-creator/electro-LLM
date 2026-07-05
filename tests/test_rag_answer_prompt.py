import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from rag_answer import RetrievedChunk, build_messages, format_answer_evidence, format_chunk
from rag_answer import build_short_evidence_messages, select_short_evidence, try_direct_answer


def sample_chunk(rank=1, chunk_type="table_row_evidence", text="Prateek total protein content was 27.9%."):
    return RetrievedChunk(
        rank=rank,
        score=0.91,
        base_score=0.88,
        vector_score=0.86,
        keyword_score=0.42,
        rerank_reasons=["table_question"],
        chunk_id=f"chunk-{rank}",
        title="Grass pea protein analysis",
        text=text,
        metadata={
            "journal": "Example Journal",
            "year": "2024",
            "doi": "10.example/grasspea",
            "section": "Results",
            "chunk_type": chunk_type,
        },
    )


def test_select_short_evidence_keeps_ranked_number_dense_excerpts():
    chunks = [
        sample_chunk(
            rank=1,
            text=(
                "Grass pea also contains an undesirable and toxic non-protein amino acid called "
                "beta-N-oxalyl-L-alpha, beta-di-aminopropionic acid (ODAP) which can lead to neuro-lathyrism, "
                "a disease causing paralysis of lower limbs if consumed in high quantity "
                "(300-400 g/day) as a staple food for a long period of time (for continuous 2-4 months)."
            ),
        ),
        sample_chunk(rank=2, text="Unrelated background about electrophoresis buffers."),
    ]

    excerpts = select_short_evidence(
        "Grass pea neuro-lathyrism ODAP high quantity consumed symptoms",
        chunks,
        max_items=2,
    )

    assert excerpts[0].rank == 1
    assert "ODAP" in excerpts[0].text
    assert "300-400 g/day" in excerpts[0].text
    assert "2-4 months" in excerpts[0].text


def test_build_short_evidence_messages_excludes_full_chunk_cards():
    chunk = sample_chunk(
        text=(
            "To see the movement of protein in the gel, 0.02 per cent bromophenol blue (BPB) "
            "was added to the protein sample as a tracking dye. "
            "This trailing sentence should not force a full evidence card into the prompt."
        )
    )

    messages = build_short_evidence_messages("tracking dye concentration", [chunk], max_items=1)
    combined = "\n".join(message["content"] for message in messages)

    assert "短证据" in combined
    assert "0.02 per cent bromophenol blue" in combined
    assert "evidence_text:" not in combined
    assert "chunk_type:" not in combined


def test_try_direct_answer_handles_tracking_dye_fact_question():
    chunk = sample_chunk(
        text=(
            "To see the movement of protein in the gel, 0.02 per cent bromophenol blue (BPB) "
            "was added to the protein sample as a tracking dye."
        )
    )

    answer = try_direct_answer("在电泳实验中加入的追踪染料是什么？其浓度是多少？", [chunk])

    assert answer is not None
    assert "bromophenol blue" in answer
    assert "0.02" in answer
    assert "[1]" in answer


def test_try_direct_answer_handles_two_row_table_comparison():
    chunk = sample_chunk(
        chunk_type="table_row_evidence",
        text=(
            "Table 4 total protein content. Row Prateek: total protein content 65.4 µg/ml. "
            "Row BIO L 212 (Ratan): total protein content 78.9 µg/ml."
        ),
    )

    answer = try_direct_answer(
        "根据表4，Prateek 和 BIO L 212 (Ratan) 两个品种的总蛋白质含量分别是多少？哪一个更高？",
        [chunk],
    )

    assert answer is not None
    assert "Prateek" in answer
    assert "65.4 µg/ml" in answer
    assert "BIO L 212" in answer
    assert "78.9 µg/ml" in answer
    assert "更高" in answer
    assert "[1]" in answer


def test_try_direct_answer_handles_table_extreme_band_percent_row():
    chunk = sample_chunk(
        chunk_type="pdf_table_extreme_evidence",
        text=(
            "Page: 5 Table 3. Structured table maximum/highest evidence for column Band %. "
            "The max value in column Band % is 17.0 at row 10. "
            "Row 10: Band no.: 10; Mol. Wt. (kDa): 56.1; Relative Front (Rf): 0.318; "
            "Volume (Int): 1478205; Band %: 17.0; Lane %: 16.6."
        ),
    )

    answer = try_direct_answer(
        "根据表3（Table 3），BIO L 212 (Ratan) 品种中 Band % 最高的蛋白质条带是第几条带？它的分子量是多少？",
        [chunk],
    )

    assert answer is not None
    assert "第 10 条带" in answer
    assert "17.0" in answer
    assert "56.1 kDa" in answer
    assert "[1]" in answer


def test_try_direct_answer_handles_table_buffer_highest_temperature_lod():
    chunk = sample_chunk(
        chunk_type="pdf_table_row_evidence",
        text=(
            "Page: 4 Table 1. Parameters of eLFA with Three Buffers. "
            "Columns: buffer | LOD of eLFA, pg/mL | temperature of nitrocellulose membrane, °C. "
            "Row 3: buffer: #3. 50 mM PBS, 0.05% Triton X-100 and 0.05% HEC, pH 7.2; "
            "LOD of eLFA, pg/mL: 3800; temperature of nitrocellulose membrane, °C: 83 ± 5."
        ),
    )

    answer = try_direct_answer(
        "根据表 1（Table 1），哪一种缓冲液配方会导致硝酸纤维素膜的温度最高？其对应的 LOD 值是多少？",
        [chunk],
    )

    assert answer is not None
    assert "Buffer #3" in answer
    assert "50 mM PBS" in answer
    assert "83 ± 5 °C" in answer
    assert "3800 pg/mL" in answer
    assert "[1]" in answer


def test_try_direct_answer_selects_highest_temperature_row_from_full_table():
    chunk = sample_chunk(
        chunk_type="pdf_table_full_evidence",
        text=(
            "Page: 4 Table 1. Parameters of eLFA with Three Buffers. "
            "Row 1: buffer: #1. 50 mM sodium borate buffer, 0.05%; "
            "LOD of eLFA, pg/mL: 90; temperature of nitrocellulose membrane, °C: 35 ± 2. "
            "Row 2: buffer: #2. 50 mM Tris-Cl, 0.05% Triton X-100, 0.1% SDS, and 0.05% HEC, pH 8.2; "
            "LOD of eLFA, pg/mL: 400; temperature of nitrocellulose membrane, °C: 52 ± 2. "
            "Row 3: buffer: #3. 50 mM PBS, 0.05% Triton X-100 and 0.05% HEC, pH 7.2; "
            "LOD of eLFA, pg/mL: 3800; temperature of nitrocellulose membrane, °C: 83 ± 5."
        ),
    )

    answer = try_direct_answer(
        "根据表 1（Table 1），哪一种缓冲液配方会导致硝酸纤维素膜的温度最高？其对应的 LOD 值是多少？",
        [chunk],
    )

    assert answer is not None
    assert "Buffer #3" in answer
    assert "83 ± 5 °C" in answer
    assert "3800 pg/mL" in answer
    assert "Buffer #1" not in answer


def test_try_direct_answer_keeps_specific_buffer_row_when_not_asking_highest():
    chunk = sample_chunk(
        chunk_type="pdf_table_full_evidence",
        text=(
            "Page: 4 Table 1. Parameters of eLFA with Three Buffers. "
            "Row 1: buffer: #1. 50 mM sodium borate buffer, 0.05%; "
            "LOD of eLFA, pg/mL: 90; temperature of nitrocellulose membrane, °C: 35 ± 2. "
            "Row 2: buffer: #2. 50 mM Tris-Cl, 0.05% Triton X-100, 0.1% SDS, and 0.05% HEC, pH 8.2; "
            "LOD of eLFA, pg/mL: 400; temperature of nitrocellulose membrane, °C: 52 ± 2. "
            "Row 3: buffer: #3. 50 mM PBS, 0.05% Triton X-100 and 0.05% HEC, pH 7.2; "
            "LOD of eLFA, pg/mL: 3800; temperature of nitrocellulose membrane, °C: 83 ± 5."
        ),
    )

    answer = try_direct_answer(
        "According to Table 1, when using Buffer #1 for eLFA, what were the LOD and nitrocellulose membrane temperature?",
        [chunk],
    )

    assert answer is not None
    assert "Buffer #1" in answer
    assert "90 pg/mL" in answer
    assert "35 ± 2 °C" in answer
    assert "Buffer #3" not in answer


def test_try_direct_answer_does_not_use_total_protein_template_for_band_count_question():
    chunk = sample_chunk(
        chunk_type="table_row_evidence",
        text=(
            "Table 4 total protein content. Row Prateek: total protein content 65.4 µg/ml. "
            "Row BIO L 212 (Ratan): total protein content 78.9 µg/ml."
        ),
    )

    answer = try_direct_answer(
        "根据蛋白质分析结果，Nirmal, Prateek, BIO L-212 (Ratan) 这三个品种的蛋白质条带数量分别有什么差异？",
        [chunk],
    )

    assert answer is None


def test_try_direct_answer_handles_grass_pea_neurolathyrism_fact():
    chunk = sample_chunk(
        text=(
            "Grass pea also contains an undesirable and toxic non-protein amino acid called "
            "beta-N-oxalyl-L-alpha, beta-di-aminopropionic acid (ODAP) which can lead to neuro-lathyrism, "
            "a disease causing paralysis of lower limbs if consumed in high quantity "
            "(300-400 g/day) as a staple food for a long period of time (for continuous 2-4 months)."
        )
    )

    answer = try_direct_answer("Grass pea neuro-lathyrism ODAP high quantity consumed symptoms", [chunk])

    assert answer is not None
    assert "ODAP" in answer
    assert "300-400 g/day" in answer
    assert "2-4 months" in answer
    assert "paralysis of lower limbs" in answer


def test_try_direct_answer_uses_english_for_english_fact_question():
    chunk = sample_chunk(
        text=(
            "Grass pea also contains an undesirable and toxic non-protein amino acid called "
            "beta-N-oxalyl-L-alpha, beta-di-aminopropionic acid (ODAP) which can lead to neuro-lathyrism, "
            "a disease causing paralysis of lower limbs if consumed in high quantity "
            "(300-400 g/day) as a staple food for a long period of time (for continuous 2-4 months)."
        )
    )

    answer = try_direct_answer("What causes neuro-lathyrism in grass pea and what symptoms can it cause?", [chunk])

    assert answer is not None
    assert answer.startswith("The non-protein amino acid")
    assert "导致" not in answer


def test_try_direct_answer_handles_sds_page_slab_conditions():
    chunk = sample_chunk(
        text=(
            "Then the protein samples were run through one-dimensional SDS-PAGE in a "
            "1 mm thick gel slab (4% stacking gel= 2.5 cm height and 10% resolving gel= 5.5 cm height)."
        )
    )

    answer = try_direct_answer("SDS-PAGE gel slab thickness stacking resolving height", [chunk])

    assert answer is not None
    assert "1 mm" in answer
    assert "4%" in answer
    assert "2.5 cm" in answer
    assert "10%" in answer
    assert "5.5 cm" in answer


def test_try_direct_answer_handles_grass_pea_band_count_fact():
    chunk = sample_chunk(
        text=(
            "During protein profiling of total proteins of experimental cultivars, "
            "B-1(Nirmal) and Prateek showed 26 protein bands while 27 protein bands "
            "were found in case of BIO L-212 (Ratan)."
        )
    )

    answer = try_direct_answer("Nirmal, Prateek, BIO L-212 protein band count differences", [chunk])

    assert answer is not None
    assert "Nirmal" in answer
    assert "Prateek" in answer
    assert "26" in answer
    assert "BIO L-212" in answer
    assert "27" in answer


def test_build_messages_requires_complete_key_facts_and_numbers():
    messages = build_messages("根据表4，Prateek 的总蛋白质含量是多少？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "完整保留关键数字" in combined
    assert "不要省略品种、条件、浓度、时间、单位或比较对象" in combined
    assert "剂量、持续时间、范围值" in combined
    assert "证据里有答案时不要回答无法回答" in combined
    assert "引用必须贴在它支持的事实句末尾" in combined


def test_build_messages_keeps_english_question_answer_language():
    messages = build_messages(
        "According to Figure 3, what substance corresponds to the unassigned peak before peak C?",
        [sample_chunk(text="The unassigned peak before C is cystin, which is not further evaluated.")],
        context_chars=500,
    )
    combined = "\n".join(message["content"] for message in messages)

    assert "Answer in English because the user question is primarily English." in combined
    assert "请用中文自然回答" not in combined


def test_build_short_evidence_messages_keeps_english_question_answer_language():
    messages = build_short_evidence_messages(
        "What substance was used as an electroosmotic flow marker?",
        [sample_chunk(text="Acetone was used as electroosmotic flow marker at 2% v/v.")],
        max_items=1,
    )
    combined = "\n".join(message["content"] for message in messages)

    assert "Answer in English because the user question is primarily English." in combined
    assert "请用中文直接回答" not in combined


def test_build_messages_discourages_unasked_alternative_protocols():
    messages = build_messages("凝胶板厚度和分离胶、浓缩胶条件是什么？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "不要补充用户未询问的其他实验方案" in combined
    assert "优先回答最直接命中问题的证据" in combined


def test_build_messages_forbids_generic_wording_for_factual_parameter_answers():
    messages = build_messages("凝胶板厚度和分离胶、浓缩胶条件是什么？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "事实参数题" in combined
    assert "不要使用“通常”“一般”“常设”“也有研究”" in combined
    assert "写成“该研究使用”或“文献中为”" in combined


def test_build_messages_requires_all_numbers_ranges_units_and_durations():
    messages = build_messages("长期大量食用会导致什么症状？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "如果证据句包含多个数字、范围、单位或持续时间" in combined
    assert "必须逐个保留" in combined
    assert "不要用“长期”“较长时间”“一定浓度”“适量”等概括词替代" in combined


def test_build_messages_disallows_unasked_evidence_gap_notes_for_factual_answers():
    messages = build_messages("三个品种的蛋白质条带数量分别是多少？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "事实题只回答直接答案" in combined
    assert "不要主动补充“其他资料未提供”" in combined
    assert "除非用户询问证据充分性" in combined


def test_format_answer_evidence_extracts_number_dense_answer_sentence():
    chunk = sample_chunk(
        text=(
            "Grass pea is prized for protein content. "
            "Grass pea also contains an undesirable and toxic non-protein amino acid called "
            "β-N-oxalyl-L-α, β-di-aminopropionic acid (ODAP) which can lead to neuro-lathyrism, "
            "a disease causing paralysis of lower limbs if consumed in high quantity "
            "(300-400 g/day) as a staple food for a long period of time (for continuous 2-4 months). "
            "The ODAP content ranged from 1.55 to 20.8 mg/g seeds."
        )
    )

    evidence = format_answer_evidence(
        "Grass pea neuro-lathyrism ODAP high quantity consumed symptoms",
        [chunk],
        max_items=1,
    )

    assert "优先证据摘录" in evidence
    assert "[1]" in evidence
    assert "ODAP" in evidence
    assert "300-400 g/day" in evidence
    assert "2-4 months" in evidence


def test_build_messages_places_answer_evidence_before_full_context():
    chunk = sample_chunk(
        text=(
            "Then the protein samples were run through one-dimensional SDS-PAGE in a "
            "1 mm thick gel slab (4% stacking gel = 2.5 cm height and 10% resolving gel = 5.5 cm height)."
        )
    )

    messages = build_messages("SDS-PAGE gel slab thickness stacking resolving height", [chunk], context_chars=500)
    user_content = messages[1]["content"]

    assert "优先证据摘录" in user_content
    assert user_content.index("优先证据摘录") < user_content.index("检索资料")
    assert "1 mm thick gel slab" in user_content
    assert "10% resolving gel = 5.5 cm" in user_content


def test_build_messages_has_table_reading_rules_for_row_and_column_values():
    messages = build_messages("根据表4，Prateek 和 BIO L 212 哪个总蛋白质含量更高？", [sample_chunk()], context_chars=500)
    combined = "\n".join(message["content"] for message in messages)

    assert "表格问题" in combined
    assert "先定位列名" in combined
    assert "再读取同一行对应单元格" in combined
    assert "不要按数字位置猜测" in combined


def test_format_chunk_uses_compact_evidence_card_labels():
    card = format_chunk(sample_chunk(text="BIO L 212 total protein content was 28.7%."), context_chars=500)

    assert "[1]" in card
    assert "title: Grass pea protein analysis" in card
    assert "doi: 10.example/grasspea" in card
    assert "chunk_type: table_row_evidence" in card
    assert "evidence_text: BIO L 212 total protein content was 28.7%." in card
    assert "检索分数" not in card
