from tools.annotate_topic_tags import annotate_rows, tag_distribution


def test_annotate_rows_adds_document_and_chunk_tags():
    rows = [
        {
            "chunk_id": "doc1:fulltext:1",
            "record_id": "doc1",
            "title": "Improving SDS-PAGE transfer for weak western blot signal",
            "text": (
                "Troubleshooting weak bands after western blot transfer. "
                "PVDF membranes and methanol concentration were adjusted."
            ),
            "metadata": {"section": "Troubleshooting", "chunk_type": "body"},
        },
        {
            "chunk_id": "doc1:fulltext:2",
            "record_id": "doc1",
            "title": "Improving SDS-PAGE transfer for weak western blot signal",
            "text": "Electrophoresis was performed in a 10% gel at 120 V.",
            "metadata": {"section": "Methods", "chunk_type": "method_evidence"},
        },
    ]

    annotated = annotate_rows(rows)
    first_metadata = annotated[0]["metadata"]
    second_metadata = annotated[1]["metadata"]

    assert "SDS-PAGE" in first_metadata["document_topic_tags"]
    assert "Western-transfer" in first_metadata["document_topic_tags"]
    assert "Western-transfer" in first_metadata["topic_tags"]
    assert "troubleshooting" in first_metadata["intent_tags"]
    assert "protocol" in second_metadata["intent_tags"]
    assert "troubleshooting" not in second_metadata["intent_tags"]
    assert second_metadata["document_topic_tags"] == first_metadata["document_topic_tags"]


def test_tag_distribution_counts_document_and_chunk_tags():
    rows = annotate_rows(
        [
            {
                "chunk_id": "doc1:fulltext:1",
                "record_id": "doc1",
                "title": "Blue native PAGE protein complex protocol",
                "text": "Blue native PAGE used Coomassie G-250 to preserve protein complexes.",
                "metadata": {"section": "Protocol", "chunk_type": "methods"},
            }
        ]
    )

    distribution = tag_distribution(rows)

    assert distribution["document_topic_tags"]["Blue-Native-PAGE"] == 1
    assert distribution["topic_tags"]["Blue-Native-PAGE"] == 1
    assert distribution["intent_tags"]["protocol"] == 1
