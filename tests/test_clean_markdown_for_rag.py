from tools.clean_markdown_for_rag import clean_markdown


def test_vendor_faq_cleaning_removes_commercial_noise_but_keeps_troubleshooting_content():
    markdown = """
# Technical Support Center: SDS-PAGE Troubleshooting

Author: BenchChem Technical Support Team.
Date: April 2026
Compound of Interest
Compound Name: Sodium dodecyl sulfate
CAS No.: 12738-53-3
Cat. No.: B089199
Get Quote

Q1: What causes vertical streaking in SDS-PAGE gel lanes?
Vertical streaking is often caused by overloaded samples, incomplete denaturation,
or excessive salt in the sample. Reduce the protein load, prepare fresh sample
buffer, and heat samples under reducing conditions.
"""

    result = clean_markdown(markdown, profile="vendor_faq_guide", source_path="manuals_and_guides/example.md")

    assert "Get Quote" not in result.cleaned_markdown
    assert "Cat. No." not in result.cleaned_markdown
    assert "Compound of Interest" not in result.cleaned_markdown
    assert "What causes vertical streaking" in result.cleaned_markdown
    assert "Reduce the protein load" in result.cleaned_markdown
    assert result.report["profile"] == "vendor_faq_guide"
    assert result.report["removed_blocks"] >= 1


def test_protocol_cleaning_removes_web_residue_but_keeps_steps():
    markdown = """
# SDS-PAGE Gel Electrophoresis

Create & collaborate more with a free account
Edit and publish protocols, collaborate in communities, share insights through comments.
License: This is an open access protocol distributed under the terms of the Creative Commons Attribution License.

1. Prepare a 12% polyacrylamide gel.
2. Mix protein sample with SDS sample buffer.
3. Run electrophoresis at 120 V until the dye front reaches the bottom.
"""

    result = clean_markdown(markdown, profile="protocol", source_path="unpaywall_protocol.md")

    assert "Create & collaborate" not in result.cleaned_markdown
    assert "Creative Commons Attribution License" not in result.cleaned_markdown
    assert "Prepare a 12% polyacrylamide gel" in result.cleaned_markdown
    assert "Run electrophoresis at 120 V" in result.cleaned_markdown


def test_research_article_profile_keeps_method_reagent_identifiers():
    markdown = """
## Methods

Proteins were separated by SDS-PAGE and transferred to PVDF membranes.
The membrane was incubated with anti-tubulin antibody (Cat. No. T5168)
in TBST for 1 h at room temperature.
"""

    result = clean_markdown(markdown, profile="research_article", source_path="paper.md")

    assert "Cat. No. T5168" in result.cleaned_markdown
    assert "PVDF membranes" in result.cleaned_markdown
    assert result.report["removed_blocks"] == 0


def test_technical_handbook_cleaning_removes_handbook_noise_and_ordering_tables():
    markdown = """
# Protein gel electrophoresis handbook

45

Learn more at thermofisher.com/proteinstains

For Research Use Only. Not for use in diagnostic procedures. © 2016–2026 Thermo Fisher Scientific Inc. All rights reserved.
All trademarks are the property of Thermo Fisher Scientific and its subsidiaries unless otherwise specified.

Contents
Electrophoresis overview
4
Choosing the right protein gel
8
Ordering information
78

Ordering information
Product
Quantity
Cat. No.
Bolt 8% Bis-Tris Plus Gels, 10-well
10 gels
NW00080BOX
NuPAGE 10% Bis-Tris Protein Gels, 1.0 mm, 10-well
10 gels
NP0301BOX
"""

    result = clean_markdown(markdown, profile="technical_handbook", source_path="thermo_handbook.md")

    assert "45" not in result.cleaned_markdown
    assert "Learn more at thermofisher.com" not in result.cleaned_markdown
    assert "For Research Use Only" not in result.cleaned_markdown
    assert "All trademarks are the property" not in result.cleaned_markdown
    assert "Contents" not in result.cleaned_markdown
    assert "Cat. No." not in result.cleaned_markdown
    assert "NW00080BOX" not in result.cleaned_markdown
    assert result.report["rules_hit"]["page_number"] >= 1
    assert result.report["rules_hit"]["ordering_table"] >= 1


def test_technical_handbook_cleaning_keeps_troubleshooting_and_parameter_blocks():
    markdown = """
Troubleshooting tips
Observation
Possible cause
Suggested solution
Protein bands lose resolution, lanes have streaks and are not straight
Too much protein loaded per lane
Reduce the sample loads. The maximum recommended sample load for optimal resolution in mini gels is 0.5 µg per band or about 10–15 µg of cell lysate per lane.

Buffer recipes
NuPAGE MES SDS Running Buffer
50 mM MES
50 mM Tris Base
0.1% SDS
Run mini gels at 200 V for 35 minutes.
"""

    result = clean_markdown(markdown, profile="technical_handbook", source_path="thermo_handbook.md")

    assert "Observation" in result.cleaned_markdown
    assert "Possible cause" in result.cleaned_markdown
    assert "Suggested solution" in result.cleaned_markdown
    assert "Protein bands lose resolution" in result.cleaned_markdown
    assert "Too much protein loaded" in result.cleaned_markdown
    assert "Reduce the sample loads" in result.cleaned_markdown
    assert "NuPAGE MES SDS Running Buffer" in result.cleaned_markdown
    assert "50 mM MES" in result.cleaned_markdown
    assert "200 V for 35 minutes" in result.cleaned_markdown


def test_technical_handbook_cleaning_removes_markdown_heading_and_table_ordering_noise():
    markdown = """
## Learn more at thermofisher.com/tricine

## Ordering information

|**Product**<br>**Quantity**<br>**Cat. No.**|**Product**<br>**Quantity**<br>**Cat. No.**|
|---|---|
|Bolt 8% Bis-Tris Plus Gels, 10-well<br>10 gels<br>NW00080BOX|Bolt 10% Bis-Tris Plus Gels, 10-well<br>10 gels<br>NW00100BOX|

**Product Quantity Cat. No.**

|NuPAGE 10% Bis-Tris Protein Gels, 1.0 mm,<br>10-well|10 gels|NP0301BOX|
"""

    result = clean_markdown(markdown, profile="technical_handbook", source_path="thermo_handbook.md")

    assert "Learn more at thermofisher.com" not in result.cleaned_markdown
    assert "Ordering information" not in result.cleaned_markdown
    assert "Cat. No." not in result.cleaned_markdown
    assert "NW00080BOX" not in result.cleaned_markdown
    assert "NP0301BOX" not in result.cleaned_markdown
    assert result.report["rules_hit"]["vendor_learn_more_link"] >= 1
    assert result.report["rules_hit"]["ordering_table"] >= 1


def test_technical_handbook_cleaning_removes_embedded_vendor_learn_more_noise():
    markdown = """
Download the technical reference guide for all available protein assays Learn more at thermofisher.com/proteinassays

Run mini gels at 200 V for 35 minutes.
"""

    result = clean_markdown(markdown, profile="technical_handbook", source_path="thermo_handbook.md")

    assert "Learn more at thermofisher.com" not in result.cleaned_markdown
    assert "technical reference guide" not in result.cleaned_markdown
    assert "Run mini gels at 200 V for 35 minutes" in result.cleaned_markdown
