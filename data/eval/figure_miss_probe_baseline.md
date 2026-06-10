# Full-text QA Retrieval Evaluation

- Vector DB: `data\vector\rag_mainline_literature_candidate_bge.sqlite3`
- QA file: `data\eval\figure_miss_probe_questions.jsonl`
- Results: `data\eval\figure_miss_probe_baseline.jsonl`
- Questions: 3
- Top-k: 5
- Candidate-k: 60
- Scope routing: `on`
- Scope doc-k: 6
- Score: `0.7 * vector + 0.3 * keyword + type_boost`
- Rerank: `query-aware second stage for figure/table/number/method evidence`
- Type boosts: `table:0.04,figure_context:0.04,methods:0.02,results:0.02,abstract:0.01,abbreviations:-0.04`

## Summary

| Metric | Result |
|---|---:|
| Quote Top1 | 0/3 = 0.0% |
| Quote Top3 | 0/3 = 0.0% |
| Quote Top5 | 0/3 = 0.0% |
| Normalized Quote Top1 | 1/3 = 33.3% |
| Normalized Quote Top3 | 2/3 = 66.7% |
| Normalized Quote Top5 | 2/3 = 66.7% |
| Token Top1 | 0/3 = 0.0% |
| Token Top3 | 0/3 = 0.0% |
| Token Top5 | 0/3 = 0.0% |

## By Type

| Type | Questions | Token Top3 | Token Top5 |
|---|---:|---:|---:|
| 图释关联题 | 3 | 0/3 = 0.0% | 0/3 = 0.0% |

## By Route

| Route | Questions |
|---|---:|
| `medium_anchor_first:medium` | 3 |

## Top3 Miss Diagnostics

### Miss 1

- Type: `图释关联题`
- Route: `medium_anchor_first` / `medium`
- Candidate DOIs: `10.1002/elps.202200255, 10.1002/elps.1150120617, 10.2198/jelectroph.69.17, 10.1002/elps.1150030203, 10.1021/acs.langmuir.5c04934, 10.1002/elps.1150061109`
- Scope size: `14571` / `14571`
- Best quote overlap in Top5: `0.455`
- Best normalized quote overlap in Top5: `1.000`
- Token Top5 hit: `False`

**Question**

> 根据图 1A (Fig. 1A) 的图注说明，实验使用的天然琼脂糖凝胶的浓度是多少？每孔中加载了多少微克的各种蛋白质 (BSA, IgG, LYZ)？

**Expected Answer**

> 实验使用 1% agarose native gel electrophoresis；每孔加载 4 μg 的 BSA、IgG 和 LYZ。

**Evidence Quote**

> 1% agarose native gel electrophoresis of BSA, IgG (murine monoclonal), LYZ (lysozyme) using six different running buffers. Four μg of each protein were loaded per well.

**Top Retrieved Chunks**

| Rank | Chunk | Type | DOI | Score | Quote Overlap | Normalized Overlap | Assets | Exact Quote | Normalized Quote |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `10.2198/jelectroph.69.17:figure-bundle:002` | `figure_bundle_evidence` | `10.2198/jelectroph.69.17` | 0.9024 | 0.455 | 1.000 | 0 | False | True |
| 2 | `10.1002/elps.1150120617:figure-bundle:002` | `figure_bundle_evidence` | `10.1002/elps.1150120617` | 0.8860 | 0.227 | 1.000 | 0 | False | True |
| 3 | `10.1002/elps.1150120617:fulltext:7` | `figure_context` | `10.1002/elps.1150120617` | 0.8252 | 0.273 | 1.000 | 2 | False | True |
| 4 | `10.2198/jelectroph.69.17:fulltext:18:figure:002:figure:006` | `figure_evidence` | `10.2198/jelectroph.69.17` | 0.8109 | 0.273 | 1.000 | 0 | False | True |
| 5 | `10.2198/jelectroph.69.17:fulltext:18:method:011:figure:008` | `figure_evidence` | `10.2198/jelectroph.69.17` | 0.8109 | 0.273 | 1.000 | 0 | False | True |

**Top 1 Preview**

- Chunk: `10.2198/jelectroph.69.17:figure-bundle:002`
- Section: `RESULTS`

> Figure bundle: Figure 1a Sections: RESULTS Captions: Text mentions: - Agarose native gel electrophoresis was also performed using a standard polyacrylamide gel buffer system. In the 25 mM Tris/192 mM Gly (pH 8.3) buffer, as shown in Fig. 1A, both BSA and IgG migrated toward the anode, as they were acidic relative to the running pH of 8.3, forming well-defined bands. In contrast, the basic LYZ protein moving toward the cathode exhibited extensive smearing and tailing. Similar results were observed with the 1×TAE...

**Top 2 Preview**

- Chunk: `10.1002/elps.1150120617:figure-bundle:002`
- Section: `**Quantification of proteins in sample buffer for sodium dodecyl sulfate-polyacrylamide gel electrophoresis**`

> Figure bundle: Figure 1a Sections: **Quantification of proteins in sample buffer for sodium dodecyl sulfate-polyacrylamide gel electrophoresis** Captions: Text mentions: - The staining intensity of standard amounts of protein bound to the NC membrane was consistent, and as little as 0.4 ng was easily detectable in the case of BSA (Fig. 1A). - Section: **Quantification of proteins in sample buffer for sodium dodecyl sulfate-polyacrylamide gel electrophoresis** The staining intensity of standard amounts of protein...

**Top 3 Preview**

- Chunk: `10.1002/elps.1150120617:fulltext:7`
- Section: `**Quantification of proteins in sample buffer for sodium dodecyl sulfate-polyacrylamide gel electrophoresis**`

> record. The staining intensity of standard amounts of protein bound to the NC membrane was consistent, and as little as 0.4 ng was easily detectable in the case of BSA (Fig. 1A). The centers of the dots were often clear, as demonstrated on superimposed densitometric scans of the spots (Fig. 1B), but the standard error (SE) of the mean in repeated density measurements was less than $\pm$ 3%. There were some variations in the detection limits of proteins immobilized on different sheets of the NC membrane; conseque...

**Top 4 Preview**

- Chunk: `10.2198/jelectroph.69.17:fulltext:18:figure:002:figure:006`
- Section: `RESULTS`

> Section: RESULTS In the 25 mM Tris/192 mM Gly (pH 8.3) buffer, as shown in Fig. 1A, both BSA and IgG migrated toward the anode, as they were acidic relative to the running pH of 8.3, forming well-defined bands. In contrast, the basic LYZ protein moving toward the cathode exhibited extensive smearing and tailing.

**Top 5 Preview**

- Chunk: `10.2198/jelectroph.69.17:fulltext:18:method:011:figure:008`
- Section: `RESULTS`

> Section: RESULTS In the 25 mM Tris/192 mM Gly (pH 8.3) buffer, as shown in Fig. 1A, both BSA and IgG migrated toward the anode, as they were acidic relative to the running pH of 8.3, forming well-defined bands. In contrast, the basic LYZ protein moving toward the cathode exhibited extensive smearing and tailing.

### Miss 2

- Type: `图释关联题`
- Route: `medium_anchor_first` / `medium`
- Candidate DOIs: `10.1002/elps.202200255, 10.2198/jelectroph.69.17, 10.1021/acs.langmuir.5c04934, 10.1002/elps.200305558, 10.1002/elps.1150040303, 10.1002/elps.200500579`
- Scope size: `14571` / `14571`
- Best quote overlap in Top5: `0.455`
- Best normalized quote overlap in Top5: `0.750`
- Token Top5 hit: `False`

**Question**

> 结合正文中对图 1B 结果的描述，在 25 mM Tris/192 mM Gly (pH 8.3) 缓冲液条件下，为什么总体而言 IgG-1 和 IgG-2 几乎没有向凝胶内迁移，而 IgG-1 却出现向阳极迁移的现象？

**Expected Answer**

> 因为运行 pH 8.3 接近 IgG-1 和 IgG-2 的 pI，所以总体迁移很小；IgG-1 的 pI 为 7.2，低于 pH 8.3，因此带酸性并向阳极迁移。

**Evidence Quote**

> In both Tris/Gly (pH 8.3) and TAE (pH 8.3) buffers, IgG-1 and IgG-2 showed little to no migration into the gel due to the running pH of 8.3 being too close to their respective pI values. Notably, IgG-1 migrated toward the anode, likely due to its acidic pI (7.2) relative to the running pH of 8.3.

**Top Retrieved Chunks**

| Rank | Chunk | Type | DOI | Score | Quote Overlap | Normalized Overlap | Assets | Exact Quote | Normalized Quote |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `10.2198/jelectroph.69.17:figure-bundle:003` | `figure_bundle_evidence` | `10.2198/jelectroph.69.17` | 0.9055 | 0.364 | 0.750 | 0 | False | False |
| 2 | `10.2198/jelectroph.69.17:figure-bundle:002` | `figure_bundle_evidence` | `10.2198/jelectroph.69.17` | 0.8698 | 0.455 | 0.500 | 0 | False | False |
| 3 | `10.2198/jelectroph.69.17:figure-bundle:002:figure:013` | `figure_evidence` | `10.2198/jelectroph.69.17` | 0.8375 | 0.394 | 0.500 | 0 | False | False |
| 4 | `10.2198/jelectroph.69.17:fulltext:21` | `figure_context` | `10.2198/jelectroph.69.17` | 0.7858 | 0.424 | 0.750 | 1 | False | False |
| 5 | `10.1021/acs.langmuir.5c04934:fulltext:9` | `figure_context` | `10.1021/acs.langmuir.5c04934` | 0.7758 | 0.121 | 0.250 | 2 | False | False |

**Top 1 Preview**

- Chunk: `10.2198/jelectroph.69.17:figure-bundle:003`
- Section: `RESULTS`

> Figure bundle: Figure 1b Sections: RESULTS Captions: Text mentions: - Additionally, the effects of running buffers on agarose native gel electrophoresis performance were evaluated using three rabbit monoclonal antibodies with different p*I*s (7.2, 7.4, and 8.5) under a 70 min electrophoresis run. Fig. 1B shows the results with the six different buffers. Comparing these six buffers, the band shape and mobility appeared to be optimal with 0.1 M His/0.1 M MES (pH 6.1). In more detail, using the 0.1 M His/0.1 M MES...

**Top 2 Preview**

- Chunk: `10.2198/jelectroph.69.17:figure-bundle:002`
- Section: `RESULTS`

> Figure bundle: Figure 1a Sections: RESULTS Captions: Text mentions: - Agarose native gel electrophoresis was also performed using a standard polyacrylamide gel buffer system. In the 25 mM Tris/192 mM Gly (pH 8.3) buffer, as shown in Fig. 1A, both BSA and IgG migrated toward the anode, as they were acidic relative to the running pH of 8.3, forming well-defined bands. In contrast, the basic LYZ protein moving toward the cathode exhibited extensive smearing and tailing. Similar results were observed with the 1×TAE...

**Top 3 Preview**

- Chunk: `10.2198/jelectroph.69.17:figure-bundle:002:figure:013`
- Section: `RESULTS`

> Section: RESULTS In the 25 mM Tris/192 mM Gly (pH 8.3) buffer, as shown in Fig. 1A, both BSA and IgG migrated toward the anode, as they were acidic relative to the running pH of 8.3, forming well-defined bands. In contrast, the basic LYZ protein moving toward the cathode exhibited extensive smearing and tailing.

**Top 4 Preview**

- Chunk: `10.2198/jelectroph.69.17:fulltext:21`
- Section: `RESULTS`

> Gly (pH 8.3). However, IgG-2 remained near the well and the band shapes of IgG-1 and IgG-3 were fuzzy. In 1xTAE, both IgG-1 and IgG-2 showed little mobility even after 70 min run. Overall, the band shape, total mobility and resolution appeared to be optimal on both 50 and 70 min run with 0.1 M His/0.1 M MES (pH 6.1), although resolution was better with 25 mM Tris/192 mM Gly ![](_page_3_Figure_1.jpeg) Fig. 1. Agarose native gel electrophoresis of protein in six different running buffers.

**Top 5 Preview**

- Chunk: `10.1021/acs.langmuir.5c04934:fulltext:9`
- Section: `**3. RESULTS AND DISCUSSION**`

> # **3. RESULTS AND DISCUSSION** **3.1. Impact of Joule Heating on eLFA.** LFA in a doubleantigen sandwich format was used to detect IgG specific to hepatitis B surface antigen (HBsAg).[19](#page-8-0) The test strips contained immobilized HBsAg on the nitrocellulose membrane. Healthy human serum spiked with anti-HBsAg IgG was used as the sample. The assay involved two consecutive affinity interaction stages on the membrane (Figure 1). ![](_page_1_Picture_12.jpeg) Figure 1. Principle of eLFA. (A) Formation of HBsA...

### Miss 3

- Type: `图释关联题`
- Route: `medium_anchor_first` / `medium`
- Candidate DOIs: `10.1002/elps.202200255, 10.1002/1522-2683(200201)23:1<49::aid-elps49>3.0.co;2-s, 10.1002/elps.1150040303, 10.1002/elps.1150160185, 10.1002/elps.11501601160, 10.1002/elps.11501601302`
- Scope size: `14571` / `14571`
- Best quote overlap in Top5: `0.160`
- Best normalized quote overlap in Top5: `1.000`
- Token Top5 hit: `False`

**Question**

> 图1（Fig. 1）的图释指出，在所有的凝胶分析中，1号到4号泳道分别加载了什么样本及缓冲液组合？

**Expected Answer**

> 1 号到 4 号泳道依次为 IgG2/LDS 4X、IgG2/SDS 5X、IgG1/LDS 4X、IgG1/SDS 5X。

**Evidence Quote**

> In all gels, samples were loaded according to this order: 1. IgG2/LDS 4X 2. IgG2/SDS 5X 3. IgG1/LDS 4X 4. IgG1/SDS 5X, Treatment with or without PNGase-F, Tris-Glycine or Tris-Acetate system is also defined in picture.

**Top Retrieved Chunks**

| Rank | Chunk | Type | DOI | Score | Quote Overlap | Normalized Overlap | Assets | Exact Quote | Normalized Quote |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 1 | `10.1002/elps.1150120914:figure-bundle:001` | `figure_bundle_evidence` | `10.1002/elps.1150120914` | 0.8148 | 0.160 | 0.800 | 1 | False | False |
| 2 | `10.1002/elps.11501601160:fulltext:11` | `figure_context` | `10.1002/elps.11501601160` | 0.7491 | 0.120 | 1.000 | 2 | False | True |
| 3 | `10.1002/elps.1150120914:fulltext:4:figure:003:figure:012` | `figure_evidence` | `10.1002/elps.1150120914` | 0.7292 | 0.160 | 0.800 | 1 | False | False |
| 4 | `10.1002/elps.1150120914:fulltext:4:figure:004:figure:015` | `figure_evidence` | `10.1002/elps.1150120914` | 0.7292 | 0.160 | 0.800 | 1 | False | False |
| 5 | `10.1002/elps.1150120914:fulltext:4:method:003:figure:018` | `figure_evidence` | `10.1002/elps.1150120914` | 0.7292 | 0.160 | 0.800 | 1 | False | False |

**Top 1 Preview**

- Chunk: `10.1002/elps.1150120914:figure-bundle:001`
- Section: `**A modified method of genomic DNA preparation in agarose inserts for pulse field gel electrophoresis**`

> Figure bundle: Figure 1 Sections: **A modified method of genomic DNA preparation in agarose inserts for pulse field gel electrophoresis** | **References** Images: _page_1_Figure_4.jpeg Assets: data\fulltext\assets_literature_marker\10.1002_elps.1150120914_46367fe473\marker_image_0001_840881a5.png Captions: - Figure 1 shows the Cspl (obtained from M.Nelson,University of Chicago) digestion pattern of two different *Staphylococcus* strains, *S. warneri* LK478 and *S. cohnii* **MCS4,** after PFGE. An identical diges...

**Top 2 Preview**

- Chunk: `10.1002/elps.11501601160:fulltext:11`
- Section: `2.6 Data processing`

> ### 2.6 Data processing Mobility was calculated from the migration distances and times given by the output of the HPGE-1000 appa- ![](_page_1_Figure_13.jpeg) Figure 1. Concentrator module of the HPGE-1000 apparatus [11] used as a large-volume stacking gel reservoir: A Plexiglas reservoir (dimensions in mm) is bonded onto the sample applicator of the HPGE-1000 apparatus. Reservoir volume for each of the 8 lanes of that apparatus is 17 mL, filled in the present application with 3 mL stacking gel and the remaining...

**Top 3 Preview**

- Chunk: `10.1002/elps.1150120914:fulltext:4:figure:003:figure:012`
- Section: `**References**`

> Section: **References** Images: _page_1_Figure_4.jpeg Assets: data\fulltext\assets_literature_marker\10.1002_elps.1150120914_46367fe473\marker_image_0001_840881a5.png Figure 1. PFGE separated Cspl-digested fragments of DNA in agarose inserts from S. warneri and S. cohnii. Electrophoresis was in 1.3% agarose and at constant voltage (220 V) in $1/4 \times 0.01$ m Tris, 0.001 m EDTA. 0.004 m acetic acid, pH 8, buffer. The Gene Line TAFE (Beckman) system originally developed by Gardiner [5] was used for PFGE experim...

**Top 4 Preview**

- Chunk: `10.1002/elps.1150120914:fulltext:4:figure:004:figure:015`
- Section: `**References**`

> Section: **References** Images: _page_1_Figure_4.jpeg Assets: data\fulltext\assets_literature_marker\10.1002_elps.1150120914_46367fe473\marker_image_0001_840881a5.png Figure 1. PFGE separated Cspl-digested fragments of DNA in agarose inserts from S. warneri and S. cohnii. Electrophoresis was in 1.3% agarose and at constant voltage (220 V) in $1/4 \times 0.01$ m Tris, 0.001 m EDTA. 0.004 m acetic acid, pH 8, buffer. The Gene Line TAFE (Beckman) system originally developed by Gardiner [5] was used for PFGE experim...

**Top 5 Preview**

- Chunk: `10.1002/elps.1150120914:fulltext:4:method:003:figure:018`
- Section: `**References**`

> Section: **References** Images: _page_1_Figure_4.jpeg Assets: data\fulltext\assets_literature_marker\10.1002_elps.1150120914_46367fe473\marker_image_0001_840881a5.png Figure 1. PFGE separated Cspl-digested fragments of DNA in agarose inserts from S. warneri and S. cohnii. Electrophoresis was in 1.3% agarose and at constant voltage (220 V) in $1/4 \times 0.01$ m Tris, 0.001 m EDTA. 0.004 m acetic acid, pH 8, buffer. The Gene Line TAFE (Beckman) system originally developed by Gardiner [5] was used for PFGE experim...

