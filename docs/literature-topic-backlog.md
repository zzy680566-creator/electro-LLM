# 电泳文献待补充主题清单

本清单用于指导后续文献扩库、DOI 筛选、全文下载和 RAG 入库。依据当前已入库文献与向量库覆盖情况整理。

当前已入库主库偏强：毛细管电泳、缓冲液/电压/电流/温度、琼脂糖 DNA 分离、部分 SDS-PAGE 方法参数。

当前主要短板：SDS-PAGE 实操排障、制胶/聚合/染色/转膜、Native/BN-PAGE、IEF/2D、RNA/PFGE、安全 SOP、临床电泳。

## P0：优先补充

### SDS-PAGE 实操排障

- 当前问题：库里有 SDS-PAGE 方法和条件，但真正排障证据偏少。
- 需要覆盖：条带拖尾、弥散、smiling、无条带、弱带、多条带、分辨率差、样品过载、盐污染、蛋白降解、还原/非还原异常。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `SDS-PAGE troubleshooting band smearing distorted bands`
  - `SDS-PAGE no bands weak bands troubleshooting`
  - `non-reducing SDS-PAGE artifact bands causes`
  - `SDS-PAGE poor resolution sample overload salt troubleshooting`
- 筛选标准：
  - 优先 protocol、methods、troubleshooting guide、review。
  - 优先包含现象-原因-处理方案的文献。
  - 只把 SDS-PAGE 当表达验证工具、没有条件或异常讨论的论文降级。

### 聚丙烯酰胺制胶与聚合问题

- 当前问题：新 raw 候选已有相关 DOI，但尚未筛选入库。
- 需要覆盖：胶不凝、聚合不完全、气泡、漏胶、APS/TEMED、脱气、胶浓度选择、stacking/resolving gel 制备。
- 适合 evidence layers：`cause`、`fix`、`parameter`
- 建议检索式：
  - `polyacrylamide gel polymerization electrophoresis troubleshooting`
  - `PAGE gel casting bubbles polymerization APS TEMED`
  - `polyacrylamide gel electrophoresis gel preparation troubleshooting`
- 筛选标准：
  - 优先与电泳胶制备直接相关，不要普通材料学 polyacrylamide hydrogel。
  - 需要有制胶参数、聚合条件或失败原因。

### Western blot / 转膜排障

- 当前问题：当前库能命中 transfer 条件，但弱信号、高背景、转膜不完全的 cause/fix 证据不足。
- 需要覆盖：湿转/半干转、PVDF/NC 膜、转膜电流/时间、甲醇/SDS、蛋白分子量、弱信号、高背景、转膜不完全。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `western blot transfer troubleshooting weak signal high background`
  - `electrotransfer high molecular weight protein troubleshooting`
  - `western blot transfer buffer methanol SDS PVDF troubleshooting`
- 筛选标准：
  - 优先 transfer protocol 和 troubleshooting guide。
  - 单纯抗体孵育或信号通路 Western 应降级，除非包含转膜条件或故障处理。

## P1：第二批补充

### Native PAGE / Blue Native PAGE

- 当前问题：当前向量库中 Native/BN-PAGE DOI 很少。
- 需要覆盖：蛋白复合物保持、膜蛋白复合物、Coomassie G-250、去垢剂、阴极/阳极缓冲液、复合物解离、迁移异常。
- 适合 evidence layers：`cause`、`fix`、`parameter`
- 建议检索式：
  - `blue native PAGE troubleshooting protein complex`
  - `native PAGE protein complex buffer troubleshooting`
  - `BN-PAGE membrane protein complex detergent conditions`
- 筛选标准：
  - 优先讲 BN-PAGE 方法、缓冲液、复合物稳定性的文献。
  - 只用 BN-PAGE 作为结果图的应用论文降级。

### IEF / 2D gel electrophoresis

- 当前问题：有少量 IEF/2D 文献，但排障化不足。
- 需要覆盖：streaking、水平/垂直条纹、样品盐分、尿素/CHAPS/DTT、IPG 条水化、还原烷基化、蛋白沉淀。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `2D gel electrophoresis streaking troubleshooting`
  - `isoelectric focusing troubleshooting salt sample preparation`
  - `IPG strip rehydration 2D gel electrophoresis troubleshooting`
- 筛选标准：
  - 优先 2D/IEF 方法优化和样品制备问题。
  - 普通蛋白质组学应用论文降级，除非包含方法问题或优化。

### 染色、脱色与成像

- 当前问题：Coomassie、silver stain 等有零散命中，但不成体系。
- 需要覆盖：Coomassie、银染、荧光染色、背景高、染色浅、脱色过度、凝胶成像、定量误差。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `Coomassie staining high background gel troubleshooting`
  - `silver staining polyacrylamide gel troubleshooting background`
  - `SDS-PAGE gel staining destaining weak bands`
- 筛选标准：
  - 优先和 PAGE/SDS-PAGE 直接相关的染色方法。
  - 普通成像算法或非电泳染色论文降级。

## P2：专题补充

### RNA / 变性琼脂糖凝胶

- 当前问题：当前 RNA/denaturing gel 覆盖几乎为空。
- 需要覆盖：RNA 完整性、rRNA 条带、RNA 降解、变性胶、甲醛胶、gDNA contamination。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `RNA agarose gel electrophoresis troubleshooting degradation`
  - `denaturing agarose gel RNA no bands troubleshooting`
  - `formaldehyde agarose gel RNA electrophoresis protocol`
- 筛选标准：
  - 优先 RNA 质量判断和变性胶 protocol。

### PFGE / 大片段 DNA

- 当前问题：当前 PFGE 只少量覆盖。
- 需要覆盖：胶塞制备、大片段 DNA 断裂、脉冲时间、电场角度、运行温度、条带模糊。
- 适合 evidence layers：`symptom`、`cause`、`fix`、`parameter`
- 建议检索式：
  - `PFGE troubleshooting smeared bands DNA plug`
  - `pulsed-field gel electrophoresis protocol troubleshooting`
  - `large DNA pulsed field electrophoresis conditions`
- 筛选标准：
  - 优先 protocol 和菌株分型方法文献中的条件/故障处理。

### 电泳安全与仪器异常

- 当前问题：论文库里有少量 high voltage/safety，但缺 SOP 级知识。
- 需要覆盖：高压安全、电击风险、缓冲液泄漏、丙烯酰胺毒性、EB/GelRed 废液、电源异常电流、过热停机。
- 适合 evidence layers：`cause`、`fix`、`parameter`
- 建议资料来源：
  - 仪器说明书
  - 实验室 SOP
  - 大学 EHS 文档
  - 试剂安全说明
- 建议检索式：
  - `electrophoresis high voltage safety buffer leak`
  - `polyacrylamide acrylamide electrophoresis safety SOP`
  - `ethidium bromide gel electrophoresis waste disposal safety`
- 筛选标准：
  - 这类不一定需要 DOI，SOP/手册价值可能高于论文。

### 临床电泳

- 当前问题：临床电泳几乎未覆盖。
- 需要覆盖：血清蛋白电泳、免疫固定、血红蛋白电泳、尿蛋白、脂蛋白、电泳图谱判读。
- 适合 evidence layers：`symptom`、`cause`、`parameter`
- 建议检索式：
  - `serum protein electrophoresis interpretation troubleshooting`
  - `immunofixation electrophoresis protocol interpretation`
  - `hemoglobin electrophoresis interpretation method`
- 筛选标准：
  - 仅当 QA 产品需要临床/检测场景时补充。

## P3：可选增强

### 微流控/芯片电泳

- 当前问题：已有一些 microchip/microfabricated 文献，但不是主短板。
- 需要覆盖：芯片电泳堵塞、气泡、进样、预运行、微通道表面、电压程序。
- 建议检索式：
  - `microchip electrophoresis troubleshooting bubbles injection`
  - `microfabricated electrophoresis chip pre-run buffer voltage`

### 应用型电泳图谱样例

- 当前问题：应用论文多，但未按 QA 价值筛。
- 需要覆盖：典型 lane、marker、样品处理、图注条件、异常图谱。
- 筛选标准：
  - 只有当图注/表格能提供 lane、marker、分子量、加载量、胶浓度、电压、时间时入库。

## 扩库执行建议

1. 每个 P0 主题先筛 20-40 个 DOI。
2. 优先筛 protocol、methods、troubleshooting、review。
3. 每批下载后跑 `annotate_evidence_layers.py`，观察 `symptom/cause/fix/parameter` 分布。
4. 每批入库后跑 `data/eval/layering/troubleshooting_probe.jsonl`。
5. 如果某主题 Top5 仍只命中 `parameter`，说明需要补更多 `symptom/cause/fix` 型资料。

## 当前新 raw 候选对应关系

- `SDS-PAGE troubleshooting band smearing smiling distorted bands`：对应 P0 SDS-PAGE 实操排障。
- `SDS-PAGE no bands weak bands protein gel troubleshooting`：对应 P0 SDS-PAGE 实操排障。
- `polyacrylamide gel casting troubleshooting bubbles polymerization`：对应 P0 制胶/聚合。
- `western blot transfer troubleshooting weak signal high background`：对应 P0 转膜排障。
- `native PAGE blue native PAGE troubleshooting protein complex`：对应 P1 Native/BN-PAGE。
- `isoelectric focusing 2D gel electrophoresis troubleshooting streaking`：对应 P1 IEF/2D。
