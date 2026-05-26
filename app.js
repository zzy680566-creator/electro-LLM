const knowledgeBase = [
  {
    id: "LIT-SDS-001",
    type: "文献知识",
    title: "SDS-PAGE 条带拖尾常见原因",
    source: "蛋白电泳应用综述示例",
    keywords: ["sds-page", "sds", "page", "拖尾", "条带", "蛋白", "上样", "盐", "降解", "煮样"],
    content:
      "SDS-PAGE 条带拖尾常与样品过载、盐浓度过高、蛋白降解、还原或变性不充分、胶浓度不匹配、缓冲液老化有关。排查时优先确认上样量、样品处理条件和缓冲液状态。"
  },
  {
    id: "LIT-SDS-002",
    type: "文献知识",
    title: "条带弯曲与发热",
    source: "聚丙烯酰胺凝胶电泳实验指南示例",
    keywords: ["弯曲", "微笑", "smiling", "发热", "电压", "温度", "sds-page", "散热"],
    content:
      "条带呈微笑状或弯曲通常与电压过高、散热不均、缓冲液离子强度异常或凝胶聚合不均有关。降低电压、使用新鲜缓冲液并确保电泳槽液面覆盖电极可改善。"
  },
  {
    id: "LIT-AGE-001",
    type: "文献知识",
    title: "琼脂糖凝胶无条带排查",
    source: "核酸电泳操作要点示例",
    keywords: ["琼脂糖", "dna", "rna", "无条带", "核酸", "染料", "上样", "电极", "紫外"],
    content:
      "琼脂糖凝胶电泳没有条带时，应检查样品是否降解或浓度过低、上样孔是否漏样、染料或核酸染色剂是否失效、电极方向是否接反、成像系统曝光与滤光片设置是否正确。"
  },
  {
    id: "MAN-EP300-001",
    type: "仪器指南",
    title: "EP-300 电源基本运行参数",
    source: "EP-300 电泳仪快速操作指南示例，第 3 章",
    keywords: ["ep-300", "ep300", "电泳仪", "电源", "电压", "电流", "功率", "运行"],
    content:
      "EP-300 支持恒压、恒流和恒功率三种运行模式。开始运行前应确认电源线、电极线连接牢固，电泳槽盖已闭合，缓冲液液面覆盖电极。运行中不建议频繁打开槽盖。"
  },
  {
    id: "MAN-EP300-002",
    type: "仪器指南",
    title: "EP-300 电流过低提示",
    source: "EP-300 电泳仪故障代码表示例，第 6 章",
    keywords: ["ep-300", "ep300", "电流过低", "电流", "报警", "故障", "缓冲液", "电极线"],
    content:
      "EP-300 显示电流过低时，常见原因包括缓冲液不足、电极线接触不良、凝胶或电泳槽未形成完整回路、恒流目标设置过低。应先停止运行，再检查液面、电极线、槽盖和参数设置。"
  },
  {
    id: "SOP-SAFE-001",
    type: "安全 SOP",
    title: "电泳高压与发热安全要求",
    source: "企业电泳安全操作 SOP 示例，SOP-EL-01",
    keywords: ["安全", "高压", "发热", "烫", "漏液", "触电", "断电", "电泳槽"],
    content:
      "电泳涉及高电压和导电缓冲液。出现明显发热、异味、漏液、异常报警或疑似短路时，应立即停止运行并断电，待设备降温后检查。涉及拆机维修必须由授权工程师处理。"
  },
  {
    id: "FAQ-001",
    type: "企业 FAQ",
    title: "客户现场排障追问信息",
    source: "售后客服 FAQ 示例",
    keywords: ["排查", "追问", "型号", "胶浓度", "缓冲液", "上样量", "运行时间", "客户"],
    content:
      "客服排障时建议先记录仪器型号、序列号、实验类型、胶浓度、缓冲液配方和使用次数、设置电压或电流、运行时间、样品类型、上样量、是否出现报警代码。"
  },
  {
    id: "APP-CE-001",
    type: "应用知识",
    title: "毛细管电泳迁移时间漂移",
    source: "毛细管电泳应用笔记示例",
    keywords: ["毛细管", "ce", "迁移时间", "漂移", "冲洗", "缓冲液", "温控"],
    content:
      "毛细管电泳迁移时间漂移通常与毛细管内壁状态、冲洗程序不足、缓冲液 pH 或离子强度变化、温控不稳定有关。应检查冲洗步骤、缓冲液批次和温控记录。"
  }
];

const questionInput = document.querySelector("#questionInput");
const questionForm = document.querySelector("#questionForm");
const messages = document.querySelector("#messages");
const retrievalList = document.querySelector("#retrievalList");
const docCount = document.querySelector("#docCount");

docCount.textContent = knowledgeBase.length;

const initialMessage =
  "你好，我是电泳技术助手 MVP。你可以问我电泳实验现象、仪器操作、报警排查或安全注意事项。我会给出检索来源和建议追问信息。";

appendMessage("assistant", renderIntro(initialMessage));

document.querySelectorAll(".sample-btn").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    questionInput.focus();
  });
});

questionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  appendMessage("user", escapeHtml(question));
  const result = answerQuestion(question);
  updateRetrieval(result.sources);
  appendMessage("assistant", renderAnswer(result));
  questionInput.value = "";
  messages.scrollTop = messages.scrollHeight;
});

function answerQuestion(question) {
  const normalized = normalize(question);
  const scores = knowledgeBase
    .map((doc) => ({ doc, score: scoreDocument(normalized, doc) }))
    .filter((item) => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 4);

  const sources = scores.length ? scores.map((item) => item.doc) : knowledgeBase.slice(0, 3);
  const category = classifyQuestion(normalized);
  const risks = detectRisks(normalized);
  const causes = buildCauses(sources, normalized);
  const steps = buildSteps(category, normalized, risks);
  const followUps = buildFollowUps(category, normalized);

  return {
    category,
    risks,
    sources,
    causes,
    steps,
    followUps
  };
}

function normalize(text) {
  return text.toLowerCase().replace(/\s+/g, " ").trim();
}

function scoreDocument(question, doc) {
  let score = 0;
  doc.keywords.forEach((keyword) => {
    if (question.includes(keyword)) score += keyword.length > 2 ? 4 : 2;
  });

  doc.title
    .toLowerCase()
    .split(/[\s，。、；：-]+/)
    .filter(Boolean)
    .forEach((token) => {
      if (question.includes(token)) score += 2;
    });

  if (question.includes("仪器") && doc.type.includes("仪器")) score += 3;
  if (question.includes("安全") && doc.type.includes("安全")) score += 4;
  if (question.includes("文献") && doc.type.includes("文献")) score += 3;
  return score;
}

function classifyQuestion(question) {
  if (hasAny(question, ["高压", "触电", "漏液", "发热", "异味", "短路", "安全"])) return "安全与异常风险";
  if (hasAny(question, ["ep-300", "ep300", "电泳仪", "报警", "故障代码", "电源", "电流过低"])) return "仪器操作与故障";
  if (hasAny(question, ["购买", "报价", "保修", "维修", "配件", "耗材"])) return "售后与商务支持";
  return "实验现象与方法优化";
}

function detectRisks(question) {
  const risks = [];
  if (hasAny(question, ["高压", "触电", "漏液", "短路"])) risks.push("涉及高压或导电液体，处理前必须停止运行并断电。");
  if (hasAny(question, ["发热", "烫", "异味"])) risks.push("存在过热风险，需暂停运行，待设备降温后再检查。");
  if (hasAny(question, ["拆机", "打开电源", "维修"])) risks.push("涉及拆机或内部维修时，应交由授权工程师处理。");
  return risks;
}

function buildCauses(sources, question) {
  const candidates = [];
  sources.forEach((source) => {
    if (source.id.includes("SDS")) {
      candidates.push("样品过载、盐浓度过高、蛋白降解或变性不充分。");
      candidates.push("电压偏高或散热不均导致条带弯曲、拖尾。");
    }
    if (source.id.includes("AGE")) {
      candidates.push("核酸浓度过低、染色剂失效、上样漏样或电极方向接反。");
    }
    if (source.id.includes("EP300")) {
      candidates.push("缓冲液不足、电极线接触不良或运行模式参数设置不合适。");
    }
    if (source.id.includes("SAFE")) {
      candidates.push("异常发热、漏液或报警可能提示回路异常，需要先按安全流程处理。");
    }
    if (source.id.includes("CE")) {
      candidates.push("毛细管冲洗不足、缓冲液 pH 变化或温控不稳定。");
    }
  });

  if (question.includes("拖尾") && !candidates.some((item) => item.includes("样品过载"))) {
    candidates.push("条带拖尾优先考虑样品量、盐浓度、蛋白降解和缓冲液状态。");
  }

  return unique(candidates).slice(0, 5);
}

function buildSteps(category, question, risks) {
  const steps = [];
  if (risks.length) {
    steps.push("先停止运行并断开电源，确认电泳槽、导线和台面无漏液，再继续排查。");
  }

  if (category === "仪器操作与故障") {
    steps.push("确认仪器型号、运行模式、设定电压/电流/功率和是否出现报警代码。");
    steps.push("检查电极线、槽盖、缓冲液液面和凝胶位置，确认电路完整。");
    steps.push("使用说明书推荐参数重新运行小样测试，观察电流是否随时间稳定。");
  } else if (category === "安全与异常风险") {
    steps.push("检查缓冲液配方和使用次数，确认液面覆盖电极且没有明显污染。");
    steps.push("降低电压或缩短单次运行时间，必要时采用冷却或分段运行。");
    steps.push("如仍有异味、报警、漏液或外壳异常升温，停止使用并联系工程师。");
  } else if (question.includes("琼脂糖") || question.includes("dna") || question.includes("rna")) {
    steps.push("确认样品浓度、完整性和上样体积，必要时用阳性对照同时跑胶。");
    steps.push("检查电极方向、凝胶孔完整性、缓冲液种类和染色/成像设置。");
    steps.push("用新鲜缓冲液与新配凝胶复测，排除试剂失效和操作误差。");
  } else {
    steps.push("先复核样品处理：上样量、盐浓度、变性/还原条件和是否反复冻融。");
    steps.push("检查凝胶浓度、缓冲液新鲜度、运行电压和电泳槽散热情况。");
    steps.push("设置一个标准样或阳性对照，区分样品问题、试剂问题和仪器问题。");
  }

  return steps;
}

function buildFollowUps(category, question) {
  const common = ["仪器型号与序列号", "实验类型和样品类型", "缓冲液配方及使用次数"];
  if (category === "仪器操作与故障") {
    return [...common, "运行模式和设定参数", "报警代码或屏幕提示", "电极线与槽盖状态"];
  }
  if (question.includes("琼脂糖") || question.includes("dna") || question.includes("rna")) {
    return [...common, "胶浓度", "核酸上样量", "染色剂和成像条件"];
  }
  return [...common, "胶浓度", "上样量", "电压/电流和运行时间"];
}

function hasAny(text, words) {
  return words.some((word) => text.includes(word));
}

function unique(items) {
  return [...new Set(items)];
}

function updateRetrieval(sources) {
  retrievalList.classList.remove("empty");
  retrievalList.innerHTML = sources
    .map(
      (source) => `
        <article class="source-card">
          <h3>${escapeHtml(source.title)}</h3>
          <p>${escapeHtml(source.content)}</p>
          <div class="source-meta">
            <span>${escapeHtml(source.type)}</span>
            <span>${escapeHtml(source.id)}</span>
          </div>
        </article>
      `
    )
    .join("");
}

function renderIntro(text) {
  return `
    <div class="answer-section">
      <p>${escapeHtml(text)}</p>
    </div>
  `;
}

function renderAnswer(result) {
  const riskBlock = result.risks.length
    ? `
      <div class="answer-section">
        <h3>安全提醒</h3>
        <ul>${result.risks.map((risk) => `<li>${escapeHtml(risk)}</li>`).join("")}</ul>
      </div>
    `
    : "";

  return `
    <div class="answer-section">
      <div class="tag-row">
        <span class="tag">${escapeHtml(result.category)}</span>
        <span class="tag">引用 ${result.sources.length} 条知识</span>
        ${result.risks.length ? '<span class="tag warn">需优先安全处置</span>' : ""}
      </div>
    </div>
    ${riskBlock}
    <div class="answer-section">
      <h3>可能原因</h3>
      <ul>${result.causes.map((cause) => `<li>${escapeHtml(cause)}</li>`).join("")}</ul>
    </div>
    <div class="answer-section">
      <h3>建议排查步骤</h3>
      <ol>${result.steps.map((step) => `<li>${escapeHtml(step)}</li>`).join("")}</ol>
    </div>
    <div class="answer-section">
      <h3>建议继续追问客户</h3>
      <ul>${result.followUps.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
    </div>
    <div class="answer-section">
      <h3>引用来源</h3>
      <ul>${result.sources.map((source) => `<li>[${escapeHtml(source.id)}] ${escapeHtml(source.source)}</li>`).join("")}</ul>
    </div>
  `;
}

function appendMessage(role, html) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  article.innerHTML = html;
  messages.appendChild(article);
  messages.scrollTop = messages.scrollHeight;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
