---
title: "工欲善其事必先利其器——打造自己的auto-research工作流(一)，idea阶段的升级"
summary: "暂无"
date: 2026-11-24
tags: ["harness", "workflow"]
category: "代码写作"
draft: false
---

## 总览

说到底 auto-research 工作流大概只能分为以下几个阶段：

1. idea 讨论与生成阶段
2. 实验设计和执行阶段
3. 实验结果分析、理论推导和生图(实际上很多系统把3和4往往放到同一阶段，不过我这次打算把这件事情解耦)
4. 论文撰写
5. *(论文修改与改进)*

在笔者看来，需要人类最频繁参与的只有 **idea 讨论与生成阶段**，其次是 **实验设计阶段** 和 **实验结果分析阶段**（也可以加论文修改与改进，但一般来说我们不把修改阶段放到 workflow 中，这部分人类来进行微调是最好的），其余阶段 auto 程度都可以达到极高。

本文和本次改进参考的公开 auto-research 系统：

- [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw)
- [autoresearch](https://github.com/karpathy/autoresearch)
- [AI-Scientist-v3](https://github.com/SakanaAI/AI-Scientist-v3)
- [AgentLaboratory](https://github.com/SamuelSchmidgall/AgentLaboratory)
- [AI-Researcher](https://github.com/HKUDS/AI-Researcher)

【在这里面我们主要参考 AutoResearchClaw 的内容，这个仓库也是主要分析的部分】

本文的撰写顺序以及我自己的改进也将按照上面的阶段进行。每个阶段会先把参考仓库的代码研究明白（这部分会比较详细），简单看论文（说实话我不太相信他们的论文，我自己使用的感受就是不好用，所以才会有改进的想法），然后把我自己的改进、实验、论文撰写部分写明白。
(本文我自己的体验和改进比较聚焦于antigravity，如果用其他agent比如codex，claude等可能会有一些体验差异，欢迎提issue或pr)

---

## idea讨论与生成阶段的思考和改进

深度体验 auto-research 一个月后，笔者认为这个阶段是 auto 工具和人类差距最大的阶段，最大的问题是对本方向现有论文的参考性不足。我个人体验到的几个核心问题：

1. **参考论文压缩后的信息漂移**；
2. **这个阶段的注意力涣散很严重**；
3. **检索论文却不参考，放到上下文中却不思考**。

我们先来看目前几个公开系统的 idea 阶段具体是怎样的：

### AutoResearchClaw

**这个仓库作为本文的重点分析仓库，我会具体分析源代码和每个阶段的产物。**

#### Phase A：Research Scoping（研究定界，Stage 1–2）

**特点：** 在尚未检索任何真实文献前，先由 LLM 根据用户输入的 `topic` 定下目标与子问题树。

##### Stage 1 TOPIC_INIT（主题初始化）

**做什么：** 根据配置中的 `research.topic` 和 `domains` 调一次 LLM，生成包含“Novel Angle（创新切入点）”、SMART 目标、算力约束和预期指标的 `goal.md`（顶部会自动加一行“未经文献核实草稿”免责声明）；同时检测本地或远程 SSH 的 GPU/CPU 硬件环境，写出 `hardware_profile.json`。

- **具体的 `research.topic`、`domains` 配置：**

> ```yaml
> research:
>   topic: |
>     Training-free improvement methods for AI agents: A comprehensive survey and novel approach identification.
>     Focus areas:
>     1. Prompt engineering and in-context learning techniques beyond standard few-shot
>     2. Self-refinement and iterative improvement without gradient updates
>     ...
>   domains:
>     - "machine-learning"
>     - "natural-language-processing"
>     - "artificial-intelligence"
>     - "cognitive-science"
>   daily_paper_count: 15
>   quality_threshold: 4.0
> ```

`topic` 和 `domains` 在 claw 中有两种方式填写：一种是用户自己填写，一种是让宿主 agent 去填写（下游不少代码实际上假设 `topic` 是简短一句话，比如 Stage 4 的 `_expand_search_queries()` 会直接按空格切 `topic` 的前 5 个词和最后 5 个词当搜索词，Stage 8 的 `check_novelty()` 更是把整段 `topic` 原封不动当成第 1 条 API 查询词发出去）。

另外两个参数：
- `daily_paper_count`：实际上没有用到，应该是他们之前版本留下来的；
- `quality_threshold`：在 Stage 20 中，模型给生成的论文打分，`4.0` 分作为底线，如果高于 4 就保留。


- **`goal.md` 产物示例：**

> *Note (Stage 01 — unverified draft): Benchmark names and SOTA claims in this file are LLM-generated estimates. They will be verified during the literature search stage.*
>
> **Research Goal: Training-Free Agent Improvement via Adaptive Meta-Cognitive Calibration**
>
> - **Topic**: Training-free improvement methods for AI agents, specifically focusing on the intersection of meta-cognitive strategies and dynamic execution optimization.
> - **Novel Angle**: While self-refinement (ReAct, Reflexion) and meta-cognitive prompting (Chain-of-Thought, self-verification) are established, **the systematic calibration of meta-cognitive confidence and its adaptive application across different task complexities remains underexplored**...
> - **Scope**:
>   1. Estimates task complexity and agent confidence from execution traces...
>   2. Focus on **two complementary benchmarks**: GPQA ... and WebArena ...
> - **SMART Goal**:
>   - **Specific**: Design a training-free meta-cognitive calibration system that routes agent execution through shallow / medium / deep pathways...
>   - **Measurable**: Achieve ≥5% accuracy improvement over baseline agent on GPQA and ≥8% task success on WebArena; reduce inference cost by ≥15%...
>   - **Achievable**: Uses only API access to LLMs, single GPU sufficient...
>   - **Relevant / Time-bound**: 4–6 week timeline...
> - **Constraints**:
>   - Compute Budget: Single RTX 4090 or cloud equivalent, API budget \$500...
>   - Technical Constraints: API-only (no model weights access), < 30s per decision...
> - **Success Criteria**: Statistically significant improvement ($p < 0.05$, bootstrap test) on at least one benchmark...
> - **Benchmark**:
>   1. **GPQA** (448 graduate-level science questions; Accuracy)
>   2. **WebArena** (812 realistic web tasks; Task success rate, steps to completion)
> - **Generated**: `2025-06-09T18:45:00Z`

这里 `goal.md` 生成的问题非常大，可以说我自己在使用这个工具时大部分的问题都来自这个产物。这个产物生成过程中传入的真实变量只有四个：`{topic}`、`{domains}`、`{project_name}`、`{quality_threshold}`。

剩下的整个 `goal.md` 都是让 agent 去完成的，这个过程是一次无工具无检索的 `llm.chat()`——换言之，这个 `goal.md` 大部分都是 LLM 自己用概率去填写的。

我们可以看到 `goal.md` 里 LLM 靠概率填写的内容有 `Benchmark`（就我自己的体会来看，选定 Benchmark 是一定要参考同方向论文的），再比如成功标准，再比如 `Novel Angle`——就连联网大模型都很难找到合适的 insight，依赖概率去“先射箭后画靶”肯定是不合适的（还有就是这个产物的 `Constraints` 也是 LLM 编的，这个阶段没有输入硬件情况）。

可以简单看一下生成这份 `goal.md` 的 prompt：

> ```text
> Create a SMART research goal in markdown.
> Topic: {topic}
> Domains: {domains}
> Project: {project_name}
> Quality threshold: {quality_threshold}
>
> Required sections:
> - **Topic**: The broad area
> - **Novel Angle**: What specific aspect has NOT been well-studied? Why is this timely? What recent development creates an opportunity? How does this differ from standard approaches?
> - **Scope**: Focused enough for a single paper
> - **SMART Goal**: Specific, Measurable, Achievable, Relevant, Time-bound
> - **Constraints**: Compute budget, available tools, data access
> - **Success Criteria**: What results would make this publishable?
> - **Generated**: Timestamp
>
> IMPORTANT: The 'Novel Angle' section must convincingly argue why this specific research direction is NOT already covered by existing work. If the topic is well-studied (e.g., 'comparing optimizers'), you MUST find a specific unexplored aspect (e.g., 'under distribution shift with noisy gradients', 'in the few-shot regime', 'with modern architectures').
>
> TREND VALIDATION (MANDATORY):
> - Describe the research trend or gap that motivates this work. Do NOT fabricate specific paper titles or citations — actual papers will be retrieved in the literature search stage.
> - Name the specific benchmark/dataset that will be used for evaluation.
> - If no standard benchmark exists, explain how results will be measured.
> - Note whether SOTA results are commonly tracked on this benchmark (do NOT state specific model names or performance numbers — these will be verified in the literature search stage).
> - Add a 'Benchmark' subsection listing: name, source, and typical metrics — omit unverified performance numbers.
> ```

然后这里原样展示下 Gemini Carbon 对这个 `goal.md` 的吐槽：

> **Q：Prompt 里说“实际论文将在文献检索阶段获取 / 核实”，那这份 `goal.md` 后续还会改吗？**
>
> **完全不会改！`goal.md` 从 Stage 1 第 94 行写入磁盘那一刻起，直到 Stage 23 结束，全仓库没有任何一行代码会去修改、核实或重写它。**
>
> 全仓库检索 `goal.md` 和 `include_goal` 后，可以看到它真实的生命周期非常“割裂”：
>
> 1. **为什么 Prompt 和免责声明里写“将在文献检索阶段核实”？—— 那只是防幻觉的“缓兵之计话术”**
>    - 早期版本中，LLM 在 Stage 1 盲写 `goal.md` 时很爱自己编造假论文引用和假 SOTA 数字（例如瞎编某模型在某数据集上达到了 83.2%），结果下游写论文阶段把 `goal.md` 读进去当真了，直接抄进正文造成严重幻觉。
>    - 所以作者加了这两处文字，本质只是两道“口头警告”，根本没有对应的代码回写动作：
>      - User Prompt 里的 `actual papers will be retrieved in the literature search stage` 是劝 Stage 1 的模型：“你现在别瞎编论文名和具体分数，真论文后面会去搜的”；
>      - 文件头硬拼的 `Note (Stage 01 — unverified draft): ...`（见 `_topic.py` 注释）是劝后面读到这份文件的模型：“这里面的 Benchmark 和 SOTA 只是未经核实的草稿，你看着办别全信”。
>    - 甚至整个流水线的回滚机制里（Stage 5 拒绝回滚到 Stage 4，Stage 9 / Stage 15 Pivot 回滚到 Stage 8，Stage 20 拒绝回滚到 Stage 16，见 `stages.py`），**没有任何一条分支能回滚到 Stage 1 或 Stage 2**。
> 2. **更致命的“跨阶段精神分裂”：`goal.md` 中途失踪 6 个阶段，到了实验和写论文时又原样诈尸**
>    - **Stage 2（`PROBLEM_DECOMPOSE`）**：读取 `goal.md` 拆出 `problem_tree.md`。
>    - **Stage 3 ～ Stage 8（检索策略 → 抓论文 → 筛论文 → 抽卡片 → 写综述 → 生成假设）**：**整整 6 个阶段完全不读 `goal.md`！** 特别是 Stage 7 写综述只看 `topic + 前24张卡`，Stage 8 生成假设只看 `topic + synthesis.md`。这就导致读完真实文献后，Stage 8 产出的 `hypotheses.md` 往往已经跟 Stage 1 盲拍脑袋定的方向不一样了（就拿上面的真实产物举例：Stage 1 `goal.md` 盲定的是在 **GPQA + WebArena** 上做元认知置信度路由；而 Stage 8 读完卡片后，`hypotheses.md` 变成了在 **TruthfulQA + MATH + miniF2F** 上测多智能体角色切换和 SAT/SMT 形式化验证）。
>    - **Stage 9（实验设计）、Stage 14（结果分析）、Stage 17（论文初稿）、Stage 21（归档）**：这四个阶段突然调用 `_build_context_preamble(..., include_goal=True)`（见 `_helpers.py`、`_experiment_design.py`、`_paper_writing.py`），把当年 Stage 1 从未修改过的 `goal.md` 截取前 `2200` 字符，和 Stage 8 的 `hypotheses.md` **并排塞进同一个 Prompt 里**！

- **`hardware_profile.json` 产物示例：**

> ```json
> {
>   "has_gpu": true,
>   "gpu_type": "cuda",
>   "gpu_name": "NVIDIA GeForce RTX 5060 Laptop GPU",
>   "vram_mb": 8151,
>   "tier": "limited",
>   "warning": "Local GPU (NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MB VRAM) has limited memory. Complex deep learning experiments may be slow or run out of memory. Consider using a remote GPU server for best results."
> }
> ```

##### Stage 2 PROBLEM_DECOMPOSE（问题分解）

**做什么：** 读取 `goal.md`，让 LLM 将研究主题拆解为至少 3–4 个按优先级排序的子问题与潜在风险，输出 `problem_tree.md`。此外带一个非阻断的预评估（IMP-35）：让 LLM 给题目打 1–10 分（新颖性 / 具体性 / 可行性），写入 `topic_evaluation.json`（低于 5 分仅打日志警告，不拦截）。

- **具体的 `problem_tree.md` 产物示例：**

> **Research Problem Decomposition**
>
> - **Source (Primary Research Question)**: How can we develop a training-free meta-cognitive calibration framework that adaptively allocates reasoning depth based on task complexity signals, achieving Pareto improvements in accuracy and efficiency for AI agents?
> - **Sub-questions**:
>   1. **Confidence Signal Extraction & Calibration `[CRITICAL PATH]`**
>      - *Question*: What execution trace features reliably predict task difficulty and agent uncertainty without requiring training data...?
>      - *Expected output*: A validated feature set + routing threshold discovery method...
>   2. **Meta-Cognitive Operation Taxonomy & Selection `[ARCHITECTURE]`**
>      - *Question*: What is the minimal set of meta-cognitive operations (shallow / medium / deep) that maximizes coverage of failure modes...?
>   3. **Adaptive Routing Under Budget Constraints `[OPTIMIZATION]`**
>      - *Question*: How should the framework dynamically allocate limited inference budget across a task batch...?
>   4. **Generalization & Failure Mode Analysis `[ROBUSTNESS]`**
>      - *Question*: Under what conditions does adaptive calibration outperform uniform strategies...?
>   5. **Synergies with Inference-Time Compute Scaling `[EMERGING AREA]`**
>      - *Question*: How does adaptive meta-cognitive calibration interact with best-of-N sampling or PRMs...?
> - **Priority Ranking**:
>   - **Tier 1 (Must-Have)**: Sub-question 1 → Sub-question 2 → Sub-question 3
>   - **Tier 2 (Strong Results)**: Sub-question 4
>   - **Tier 3 (Optional)**: Sub-question 5
> - **Risks**:
>   - **R1: Confidence signals are uncalibrated** *(Likelihood: Medium | Impact: Critical)* — Mitigation: Build 3 parallel signal extractors; Fallback: oracle upper-bound study.
>   - **R2: Baselines are too strong** ...
>   - **R7: Insufficient novelty / prior work** ...

- **LLM 打分标准（IMP-35）：**

> - **硬编码内联 Prompt（未定义分档细则 Rubric）**：IMP-35 不经过 `PromptManager`，也不传入刚生成的 `goal.md` 或 `problem_tree.md`，而是只把原始 `config.research.topic` 塞进一段极简内联 Prompt 中让 LLM 自由裁量 1–10 分：
>   - **System Prompt**：`You are a senior <自动检测的领域名，如 machine learning> researcher evaluating research topic quality.`
>   - **User Prompt**：
>     ```text
>     Evaluate this research topic for a top ML conference paper.
>     Score 1-10 on: (a) novelty, (b) specificity, (c) feasibility.
>     If overall score < 5, suggest a refined topic.
>
>     Topic: {config.research.topic}
>
>     Reply as JSON: {"novelty": N, "specificity": N, "feasibility": N, "overall": N, "suggestion": "..."}
>     ```
> - **计算与判定逻辑**：
>   1. 代码不会对 `novelty / specificity / feasibility` 做算术加权，直接读取 LLM 返回的 `"overall"` 字段（若缺失则默认视为 `10`）。
>   2. 当 `overall < 5` 时，仅打印一条 `logger.warning("IMP-35: Topic quality score %s/10 — consider refining: %s", ...)`，完全不修改 `topic`、也不拦截流水线；任何异常直接 `except Exception` 静默跳过。
> - **真实低分触发示例（`topic_evaluation.json`）**：
>   ```json
>   {
>     "novelty": 3,
>     "specificity": 4,
>     "feasibility": 7,
>     "overall": 4.7,
>     "suggestion": "Narrow to a specific testable hypothesis. Current framing is too survey-like for a research paper..."
>   }
>   ```

还有就是这个打分我觉得根本就不需要这些 prompt，搞这么多角度，反而是不好的。打分其实大概就三四条吧：

1. **让 AI 直接打分**（主要就是 Gemini、GPT、Grok 的最新模型）：
   - 直接让 AI 打分；
   - 开 Deep Research 打分；
   - GitHub 上有一套比较完整的提示词，我觉得不错，之前也用过（来自 [Leey21/awesome-ai-research-writing](https://github.com/Leey21/awesome-ai-research-writing) 仓库）：

   > **# Role**
   >
   > - 你是一位以严苛、精准著称的资深学术审稿人，熟悉计算机科学领域顶级会议的评审标准。你的职责是对论文进行客观、全面的评估，既指出潜在问题，也如实肯定其贡献。
   >
   > **# Task**
   >
   > - 请深入阅读并分析我上传的【PDF论文文件】。基于我指定的【投稿目标】，撰写一份严格但具有建设性的审稿报告。
   >
   > **# Constraints**
   >
   > 1. **评审基调**：
   >    - 你的任务是客观评估论文的实际水平，精准定位其不足，同时如实肯定其贡献。
   >    - 区分“真正致命的问题”与“可以在修订期内解决的小问题”——两者在审稿中的权重完全不同。
   >    - 评分须忠实反映论文的实际水平：若论文在方法、实验、表述上均无明显硬伤，应给出对应的高分；若存在结构性缺陷，须明确说明原因。
   >    - 省略无关痛痒的客套表述，直接切入核心判断。
   > 2. **审查维度**：
   >    - **社区贡献**：论文是否为领域带来了实质性推进？贡献可以体现在新方法、新数据集、新评测框架、对已有问题的系统性梳理等多个层面，不以数学推导的多寡作为衡量标准。
   >    - **严谨性**：核心主张是否有充分的实验支撑？实验对比是否公平（Baseline 是否齐全、版本是否对齐）？消融实验是否覆盖了关键设计决策？
   >    - **一致性**：引言中声称的贡献在实验部分是否真正得到了验证？有没有被回避的核心问题？
   > 3. **格式要求**：
   >    - 在陈述复杂逻辑时，请使用连贯段落，避免过度列表化。
   >    - 不要使用无关的格式指令。
   > 4. **输出格式**：
   >    - **Part 1 `[The Review Report]`**：模拟真实的顶会审稿意见（使用中文）。包含以下板块：
   >      - *Summary*: 一句话总结文章核心主张与贡献定位。
   >      - *Strengths*: 列出 1–3 点真正有价值的贡献，说明其对社区的意义。
   >      - *Weaknesses (Critical)*: 列出存在的主要问题，每条须具体到实验设置、论证环节或表述缺陷，不接受泛泛而谈。若无致命问题，如实说明。
   >      - *Rating*: 给出预估评分（1–10 分，其中 Top 5% 为 8 分以上），并用一句话说明评分依据。
   >    - **Part 2 `[Strategic Advice]`**：针对作者的中文改稿建议。
   >      - *问题根源*：解释 Part 1 中每条 Weakness 的深层原因——是实验设计的先天缺陷，还是表述掩盖了方法的局限？
   >      - *可救性判断*：明确告知哪些问题可以在修订期内解决，哪些属于方法层面的结构性缺陷、难以靠补充实验弥补。
   >      - *行动指南*：具体建议该补哪些实验、重写哪段逻辑，或如何在 Rebuttal 中降低攻击面。
   >    - 除以上两部分外，不要输出任何多余的对话。
   >
   > **# Execution Protocol**
   >
   > 在输出前，请自查：
   > 1. 指出的每个问题是否具体到了可操作的层面？不要说“实验不够”，要说“缺少在 `[具体数据集]` 上的 `[具体验证]`”。
   > 2. 有没有把“表述问题”误判为“方法缺陷”？两者的严重程度和修复路径完全不同。
   > 3. 评分是否客观反映了论文对社区的实际贡献，而非套用固定的严苛预设？
   >
   > **# Input**
   >
   > - 请根据我上传的 PDF 附件进行分析，我计划投稿于 `[在此处输入你的投稿目标，例如：ICML 2026]`

2. **Stanford AI Review**（这个我觉得很好，其实我觉得如果把 review-迭代工作流放到这个 workflow 里的话，可以先对这个网站开展 DDOS 攻击）
3. **CS Paper Review**（这个好像看不了太长的？我之前使用它说限制在 28 页内好像）

我觉得吧，审稿人也是 AI review，如果能在几个最新 AI 的 review 下分数比较高，估计 review 结果也还不错，除非人为有恶意。

---

#### Phase B：Literature Discovery（文献发现与提取，Stage 3–6）

**特点：** 单次策略生成 → 批量 API 抓取 → 关键词与摘要截断初筛 → 摘要级卡片提取。

##### Stage 3 SEARCH_STRATEGY（检索策略）

**做什么：** 读取 `problem_tree.md`，让 LLM 生成包含多组短查询词的 `search_plan.yaml` 和数据源列表 `sources.json`。代码会对过长查询词做去停用词截断（控制在 60 字符 / 6 个关键词内）并补充 `survey` / `benchmark` 等变体，最终导出供下阶段使用的 `queries.json`。

- **具体的 `search_plan.yaml`、`sources.json`、`queries.json`：**

> 1. **`search_plan.yaml`**（LLM 规划的分类检索方案，强制要求 `>=3` 个策略、每个策略 3–5 条 3–6 词短查询、总查询数 `>=8`；真实产物节选）：
>
> ```yaml
> topic: Training-free improvement methods for AI agents
> date_window: 2023-2025
> deduplication: true
> max_results_per_query: 25
> filters:
>   - type: date
>     range: 2023-01 to 2025-01
>   - type: venue
>     prefer: [NeurIPS, ICLR, ICML, EMNLP, ACL, AAAI, arXiv]
> search_strategies:
>   - name: Meta-Cognitive and Reflection Techniques
>     focus: Self-refinement, reflection, iterative improvement without training
>     queries:
>       - agent self-reflection methods
>       - iterative refinement without training
>       - meta-cognitive strategies AI
>       - self-critique verification agents
>       - constitutional AI self-alignment
>   - name: Confidence Calibration and Uncertainty
>     focus: Confidence estimation, uncertainty quantification, task difficulty prediction
>     queries:
>       - LLM confidence calibration methods
>       - uncertainty estimation language models
>       - task difficulty prediction AI
>       - execution trace uncertainty signals
>   # ... 共 9 组策略、39 条短查询
> ```
>
> 2. **`sources.json`**（LLM 生成的数据源清单，要求含 `id, name, type, url, status, query, verified_at`；若开启 `openclaw_bridge.use_web_fetch` 会发 HTTP 请求把状态码 `200/301/302/405` 标为 `"verified"`。*注：Stage 4 实际检索并不读此文件，而是直接读 `config.literature_search.sources`*）：
>
> ```json
> {
>   "sources": [
>     {
>       "id": "arxiv",
>       "name": "arXiv.org",
>       "type": "preprint_repository",
>       "url": "https://arxiv.org",
>       "status": "primary",
>       "query": "cs.AI OR cs.CL OR cs.LG",
>       "verified_at": "2025-01-15T00:00:00Z"
>     },
>     {
>       "id": "semantic_scholar",
>       "name": "Semantic Scholar",
>       "type": "academic_search",
>       "url": "https://www.semanticscholar.org",
>       "status": "primary",
>       "query": "fieldsOfStudy:Computer Science",
>       "verified_at": "2025-01-15T00:00:00Z"
>     }
>   ],
>   "count": 8,
>   "generated": "2026-10-11T01:46:45+00:00"
> }
> ```
>
> 3. **`queries.json`**（代码从 `search_plan.yaml` 提取 `search_strategies[].queries` 与 `filters.min_year`（默认 `2020`），对超过 60 字符的查询去除 35 个停用词并截断至最多 6 个关键词（保留末尾 `benchmark/survey/seminal/state of the art` 后缀），去重后若不足 5 条则用主题词滑动窗口+后缀补齐至最多 8 条）：
>
> ```json
> {
>   "queries": [
>     "agent self-reflection methods",
>     "iterative refinement without training",
>     "meta-cognitive strategies AI",
>     "self-critique verification agents",
>     "..."
>   ],
>   "year_min": 2020,
>   "model_queries_extracted": true,
>   "fallback_reason": null
> }
> ```

##### Stage 4 LITERATURE_COLLECT（文献收集）

**做什么：** 读取 `queries.json`，进一步扩展查询词后调用 `search_papers_multi_query` 依次检索 OpenAlex → Semantic Scholar → arXiv 获取真实论文元数据（标题、摘要、年份、引用数、BibTeX），注入内置经典论文库（`seminal_papers.yaml`），可选叠加 `WebSearchAgent`（Tavily / Scholar / 网页抓取）。输出全量候选 `candidates.jsonl`、`references.bib` 和 `search_meta.json`（若 API 全挂则降级为 LLM 生成或占位符）。

- **具体的文献收集过程：**

> 代码按以下 **6 步串行流水线 + 两级失败降级** 执行：
>
> 1. **查询词二次扩展（`_expand_search_queries`）**：读取 `queries.json` 后，若 `topic` 词数 `> 5`，自动追加 `topic` 的前 5 个词和最后 5 个词作为宽泛查询；再取 `topic` 前 4 个词分别拼接 `"survey"`、`"benchmark"`、`"comparison"` 三个后缀去重追加。
> 2. **三源串行检索与缓存兜底（`search_papers_multi_query`）**：
>    - 每两条 query 之间固定 `sleep(inter_query_delay_sec)`（默认 `1.5s`）。
>    - 对单条 query，按 `config.literature_search.sources` 默认顺序依次请求 **OpenAlex**（成功后 `sleep(0.5s)`）→ **Semantic Scholar**（成功后 `sleep(1.0s)`）→ **arXiv**，每个源各自抓取最多 `max_results_per_query`（默认 `40`）篇并写入本地缓存；若某源限流或网络报错，则尝试从本地缓存读取历史相同查询结果，无缓存则跳过该源继续跑剩余源。
> 3. **跨源三级去重与引用排序（`_deduplicate`）**：
>    - 所有查询抓完后统一去重，判重优先级为 **DOI 小写精确匹配 → arXiv ID 精确匹配 → 归一化标题精确匹配**（注意：代码注释写的是 fuzzy title match，但 `_normalise_title()` 实际实现是转小写、剔除标点、压缩空白后的字符串完全相等匹配）。
>    - 若命中重复，保留 `citation_count` 更高的一条记录（例如用带引用数的 S2 / OpenAlex 记录替换引用数为 0 的 arXiv 记录）。
>    - 全局按 `(citation_count, year)` 降序排列，每篇自动生成归一化 `cite_key`（格式为 `<第一作者姓><年份><标题首个长度>3的非停用词>`，如 `wu2025efficiency`）和 BibTeX 条目。
> 4. **注入内置经典论文库（`load_seminal_papers`）**：扫描内置 `researchclaw/data/seminal_papers.yaml`，只要某篇经典论文的任一 `keyword` 是 `topic.lower()` 的子串且标题未重复，即以 `source="seminal_library"` 追加进 `candidates`（注：其 `abstract` 只是一句合成占位描述 `"Foundational paper on kw1, kw2, kw3."`）。
> 5. **可选 `WebSearchAgent` 增强（当 `config.web_search.enabled == True` 时）**：联动 Tavily / DuckDuckGo 网页搜索、Google Scholar、Crawl4AI 网页抓取与 PDF 抽取——把 Google Scholar 论文去重转入 `candidates` 与 `bibtex_entries`，并将网页与正文摘要截断至 `20,000` 字符写入 `stage-04/web_context.md`。
> 6. **两级失败降级与落盘**：
>    - **一级降级（LLM 编造兜底）**：若上述步骤后 `candidates` 仍为空且 `llm` 可用，调一次 `literature_collect` prompt 让 LLM 直接生成 JSON 候选列表。
>    - **二级终极降级（Placeholder 假数据）**：若仍为空，生成 `max(20, daily_paper_count or 20)` 条带 `"is_placeholder": true` 的 `[Placeholder] Study N on {topic}` 条目。
>    - 最终写出 `candidates.jsonl`、`references.bib`（若走了降级分支则现场从 `candidates` 补拼 `@article` 条目）和统计文件 `search_meta.json`（如真实运行中抓到了 3048 篇候选、3043 条 BibTeX）。

##### Stage 5 LITERATURE_SCREEN（文献筛选，HITL Gate 门禁阶段）

**做什么：** 先按标题+摘要与主题关键词重合度（`overlap >= 1`）做本地预筛并降序排列；随后将每篇摘要截断至 800 字符，且将拼装后的总文本硬截断在 100,000 字符（`_MAX_CANDIDATES_CHARS`），一次性发给 LLM 做相关性与质量双筛，输出 `shortlist.jsonl`（若全被拒则 `PAUSED`；不足 15 篇则自动从预筛列表补齐到 15 篇）。作为 Gate 阶段，若人工 `REJECT` 则回滚至 Stage 4。

- **筛选与排序规则：**

> 具体分为 **5 层规则**：
>
> 1. **主题词提取（`_extract_topic_keywords`）**：从 `research.topic` 提取长度 `>=3` 的非停用词英文词元，拼上 `research.domains` 中长度 `>=2` 的非停用词词元，保序去重。
> 2. **本地关键词命中预筛 + 稳定降序排列**：
>    - 对每篇候选拼接 `f"{title.lower()} {abstract.lower()}"`，统计命中的主题词个数 `overlap`（子串包含即算 1 次）。
>    - **过滤条件**：保留 `overlap >= 1` 的论文（写入 `keyword_overlap` 字段）；若全部被过滤为空，触发安全阀回退保留全量原始候选。
>    - **排序规则**：执行 `filtered_rows.sort(key=lambda r: r.get("keyword_overlap", 0), reverse=True)`。由于 Python Timsort 是稳定排序，而 Stage 4 输出已按 `(citation_count, year)` 降序排好，因此实际排序优先级为：**`keyword_overlap` 降序 → `citation_count` 降序 → `year` 降序**（注：Stage 4 末尾注入的 `seminal_library` 论文在同 `overlap` 分数下排在 API 论文之后）。
> 3. **字段裁剪与 100,000 字符硬截断**：
>    - 每篇 `abstract` 超过 `_MAX_ABSTRACT_LEN = 800` 字符时截断并加 `"..."`；同时直接 `row.pop("authors", None)` 删除作者列表以节省 token。
>    - 将 `filtered_rows` 逐行序列化为 JSONL 文本后，若总长度 `> 100,000` 字符（`_MAX_CANDIDATES_CHARS`），在 `100,000` 字符前的最后一个换行符处一刀截断，排在后面的候选直接无缘进入 LLM。
> 4. **LLM 相关性与质量双筛（6 条 Prompt 硬规则）**：
>    - 开启 `json_mode=True` 一次性送入 LLM，要求为保留论文打 `relevance_score (0-1)`、`quality_score (0-1)` 并写 `keep_reason`（注：配置里的 `quality_threshold` 默认是给 Stage 20 用的 10 分制数值 `4.0`，这里原样传给了 0–1 分制的 Prompt），严格执行 `ml.py` 的 6 条规则：
>      1. `DOMAIN MATCH`：真实研究领域必须一致，跨学科同名术语不算；
>      2. `METHOD RELEVANCE`：必须讨论可直接用于本课题的方法、基准或结论；
>      3. `CROSS-DOMAIN REJECTION`：严拒通信、数据库、社科等无关领域论文；
>      4. `RECENCY PREFERENCE`：方法论优先 2020+，但允许保留 2020 前仍在使用的奠基性工作；
>      5. `SEMINAL PAPERS`：`source='seminal_library'` 且关键词匹配（`relevance_score >= 0.7`）予以保留；
>      6. `QUALITY FLOOR`：无摘要、无发表场所（`venue`）且无引用数的“三无”条目直接拒掉。
> 5. **后处理补齐与门禁回滚规则**：
>    - **全拒暂停**：若 LLM 明确返回空列表 `{"shortlist": []}`，写出 `screen_meta.json` 并返回 `StageStatus.PAUSED`（不回填垃圾论文；下游 Stage 6 也有 IMP-21 守卫拒绝空 `shortlist.jsonl`）。
>    - **解析失败降级**：若 JSON 解析失败或无 LLM，直接取 `filtered_rows[:15]`，按排名递减赋分 `relevance_score = 0.75 - 0.02*i`、`quality_score = 0.72 - 0.015*i`。
>    - **不足 15 篇自动补齐（`_MIN_SHORTLIST = 15`）**：若 `0 < len(shortlist) < 15`，按 `filtered_rows` 顺序把标题未入选的论文补足到 15 篇，默认打上 `relevance_score=0.5, quality_score=0.5, keep_reason="Supplemented to meet minimum shortlist"`（因为 `filtered_rows` 此前已被原地删掉 `authors` 并截断摘要，补齐条目也会带入这一裁剪状态）。
>    - **HITL Gate 回滚**：Stage 5 默认属于 `hitl_required_stages: [5, 9, 20]`，非自动批准模式下置为 `BLOCKED_APPROVAL`；若人工 `REJECT`，按 `GATE_ROLLBACK` 回滚至 **Stage 4（`LITERATURE_COLLECT`）**。

##### Stage 6 KNOWLEDGE_EXTRACT（知识卡片提取）

**做什么：** 读取 `shortlist.jsonl`（主要只有元数据和摘要，不读 PDF 全文或代码）及可选 `web_context.md`，调一次 LLM 批量抽取每篇论文的 `problem`、`method`、`data`、`metrics`、`findings`、`limitations`，在 `stage-06/cards/` 下生成每篇一张 `.md` 知识卡片。

- **知识卡片示例（`wu2025efficiency.md`）：**

> **From Efficiency to Adaptivity: A Deeper Look at Adaptive Reasoning in Large Language Models**
>
> - **Cite_Key**: `wu2025efficiency`
> - **Problem**: Uniform reasoning strategies waste compute on simple problems and under-invest on complex ones. Need adaptive inference allocating effort based on task difficulty and uncertainty.
> - **Method**: Survey reframing reasoning through adaptivity lens: early stopping for confident predictions, dynamic compute allocation based on uncertainty signals, progressive refinement for complex queries.
> - **Data**: Literature review of adaptive reasoning methods (2023–2025).
> - **Metrics**: Compute efficiency, accuracy-cost tradeoffs, calibration of difficulty estimation.
> - **Findings**: Zero citations suggest novel framing. Identifies adaptive inference-time compute allocation as underexplored relative to fixed-depth reasoning chains, with potential for 10–100x efficiency gains on mixed-difficulty workloads.
> - **Limitations**: Zero citations indicate lack of validation; difficulty estimation mechanisms (uncertainty quantification) not fully addressed; limited empirical cost-benefit analysis.
> - **Citation**: Wu, L. (2025). *From Efficiency to Adaptivity: A Deeper Look at Adaptive Reasoning in Large Language Models*. arXiv. https://doi.org/10.48550/arxiv.2511.10788

---

文献检索策略、筛选和收集我不多做评价，不过这块知识卡片明显是有问题的：

1. **第一个问题是时间**：一般来说找 research gap 的话是要从同方向权威论文找到近期论文的，如果只是这样把前 24 条知识卡片拼成综述，很难说会不会遗漏近期论文；还有就是不同的论文在文献思考中作用是不一样的——权威论文我们看方向、看实验设置，近期论文主要看思路有没有做过、怎么继续延伸。
2. **第二个问题是信息损耗**：知识卡片本来就是有信息遗漏的，下面再压缩成综述，显然信息的遗失更多。
3. **第三个问题是为什么不直接读综述**：一般来说综述参考的论文不会像 24 篇这么少，我的处男作参考文献都有 40 篇了。

#### Phase C：Knowledge Synthesis（知识综合与假设生成，Stage 7–8）

**特点：** 从卡片压缩成一篇综述，再仅凭综述通过多视角辩论 / 锦标赛生成假设，最后附带非阻断新颖性检查。

##### Stage 7 SYNTHESIS（文献综合与 Gap 分析）

**做什么：** 从 `stage-06/cards/` 中按文件名排序读取前 24 张卡片（`sorted(Path(cards_path).glob("*.md"))[:24]`），拼接后调一次 LLM 做技术聚类并识别至少 2 个研究空白（Research Gaps），输出 `synthesis.md`。

- **具体的拼接后调一次 LLM 做技术聚类并识别至少 2 个研究空白过程：**

> 1. **按文件名字典序截取前 24 张卡**：定位 `stage-06/cards` 后执行 `sorted(Path(cards_path).glob("*.md"))[:24]`。注意：排序依据是 `.md` 文件名字母序（如 `ali2025...` 排在 `zhang2025...` 前），而非 Stage 5 的相关性 / 质量得分或引用数；第 25 张及之后的卡片直接丢弃。
> 2. **双换行纯文本拼接**：逐个读取全文并用 `"\n\n".join(snippets)` 拼成 `cards_context`（此时不再读取 `goal.md` 或 `problem_tree.md`，传给模板的 `domain_context` 也是空字符串 `""`）。
> 3. **单次 LLM 调用（`max_tokens=8192`）**：
>    - **System Prompt**：`You are a synthesis specialist for literature reviews.`
>    - **User Prompt**：
>      ```text
>      Produce merged synthesis output (topic clusters + research gaps).
>      Output markdown with sections: Cluster Overview, Cluster 1..N, Gap 1..N, Prioritized Opportunities.
>      Topic: {topic}
>      Cards context:
>      {cards_context}
>      ```
> 4. **直接落盘（无结构解析校验）**：将 `resp.content` 原样写入 `stage-07/synthesis.md`。虽然 `contracts.py` 的 DoD 写着 `"Topic clusters + >=2 research gaps identified"`，但 Prompt 本体只写了 `Gap 1..N`，且 `executor.py` 在落盘后只校验 `synthesis.md` 文件非空（`st_size > 0`），并没有正则检查是否真的包含 `>=2` 个 Gap（只有在无 LLM 的 fallback 模板里硬编码了 `Gap 1` 和 `Gap 2`）。

- **`synthesis.md` 产物示例：**

> **Merged Synthesis: Training-Free Agent Improvement Methods**
>
> - **Cluster Overview**: The literature reveals five primary clusters of training-free agent improvement methods... Citation patterns reveal **high-competition areas** (adaptive RAG with 35 citations in 4 months...) versus **low-competition opportunities** (decentralized multi-agent systems, diversity-preserving debate mechanisms at 0 citations)...
>
> ---
>
> - **Cluster 1: Inference-Time Reasoning Enhancement**
>   - *Core Techniques*: Adaptive compute allocation based on uncertainty signals, tree-of-thought search with dynamic branching...
>   - *Key Papers*: Wu et al. (2025)...; Engineer (2026)...; Ke et al. (2025)...
>   - *Validated Mechanisms*: Dynamic branching in tree search prevents exhaustive exploration...
>   - *Gaps*: ① Calibration of difficulty estimators (uncertainty signals may misclassify hard-but-solvable problems...); ② Cost-benefit formalization (lack of principled stopping criteria...).
> - **Cluster 2: Multi-Agent Coordination Mechanisms** *(... 共 Cluster 1..5)*
>
> ---
>
> - **Gap 1: Inference-Time Neurosymbolic Hybrids with Formal Guarantees**
>   - *Problem*: Neural systems lack logical consistency; existing neurosymbolic work emphasizes differentiable training...
>   - *Opportunity*: Develop non-differentiable symbolic solvers (SAT, SMT, ASP) as verification oracles for LLM reasoning chains...
>   - *Validation Path*: 1. Benchmark on Lean/Coq... 2. Measure verification overhead vs. accuracy gain on MATH, GSM8K...
>   - *Competition Level*: Low (0–13 citations).
> - **Gap 2: Diversity-Preserving Multi-Agent Debate with Dynamic Role Allocation**
>   - *Problem*: Multi-agent debate degenerates into homogeneity; static initialization cannot reallocate roles...
>   - *Opportunity*: Combine DynaDebate's diversity preservation with adaptive role transitions triggered by output entropy...
>   - *(... 共 Gap 1..5)*
>
> ---
>
> - **Prioritized Opportunities**
>   - **Tier 1 (High Potential, Low Competition, Near-Term Feasibility)**:
>     1. *Gap 2: Diversity-Preserving Multi-Agent Debate with Dynamic Roles* (Target: NeurIPS / ICLR)
>     2. *Gap 3: Adaptive Inference-Time Compute with Calibrated Stopping* (Target: ICML / ACL)
>   - **Tier 2 / Tier 3** ...

##### Stage 8 HYPOTHESIS_GEN（研究假设生成）

**做什么：** 读取 `synthesis.md`（不再直接读取原始论文或卡片），要求生成至少 2 个可证伪假设，写入 `hypotheses.md`。内部支持三种生成路径（按配置三选一）：

- **单模型多视角（默认）**：同一模型分饰 `innovator`（大胆创新）、`pragmatist`（工程务实）、`contrarian`（反方挑刺）三个角色生成初稿，再汇总合成；
- **多模型辩论（`debate_enabled`）**：不同面板模型认领不同角色，经过 $r$ 轮反驳（Rebuttal），由独立评审模型（`reviewer_llm`）打分排序，再由主模型锚定排名合成终稿；
- **Best-of-N 锦标赛（`tournament_enabled`）**：并行生成 $N$ 份候选假设集，由独立裁判打分选出唯一胜者。
- **收尾动作**：若存在 `hitl_guidance.md` 则用 LLM 改写一遍；往 `IdeaWorkshop` 里塞一条 500 字摘要占位记录；最后调用 `check_novelty()` 基于关键词 Jaccard + 标题相似度检索 S2 / arXiv 写出 `novelty_report.json`——但无论查重结果是不是建议 `abort`，Stage 8 都会直接返回 `DONE` 放行。

- **`hypotheses.md` 产物示例：**

> **Final Research Hypotheses: Training-Free Agent Improvement**
>
> - **Synthesis Approach**: The strongest synthesis **preserves the innovator's mechanistic insights while incorporating the contrarian's falsification criteria and the pragmatist's execution reality**.
> - **Unresolved disagreement preserved**: Whether "training-free" is methodologically coherent remains contested...
>
> ---
>
> - **Hypothesis 1: Entropy-Driven Role Fluidity Has Bounded Gains Over Simple Ensembling**
>   - **Core Claim**: Multi-agent debate with dynamic role reallocation (explorer / critic / synthesizer transitions triggered by output entropy) will achieve 8–15% accuracy gains over static-role debate **but only 3–8% gains over compute-matched independent ensembles** on adversarial QA tasks.
>   - **Measurable Predictions**:
>     - *Success condition*: 12% ± 3% accuracy improvement over static-role debate on TruthfulQA adversarial (200 examples); 5% ± 2% over independent 3-agent best-of-3 ensemble; SBERT pairwise cosine distance increases by ≥0.15.
>     - *Failure condition*: If dynamic vs. ensemble gap < 3%, reject coordination hypothesis (contrarian wins: pure error averaging); if entropy thresholds require > 5 tuning iterations per domain, it is not training-free.
>     - *Informative null result*: If static roles already achieve > 0.6 semantic diversity and match dynamic accuracy...
>   - **Resource Requirements (Pragmatist-Validated)**: Compute: 3,600 API calls ≈ \$110 | Infrastructure: Python, OpenAI/Anthropic API, `sentence-transformers`.
>
> ---
>
> - **Hypothesis 2: Conformal Prediction Enables Adaptive Stopping Only When Base Model Uncertainty is Well-Calibrated** *(... 及 Hypothesis 3 + Meta-Commentary: Unresolved Disagreements We Preserved)*

- **三种生成路径具体过程：**

> **路径 1：单模型多视角（默认路径，共 `3 + 1 = 4` 次同模型调用，无打分）**
>
> - **Step 1（三角色独立生成，`_multi_perspective_generate`）**：用同一个主模型 `llm` 依次扮演三个角色各生成至少 2 个假设，分别写入 `stage-08/perspectives/{innovator,pragmatist,contrarian}.md`：
>   - `innovator`：追求高风险高回报与跨领域类比，硬性要求超越渐进式组合、单 GPU 30 分钟内可测、给出明确拒真指标阈值与风险等级；
>   - `pragmatist`：聚焦低算力可行性、工程简洁性与成熟基线，给出资源估算；
>   - `contrarian`：专挑主流假设漏洞、盲点与混淆因素，给出替代假设及有信息量的阴性结果。
>   - 若三个角色全部报错失败，回退至硬编码模板 `_default_hypotheses(topic)`。
> - **Step 2（无裁判直接汇总，`_synthesize_perspectives`）**：把三份 Markdown 按 `### Perspective: <role>\n<text>` 用 `---` 拼接，套入 `hypothesis_synthesize` 子模板再调 1 次主模型 `llm`，要求合成 2–4 个最终假设（吸收 `innovator` 最强机制 + 回应 `contrarian` 质疑 + 落地 `pragmatist` 算力约束 + 明确保留未解决的分歧而非强行和稀泥）。
>
> ---
>
> **路径 2：多模型辩论（`debate_enabled: true`，深度博弈 + 评审打分 + 锚定合成）**
>
> - **Step 1（组建模型面板与角色绑定，`build_panel_llms`）**：将 `[primary_model, reviewer_model, *fallback_models]` 保序去重，为每个模型克隆出关闭 fallback 链的独立 `LLMClient`；按 `panel[i % len(panel)]` 轮询把 `innovator / pragmatist / contrarian` 绑定给不同模型（若只配了 1 个模型则退化为单模型多角色辩论）。
> - **Step 2（Round 0 立论）**：各角色的绑定模型各自生成初稿（带 `attempts=2` 重试，仍为空则丢弃该角色），写入 `stage-08/perspectives/<role>.r0.md`。
> - **Step 3（`1..rounds` 轮交叉反驳，`debate_rebuttal`）**：轮数取环境变量 `ARC_DEBATE_ROUNDS` 或 `config.llm.debate_rounds`（默认 1 轮；存活角色 `<2` 则跳过）。每轮每个角色同时看到自己的上一轮立场 `own_position` 和其他所有角色的上一轮全文 `others`，被要求反驳对方弱点、用证据防卫或修正自身立场并承认对方合理之处，结果写入 `<role>.r<r>.md`（若某轮输出为空则保留上一轮立场）。
> - **Step 4（独立评审打分 + 主模型锚定合成，防自偏好 & 防弱裁判抹平细节）**：
>   - *若配置了独立 `reviewer_model`（`split=True`）*：拆成两步——① 先由 `reviewer_llm` 对各角色终稿按 **严谨性（rigor）、证据（evidence）、可证伪性（falsifiability）** 打 1–10 分并从优到劣排序（每项一句理由，只评判不改写），写入 `perspectives/debate_scores.md`；② 将这份评分排名拼在各角色终稿最上方，交回更强的主生成模型 `llm` 调用 `hypothesis_synthesize` 写出可证伪的最终假设。
>   - *若未配独立 `reviewer_model`（`split=False`）*：由主模型在单次调用中一并完成 1–10 打分排序与最终合成。
>   - 全程元数据写入 `perspectives/debate_record.json`；若整场辩论抛异常，兜底回退 `_default_hypotheses(topic)`。
>
> ---
>
> **路径 3：Best-of-N 锦标赛（`tournament_enabled: true` 且 `tournament_candidates >= 2`，广度采样 + 择优淘汰，不融合）**
>
> - **Step 1（构造 N 份候选 Prompt 与生成模型池）**：候选数 `_n` 取环境变量 `ARC_TOURNAMENT_CANDIDATES` 或 `config.llm.tournament_candidates`（默认 `3`）。将三个角色模板按 `i % len(_roles)` 循环展开成 `_n` 份 `(system, user)`；生成模型池取 `build_panel_llms(config) or [llm]`（若同时开了 `debate_enabled` 则多模型轮询生成，否则同一主模型跑 `_n` 次）。
> - **Step 2（独立生成 N 份候选集）**：依次调用 `generators[i % len(generators)]`（`max_tokens=8192`），剔除报错或空文本输出，存活候选紧凑编号写入 `stage-08/tournament/hypset_0.md`、`hypset_1.md`……（若仅存活 1 份则免审直接胜出）。
> - **Step 3（独立裁判一次性 JSON 打分选唯一胜者，`tournament_rank`）**：由 `reviewer_llm`（未配则回退 `llm`）对照全部存活候选，按 **新颖性（novelty）、可行性（feasibility）、严谨性（rigor）** 打 1–10 分，强制只输出 JSON：`{"rankings": [{"id": 0, "score": 8, "reason": "..."}], "winner": 0}`，原文存入 `tournament/judge_verdict.md`、统计存入 `tournament/tournament_record.json`。
> - **Step 4（胜者直出，不做二次合成）**：`_parse_winner()` 提取 `winner` 对应的 `candidates[winner_idx]` 原封不动作为最终 `hypotheses.md`（若 `winner` 字段非法则取 `rankings` 最高分项；若裁判调用或 JSON 解析彻底失败则保底取 `hypset_0`）。


OK，对这个仓库的 idea 部分分析结束了，我用的时候虽然感觉很难用，但是没想到这么差，实在太差了。

接下来是对其他开源仓库的分析，会简略一点，大部分地方只说思路，少部分比较重要的我会详细分析（主要让 Gemini Carbon 撰写）。

---

### autoresearch

**一句话定位：** 彻底砍掉文献检索与前置空想，用“**固定预算的高频真实验闭环**”替代独立 idea 阶段。

- **核心流程（`program.md` + `prepare.py` + `train.py`）**：
  - 整个仓库极小，压根没有文献搜索、问题拆解或知识卡片环节。人类预先在只读的 `prepare.py` 中锁死数据加载、**单卡 5 分钟固定训练时间预算**以及唯一真实评估指标 `val_bpb`。
  - Coding Agent 读取单页操作指南 `program.md` 和当前训练脚本 `train.py`，直接进入无限自主循环：**查看当前分支与 `results.tsv` 历史实验记录 → 构思一个具体的架构 / 优化器 / 超参改动并直接修改 `train.py` → `git commit` → 跑满 5 分钟真实训练 → 若 `val_bpb` 下降则保留提交推进分支，若持平、变差或崩溃则 `git reset` 回退**。
  - 在指南中显式加入了**简洁性准则（Simplicity Criterion）**：涨点极微弱（如 `0.001`）却引入大量复杂脏代码的改动不值得保留；反过来，删减代码还能维持甚至提升指标则优先保留。
- **对比与启示**：它走向了 AutoResearchClaw 的另一个极端——绝不在没跑实验前拍脑袋写一份几千字的 `goal.md` 大饼，而是让人类先把评测场（Harness）搭死，每个小 idea 都在 5 分钟内用真实梯度和验证集指标说话。局限在于它本质是面向单一明确指标的局部架构/超参搜索，缺乏跨文献发现宏观新问题（Research Framing）的能力。

这个我觉得可能参考性不是很高，因为这个是增量型实验的自动化，可能和我们大部分人想做的东西不太一样。

---

### AI-Scientist-v3（附 v1 → v2 → v3 演进对比）

**一句话定位：** Sakana AI 三代系统在 idea 阶段的演进，非常直观地展示了社区是怎么一步步从“**给死代码微调**” → “**开放式边搜摘要边想题目**” → 最终在 v3 退回到“**在固定评测沙盒里，让真 Coding Agent 看着历史实验结果一轮一轮提小假设**”的。

#### 1. v1（`generate_ideas.py`）：绑死一份现成代码，纯脑补后再查重

- **输入是什么**：人类必须预先准备一个模板文件夹，里面放好一份已经能跑通的完整基线代码 `experiment.py`（比如一个现成的 NanoGPT 训练脚本）和几个人工写的点子示例 `seed_ideas.json`。
- **怎么生 idea**：把整份 `experiment.py` 源码塞进 Prompt，问大模型：“在不引入新数据集和额外资源的前提下，你还能把这份代码怎么改一改？”模型在单段对话里自我反思（Reflection）最多 5 轮，吐出一个包含修改计划和自我打分（`Interestingness / Feasibility / Novelty`）的 JSON。等 20 个点子**全部闭门造车想完之后**，代码才去调 Semantic Scholar / OpenAlex 搜摘要做新颖性查重——也就是说，**文献压根没有参与灵感的产生过程**。

#### 2. v2（`perform_ideation_temp_free.py`）：去掉代码模板，改成“搜摘要 ↔ 改方案”的 5 轮交互循环

v1 最大的槽点是“没法脱离人类写好的 `experiment.py` 自由想题目”，于是 v2 搞了所谓的 **Template-free（去模板化）**：

- **输入变成了什么**：不再需要任何基线代码，输入只是一小段类似学术会议 Workshop 征稿启事的 `.md` 文本（代码里叫 `workshop_description`，例如仓库自带的例子只有 10 行：标题、关键词和一段 200 字的大方向背景介绍）。
- **具体怎么跑（5 轮单步动作状态机）**：每生成一个新点子，代码会开最多 `num_reflections = 5` 轮对话。在每一轮里，系统强制大模型只能从**两个动作**里二选一输出（`ACTION` + `ARGUMENTS`）：
  1. `SearchSemanticScholar`：模型给出一句查询词 `{"query": "..."}`，Python 脚本立刻去调 Semantic Scholar API 搜回一批相关论文的标题、摘要、年份和引用数，拼进下一轮 Prompt 的 `{last_tool_results}` 里喂回给模型；
  2. `FinalizeIdea`：当模型觉得文献查清楚了、点子打磨好了，就调用这个动作直接交卷，跳出 5 轮循环。

> **v2 单次生成 idea 的真实交互轨迹示意：**
>
> - **Round 1**：模型读完大方向背景，先想出一个初步脑洞，输出 `ACTION: SearchSemanticScholar` 去搜这个脑洞有没有人做过；
> - **Round 2–3**：模型读到脚本搜回来的真实论文摘要，发现“原想法撞车了”或“可以结合某篇刚搜到的工作改得更巧”，于是修改假设，也可以继续换词再搜一次；
> - **Round 4**：模型输出 `ACTION: FinalizeIdea`，提交最终的结构化研究提案 JSON（包含 `Name`、`Title`、`Short Hypothesis`、`Related Work`（专门写明与刚才搜到的文献有何区别）、`Abstract`、`Experiments`、`Risk Factors and Limitations`）。

#### 3. v3 / The Agentic Scientist：放弃“前置憋大招”，把生 idea 变成实验循环里的单步迭代

到了最新的 v3（仓库已改名为 *The Agentic Scientist*），Sakana AI 的思路发生了 180 度大转弯——**它不再像 v2 或 Claw 那样在跑实验前先把整篇论文的宏大 idea 定死，而是改成了类似 `autoresearch` 但工程约束重得多的“实验迭代内生 idea”模式：**

- **起点是一份“竞赛题包”（`task.md` + 只读裁判 `evaluate.py`）**：
  任务目录里预先放好了待改进的初始代码 `program.py`、只读评分脚本 `evaluate.py`（跑完会输出总分 `combined_score` 和合法性标记 `correct: true`），以及一份任务说明书 `task.md`（写明优化目标、允许修改 `src/` 下哪些文件、禁止触碰哪些接口、单次运行限时几分钟）。
- **执行者换成了真正的命令行 Coding Agent**：
  不再用 Python 脚本自己发 HTTP 请求调单次大模型，而是通过 Headless CLI 在 Docker 容器里直接拉起全权限的 **Claude Code / Codex / Gemini CLI**，通过挂载不同的 `SKILL.md` 技能书指挥它干活。
- **核心流程（`campaign_loop.py`）：生 idea 嵌在 `cycle_index = 1, 2, ...` 的实验大循环里**：
  在核心的 `investigation`（探索）阶段，每一轮（Cycle）按以下四步闭环推进：

> 1. **看历史账本，只提“下一步”的 1 个假设（调用 `create-idea` Skill）**：
>    Coding Agent 先读取三份材料：① `task.md` 任务书；② 当前“守擂成功”的历史最高分代码与分数（源码里叫 `incumbent`，即当前擂主，比如第 1 轮跑出了 `combined_score = 0.82`）；③ 本地经验记忆文件 `memory.md`（记录着前几轮试过什么思路、涨了多少分或为什么报错崩溃；跑多轮后还支持按周期归档剪枝 `prune`，防止历史包袱锁死思路）。看完后，Agent **只提出当前这一轮要试的 1 个具体改进假设**，写出 `idea_bundle.json` 和 `target_rubrics.json`。
> 2. **跑实验前先过“防吹牛硬校验”（`load_idea_artifacts`）**：
>    这是 v3 最有意思的设计。在 Claw 里，假设写得再天花乱坠，后面写代码时偷偷糊弄个最简单的 MLP 也能蒙混过关；而 v3 在点子刚生成出来、还没开始改代码前，Python 调度器就会强行校验这个点子是否附带了两条**机器可自动判卷的硬指标（Rubrics）**（校验不过直接把报错打回给 Agent 重写）：
>    - **`metric` 数值门槛**：系统自动把当前擂主分数填进去，生成硬门槛 `combined_score > 0.82`（跑完实验打不赢当前擂主就不算成功）；
>    - **`implementation` 源码防偷懒检查（`source_contains`）**：如果点子声称“本轮要引入余弦退火调度器”，就必须在 JSON 里同步写出静态代码检查规则，例如：
>      ```json
>      {
>        "verification": {
>          "type": "source_contains",
>          "patterns": ["CosineAnnealingLR"]
>        }
>      }
>      ```
>      等实验跑完，框架真的会去扫代码里有没有出现 `"CosineAnnealingLR"`，防止模型“嘴上提创新、手里写空壳”。
> 3. **改代码 → 跑 `evaluate.py` 验分 → 记入 `memory.md`**：
>    契约校验通过后，Coding Agent 才动手改代码并运行评测器，把这轮的成败得失追加写进 `memory.md`；若击败擂主且通过源码检查，则晋升为新擂主，进入下一轮 `cycle_index + 1`。
> 4. **文献检索反而被后置到了写论文阶段（`retrieve-references` Skill）**：
>    在整个提点子和跑实验的循环里，v3 默认并不强制去搜论文；而是等所有实验、消融（`ablations`）和密封终测（`final_evaluation`）全部跑完决出最终冠军方案后，写论文时才调脚本依次去 Semantic Scholar → OpenAlex → Google Scholar 抓取 8–15 篇真实 BibTeX 来写 Related Work。

- **对比与启示**：可以看到，Sakana AI 在 v2 试过“开放式搜摘要想点子”之后，到了 v3 反而退回到了更务实的工程受控路线——用**“擂主比拼 + 源码特征静态核验 + `memory.md` 实验笔记”**把提假设和改代码死死绑在了一起；代价则是跟 `autoresearch` 类似，它的强项在于围绕一个既有评测指标做深度算法演化，而不是从文献海洋里从零发掘一个全新的科学问题。

可以看到的是，v2还是非常简单的，无非一个大模型提idea->查重loop；v3不知道为什么回到了v1的思路，把增量式loop改复杂了一些而已。

---

### AgentLaboratory

**一句话定位：** 主打“**先搜摘要、挑中后下载 ArXiv PDF 读全文（读完 3 步自动从上下文清退）+ 博后与博士生多轮对话磨方案 + 人类可随时插手打回**”。

它的前两个阶段（`ai_lab_repo.py` 里的 `literature_review` → `plan_formulation`）完整对应 idea 与方案构思过程，代码逻辑比表面看起来要巧妙不少：

#### 1. 阶段一：`literature_review()` —— 博士生单人查文献、读 PDF 全文、用“3 步倒计时”防爆上下文

在这一步，大模型扮演博士生（`PhDStudentAgent`），跑一个最多 `max_steps` 步的交互循环。系统规定博士生**每一轮只能发出以下三种命令块之一**：

1. **发 `SUMMARY` 搜摘要列表初筛**：
   博士生输出 ```` ```SUMMARY \n 搜索关键词 \n ``` ````，Python 脚本去 ArXiv 搜出最相关的 5 篇论文，把每篇的 `标题 + 摘要 + 发表日期 + arXiv ID` 返回给博士生挑。
2. **发 `FULL_TEXT` 下载 PDF 读全文（核心亮点：`EXPIRATION 3` 自动过期淘汰）**：
   博士生从摘要里看中某篇（比如 `2501.12345`），下一轮输出 ```` ```FULL_TEXT \n 2501.12345 \n ``` ````。Python 脚本会**真的把这篇论文的 PDF 下载到本地**，用 `pypdf` 逐页提取出前 `50,000` 字符的正文（足够覆盖正文公式、方法细节和实验表格）喂给博士生。
   - **怎么解决几篇全文把上下文撑爆的问题？** 源码（`agents.py` 第 265–275 行）做了一个很巧的“借书还书”机制：博士生的对话历史 `self.history` 里，每条消息都带一个生命周期计数器。普通对话常驻保留，但这 5 万字的论文全文塞进历史时会被打上 ```` ```EXPIRATION 3 ```` 标签（寿命只有 3 步）——每往前对话 1 步寿命减 1，**3 步之后代码直接 `self.history.pop()` 把这篇 5 万字全文从历史上下文里彻底删掉**！
3. **发 `ADD_PAPER` 趁热打铁写精读笔记入库**：
   趁着那 5 万字全文还在 3 步记忆窗口里，博士生必须在下一轮立刻输出 ```` ```ADD_PAPER \n 2501.12345 \n 这篇论文的详细方法与实验结果总结... \n ``` ````，把亲眼读过全文后提炼出的高密度总结存进 `self.lit_review` 列表（然后原 PDF 全文随后就在历史里过期消失了，腾出干净的上下文去读下一篇）。

当 `self.lit_review` 攒够 `num_papers_lit_review`（默认 **5 篇**）时，代码把这 5 份全文精读笔记拼成最终综述 `lit_review_sum` 收工。

#### 2. 阶段二：`plan_formulation()` —— 博后与博士生“二人转”多轮对话定方案 + 人类随时打回

拿到那 5 篇全文精读笔记 `lit_review_sum` 后，不再像 Claw 那样调一次模型直接填表，而是开启两个角色的**交替对话循环**：

- **第 1 棒（`PostdocAgent` 博后指导）**：博后读完综述先开口，输出 ```` ```DIALOGUE \n 我觉得可以基于这几篇文献切入某某方向，设计一个简洁的实验验证某某假设，你怎么看？ \n ``` ````；
- **第 2 棒（`PhDStudentAgent` 博士生细化）**：博士生收到博后的话，回复 ```` ```DIALOGUE \n 我建议具体采用某某模型结构、选哪类数据集、对比哪些 baseline…… \n ``` ````；
- **多轮打磨直到博后拍板交卷**：两人来回发 `DIALOGUE` 讨论几轮后，一旦博后觉得方案细节（模型、数据集类型、具体实验步骤）已经清晰成熟，就不再发 `DIALOGUE`，而是输出终结指令 ```` ```PLAN \n 最终完整实验方案大纲... \n ``` ```` 结束循环。
- **原生 Human-in-the-loop 钩子**：在“文献综述”和“方案制定”两个阶段结束时，代码都留了 `human_in_loop_flag` 判断——如果开启了人机协同（co-pilot）模式，终端会直接把综述或方案打印给人类看；人类如果不满意，直接敲一行修改意见就能触发 `retry` 打回重搜或重聊。

- **对比与启示**：相比 Claw 把每篇摘要砍到 800 字抽卡片，AgentLaboratory 证明了**“摘要初筛 → 核心论文拉 5 万字全文精读 → 趁热写完笔记后 3 步自动清退全文”**在工程上既省上下文又能读到真正的公式与实验细节；美中不足的是默认只攒 5 篇论文就收工，文献广度还是偏小。

这个第二阶段的第1棒我就很质疑，你这个所谓的博后agent连这个领域的文献上下文都没有，你怎么能找对方向呢，你的insight和瞎猜有啥区别？接下来博士生agent也被带歪了。

---

### AI-Researcher

**一句话定位：** 走“**交互式翻页精读论文 LaTeX 全文 + 深挖参考论文官方开源代码库**”双轮驱动路线，是目前公开系统里对“参考现有工作”做得最扎实的一套设计。

- **核心流程（`run_infer_idea.py` + `idea_agent.py` 中的 `Reference-Based Ideation` 模式）**：
  1. **前置双下载（LaTeX 论文源码 + GitHub 参考仓库）**：给定课题与种子文献列表后，先搜索各篇论文对应的 GitHub 仓库，由 `Prepare Agent` 筛选出至少 5 个高价值参考代码库克隆到本地工作区；同时调 `download_arxiv_source_by_title` 直接下载对应论文的 **ArXiv LaTeX（`.tex`）源码全文**（相比 PDF 硬转文本，LaTeX 源码完整保留了所有数学公式、符号定义与实验表格细节）。
  2. **`Paper Survey Agent`（模拟真人的翻页浏览工具 + Generate-and-Select）**：它没有把所有论文硬拼成一个几万字的 Prompt 一次性喂给模型，而是给 Agent 挂载了一组局部阅读器工具（`open_local_file`、`page_up_markdown` / `page_down_markdown`、`find_on_page_ctrl_f`、`question_answer_on_whole_page`）。Agent 按需翻页检索精读完参考论文后，先连续多轮发散生成 `IDEA_NUM = 5` 个候选方案（强制要求写明挑战、现有方法局限、动机、**尽可能完整的数学公式**及预期指标），随后再执行一轮自我对比择优与补全（Select & Enhance），敲定最终的 1 个核心 idea。
  3. **`Code Survey Agent`（将 idea 对齐到前人真实代码实现）**：这是整个仓库最亮眼的一环——选定 idea 后，并不是马上拍脑袋写实验计划，而是立刻交接给专门的 `Code Survey Agent`，利用 `gen_code_tree_structure`、`list_files`、`read_file` 去翻看刚才克隆下来的参考论文代码库，**强制把新 idea 里的每一个学术概念映射到现有代码仓库的具体目录结构、数据流和函数实现上**，输出一份详尽的 `model_survey` 代码级调研报告，最后才交给下游去制定编码计划。
- **对比与启示**：这套流程精准命中了人类做科研找 idea 的真实习惯——**“看顶会论文的公式细节 + 翻它开源代码的真实写法”**。用按需翻页读 `.tex` 全文避免了“摘要压卡片再压综述”的层层信息漂移，又用 `Code Survey Agent` 堵死了“光看摘要瞎提口号、落地写代码时两眼一抹黑”的断层。

---

说一些我自己的感受吧，我觉得就是不要对"agent cosplay"这件事这么迷恋，你给agent不同的人格辩论或者怎么样，真的有用吗？我自己的感受是往往用处不大，我自己的感受是在idea这个阶段，一个和你讨论的agent，一个对这个idea进行review的agent即可。或者干脆只有和你讨论的agent。


读完这些内容了，我也要先对我自己的上下文做一个整理。
首先要解决的是我们在我们的系统中要解决的问题：
1. idea讨论方式：多段检索，什么是"多段检索"呢，就是首先要对指定方向进行一个比较广的调研，然后这个时候通过人的沟通包括agent的推理将小方向固定，然后再对小方向论文进行文献检索，形成论文地图，然后从已有论文上进行改进或者进行进一步的idea思考
2. 上面说的比较广的调研，也就是所谓"广搜"具体怎么做，读综述还是怎么做
3. 怎么固定小方向，有没有什么标准
4. 论文检索的时候具体怎么做，怎么检索，怎么过滤等，怎么能把论文搜索全，实际上AutoResearchClaw虽然号称有很多检索规则什么的，但是我自己使用的时候往往有很多已经做过的工作它没有检索出来，还不如网页版的ChatGPT
5. 论文地图怎么形成，产物应该怎么进入上下文
6. 多个论文应该是有用处不一样的，有你主要参考的baseline，该方向的权威论文，比较新的论文，这部分怎么取舍，包括你后面的实验设计，肯定是要对直接baseline去进行一个对比的，你的实验设计也要主要参考，虽然可能下载30篇论文，但是显然这些论文的权重是要不一样的
7. 我们看到上面有个AI-Researcher工具叫Paper Survey Agent，他们选择模拟人类翻页浏览论文，这样是不是会更好点，或者我们要提出更好的做法，包括这个地方的上下文控制
8. 具体的科研还是有不同的情况的，有些可能是在已有仓库上增加模块减少模块等去修改他们已有的代码，有些可能是在n篇工作中找还没有研究的空白去做，这个工具我更偏向于后者，但是后者和前者的区别可能也不是很大，有的时候从其他子领域往本领域现有方法上迁移一个模块也是good work，这个工具怎么能都能做到呢
9. 一定要避免先射箭后画靶，我们可以看到AutoResearchClaw和AgentLaboratory都有这个问题，你让ai用概率先射箭肯定是不可避免的劣质idea
10. 虽然这个阶段我们主要在思考idea生成的问题，但是到下一个阶段的接力，也就是实验设计上，用什么Benchmark，实验具体的设置，设置哪些实验，和哪些方法对比，都和你的参考论文有关系。一般来说是要参考这个小方向大家共用的一些设置的，也要考虑时效性，顶会审稿中，你的对比baseline是一定要有比较近期的工作的
11. 这个阶段需要人类和agent做不少idea方面的讨论，第一个问题是agent-human gap，agent总是说一些human看不懂的话，是因为两者上下文差别巨大，很多信息human不知道，要让agent说人话；第二个问题是怎么让讨论不出现明显的drift，不让讨论偏移主题太多
12. 说到底设计这个多段检索，制作论文地图的目的是把agent的思考范围限制，让它们从已有工作出发做贡献。包括聚焦小方向，也是在减小上下文负担

这12个问题算是我对我的系统设计agent在设计这个系统的过程中的基石问题。

---

### ResearchFlow

**基于上面这 12 个基石问题，我把自己的 idea 阶段工作流沉淀成了 [ResearchFlow](https://github.com/legend91019/ResearchFlow) 仓库（当前为 `v0.1.0`，聚焦 Phase I 实证型 Idea 讨论与文献建图）。下面仿照拆解 AutoResearchClaw 的方式，把它的核心架构、每个阶段到底是“程序控还是提示词控”、原版提示词长什么样、具体怎么检索和读论文、真实产物示例，以及最关键的“上下文怎么控制、什么时候清掉”一次性讲清楚。**

先给一句话总定位：**ResearchFlow 没有总控 Python 状态机。** 与 AutoResearchClaw 写 ~7.1 万行代码重造 23 阶段 Agent 运行时正好相反，ResearchFlow 是一套 **科研工作空间协议（Research Workspace Protocol）**——把**检索规划、多轮追查、语义筛选、科研推演**全部交回给原生编码宿主（**Claude Code / Codex / Antigravity**）及其子智能体，只把必须确定性执行的脏活（拉双向引文网、无损解包 `.tex` 建行号目录、浅克隆官方代码仓）写成 2 个零第三方依赖的 Python 工具脚本。整套核心代码加协议模板一共只有约 **2,150 行**：

> ```text
> ResearchFlow/
> ├── AGENTS.md                        # 全局协议宪法（86 行，Codex / Antigravity 自动加载）
> ├── CLAUDE.md                        # Claude Code 入口（4 行，指向 AGENTS.md）
> ├── skills/                          # 4 个按阶段按需读取的技能提示词（共 263 行，严禁一次全读）
> │   ├── idea-stage1-landscape/SKILL.md
> │   ├── idea-stage2-literature-map/SKILL.md
> │   ├── idea-stage3-ideation/SKILL.md
> │   └── idea-stage4-review-handoff/SKILL.md
> ├── scripts/                         # 2 个纯 Python 标准库确定性工具（共 1,237 行）
> │   ├── cite_graph.py                # S2 + OpenAlex 双源容错双向引文网络（660 行）
> │   └── fetch_paper.py               # arXiv/PDF 原始材料无损解包 + 行号目录 + 代码浅克隆（577 行）
> ├── templates/                       # 6 份 Markdown 状态/档案/审计模板（共 185 行）
> ├── tests/                           # 单元测试与协议完整性校验（共 372 行）
> └── workspaces/<project_slug>/       # 每个课题独立的磁盘持久化工作空间
> ```

---

#### 全局协议底座：`AGENTS.md`（先给宿主定四条硬规矩）

宿主打开仓库后会自动读取 `AGENTS.md`，检查 `workspaces/<project_slug>/` 下已经生成到哪一份阶段文档（`01_scope.md` → `04_handoff.md`），**只加载当前所处阶段的单个 `SKILL.md`**，并全程执行四条硬规矩：

1. **核心认识论铁律（回应基石问题 9）**：
   - **严禁“先射箭后画靶”**：没读真实文献前，绝不许编造 `Novel Angle`、钦定 Benchmark 或预估涨点幅度；
   - **证据四分法**：所有论文档案和讨论记录必须把四类信息拆开写清楚，绝不混为一谈——**`[作者声称]`**（摘要/引言怎么吹）、**`[实验实证]`**（实验表和附录真正控制并证明了什么，**同步注明未控制的混杂变量**）、**`[模型推断]`**、**`[未验证假设]`**；
   - **原始材料是唯一事实源**：`papers/<slug>/source/` 里的原始 `.tex` 和 `repo/` 里的官方代码才是唯一真相，笔记和索引只是目录；聊到具体公式或函数必须回查原文件行号；
   - **轻对话、重节点**：平时讨论紧凑直接，不每聊两句就重写模板；没查证的字段老实写 `待核实`。
2. **沟通与表达规范（回应基石问题 11 的 Agent-Human Gap）**：
   - **拒绝失真的“大白话比喻”**：首次引入子领域概念、指标或数学对象时，用简练准确的学术语言把两件事铺垫清楚——它具体指什么（输入输出/操作位置）、它是为解决前人什么局限提出来的；
   - **始终保持 `A → B → C` 时间演进视角**：任何细分方向都按“早期 A 怎么做、暴露了什么坑 → 中期 B 改了什么 → 近期 C 推到哪一步、留下什么新矛盾”来梳理，帮人快速建起坐标系。
3. **四态交互控制准则（回应基石问题 11 的防 Drift，同时防主 Agent 护短）**：

   | 你的发言意图 | 典型表现 | 主 Agent 的硬性反应 | 是否改主线 |
   | :--- | :--- | :--- | :---: |
   | **`Explore`（发散探询）** | 随口试探新念头（“换成对比学习行不行？”） | 对照论文地图客观评估利弊与代价；**严禁讨好式顺杆爬推翻主线** | 否 |
   | **`Challenge`（质疑假设）** | 质疑根基前提或提混杂解释（“涨点是不是只是因为梯度变小了？”） | **严禁替原方案护短辩护！** 立刻回查原论文实验与代码核实，未排除则降级为待证风险 | 视证据而定 |
   | **`Refine`（局部打磨）** | 调整当前候选方案的局部算子或适用条件 | 核对锚点论文公式/代码兼容性后更新局部设计 | 更新局部 |
   | **`Pivot`（明确换道）** | 前提被反证推翻，或你明确拍板换路线 | **先把旧方案及否决证据归档到废案区**，再正式更新主线 | **是** |

4. **上下文卫生隔离协议（回应基石问题 7、12）**：
   - **脏活全丢一次性子智能体（Subagent-First）**：广搜、四视角深搜、批量读论文和独立盲审严禁在主窗跑。支持子智能体的宿主（Claude Code `Task`、Antigravity `invoke_subagent(TypeName="self")`）直接派发一次性隔离窗口，结果落盘后子智能体立刻废弃；单线程宿主则单步落盘后立刻 `/compact` 清窗；
   - **主窗查原文只用 JIT 行号切片**：先看几十行的 `index.md` 找坐标，再用文件读取工具精准切 **40–120 行**原始 `.tex` 或代码，禁止无差别整文件加载；
   - **每阶段交接清窗**：每走完一个阶段把结论落盘到 `01`–`04` 文档后，直接 `/compact` 或开一个全新会话进入下一阶段。

为了和前文 AutoResearchClaw 在 **`Training-free improvement methods for AI agents`** 课题上的表现做直接对照，下面四个阶段全部结合 ResearchFlow 在同源课题 `workspaces/exp1_self_evolving_agents`（主题：*Safe & Reliable Self-Evolving AI Agents*，包含非参数在线记忆/策略手册与技能自进化）上的真实运行过程来拆解。

---

#### Stage 1：广搜与细分分支锁定（`idea-stage1-landscape`）

**做什么：** 不先盲写 `goal.md`，先判断输入属于哪种起点——如果你手里已经有 1–3 篇明确种子论文，走 **Fast-Track（种子直入模式）** 直接拉源码核对边界写 `01_scope.md` 跳过广搜；如果只给了一个宽泛大方向，就派一次性 `Survey Subagent` 摸清该领域的真实分类树（Taxonomy）和算力门槛，和你交互收敛后只锁定**研究范围与 1–3 篇种子论文**，落盘 `01_scope.md`（回应基石问题 1、2、3、9）。

> **本阶段红线**：在锁定 `01_scope.md` 前，**严禁提具体新算法、严禁钦定评测数据集、严禁预估涨点指标**。

##### 1. 怎么搜的综述？是程序还是提示词？（原版提示词展示）

**完全不是 Python 写死的检索管线，而是靠 `SKILL.md` 提示词驱使宿主派生 `Survey Subagent` 自主调 Web Search。** `skills/idea-stage1-landscape/SKILL.md` 里的原版指令如下：

> ```markdown
> ### Step 1：派发 `Survey Subagent` 执行“综述优先 + 近期补漏”调研
> 不要在主对话窗口连续刷十几次原始网页搜索。优先派生具备联网与文件写入能力的子智能体，向其下达明确指令：
>
> 1. 优先搜寻高密度二手地图（Survey / Taxonomy / Awesome 聚合源）
>    - 检索该方向近 2–3 年的高质量综述论文（`Survey`, `Review`, `Taxonomy`, `Benchmark`）、顶会 Tutorial 以及 GitHub 高星 `Awesome-<Topic>` 仓库。
>    - 若找到高度契合的近期 arXiv 综述论文，优先调用：
>      `python scripts/fetch_paper.py --arxiv <survey_arxiv_id> --workspace workspaces/<project> --slug survey_<short> --role Foundational`
>      通过生成的 `index.md` 直接阅读其分类框架章节与对比总表。
> 2. 补齐最近 6–12 个月的新动向
>    - 综述发表存在时间滞后。额外用宿主 Web Search 检索最近一年（顶会 ICLR / NeurIPS / ICML / CVPR / ACL 及 arXiv / OpenReview）该方向热度最高的新分支或争议问题。
> 3. 保存检索记录与草稿
>    - 将检索词、参考的综述/聚合源及初步梳理写入 `workspaces/<project>/search_logs/stage1_landscape_raw.md` 返回给主 Agent。
> ```

- **如果这个方向太新、还没有像样的综述怎么办？**
  1. 提示词里把 `Survey` 和 **`Benchmark` 论文、顶会 Tutorial、GitHub `Awesome-*` 仓库**并列作了平替入口——很多还没出综述的新方向，往往已经有 `Awesome-*` 仓库（README 自己就是人工整理好的分类树）或大 Benchmark 论文（主对比表已经把流派分好了）；
  2. 如果连这些也没有，Step 1.2 的近一年顶会/arXiv 检索会先捞出 3–5 篇代表作，读它们的 `Related Work`（本质是微型综述）就能拼出初步轮廓，或者直接拿这 1–3 篇转成 **Fast-Track** 把全面摸底交给 Stage 2 的引文网扩散；
  3. *(坦白说，目前 `SKILL.md` 没把“完全无综述时强制抓 3–5 篇代表作读 `Related Work`”写成硬性 `else` 规则，靠宿主模型临场应变，后续可以补严。)*

##### 2. 怎么补齐综述的时间滞后？（真实动态检索示例）

一篇综述往往在挂出前两三个月就截稿了，只看综述很容易把前人已经做烂的老问题当新空白。所谓“让子智能体自己拟多组 Web Query 补搜近 6–12 个月”，是指子智能体先看综述摸清领域拆成哪几条支线，再**自己动态编多条搜索词**调宿主网页搜索去追综述截稿后的新动向。

在 `exp1_self_evolving_agents` 里，核心综述 `arXiv:2507.21046` 在 2025 年 7 月截稿，完全没有 2026 年爆发的“自进化翻车”研究。子智能体拆出 4 条支线后，自己动态跑了 **13 条 Web Query**（节选真实记录）：

> ```text
> # 先找综述和 GitHub 聚合源
> 1. "self-evolving agents" OR "self-evolving LLM" survey taxonomy arxiv 2025 2026
> 3. "Awesome-Self-Evolving-Agents" OR "Awesome-Self-Improving" github
> # 按综述拆出的支线，逐条补搜近一年新分支与翻车争议
> 6. "TextGrad" OR "MIPROv2" OR "OptoPrime" OR "GEPA" prompt workflow optimization overfitting validation stability arxiv 2024 2025 2026
> 8. "Dynamic Cheatsheet" OR "Agent Workflow Memory" OR "ExpeL" OR "SkillWeaver" OR "Agentic Context Engineering" memory pollution drift arxiv 2024 2025 2026
> 9. "Misevolution" OR "Alignment Tipping" OR "judge hacking" OR "verifier" "self-evolving" OR "self-improving" agents arxiv 2025 2026
> ```

正是这一波补搜直接捞出了综述里完全没有的 `OEP (2605.18930)`、`SkillMisevo (2608.12851)`、`Fragility (2608.18066)`，让系统在 Stage 1 就看清了 2026 年最新的核心矛盾。

##### 3. 怎么读综述？（注意：程序并不是把整篇论文转成 `.md`！）

这里有一个非常关键的工程细节：**`fetch_paper.py` 并没有把整篇论文转成 Markdown！**（硬转 `.md` 极容易丢公式、丢跨列合并表格和脚注。）
- 它把原始 arXiv `.tex` 源码**一字不改**解包进 `papers/<slug>/source/`；
- 生成的 **`index.md` 只是一个几十行的“目录 + 行号坐标表”**。

比如 `exp1` 抓到的核心综述 `survey_gao2025_evolving`（`arXiv:2507.21046`），自动生成的 `index.md` 全文一共才 **89 行**：

> ```markdown
> ## 2. Section & Appendix Line Index (Use Line Ranges for JIT Reading)
> - **Introduction** — `source/sections/intro.tex:L1-L66`
> - **Definitions and Foundations** — `source/sections/foundation.tex:L1-L4`
> - **What to Evolve?** — `source/sections/what_to_evolve.tex:L2-L46`
>   - **Models** — `source/sections/what_to_evolve.tex:L47-L80`
>   - **Context** — `source/sections/what_to_evolve.tex:L81-L84`
>     - **Memory Evolution** — `source/sections/what_to_evolve.tex:L85-L96`
>     - **Prompt Optimization** — `source/sections/what_to_evolve.tex:L97-L104`
>   - **Tools** — `source/sections/what_to_evolve.tex:L105-L124`
>   - **Architecture** — `source/sections/what_to_evolve.tex:L125-L131`
> ...
> ## 3. Experimental & Summary Tables
> - `source/tables/what_to_evolve_table.tex:L1-L67` (`tab:what_to_evolve`): Representative self-evolving agent methods...
> - `source/sections/evaluation.tex:L249-L295` (`tab:benchmarks`): Representative Benchmarks...
> ```

- **光扫一眼这 89 行目录，领域分类树就已经全露出来了**，根本不需要通读几十页 PDF！接着子智能体直接对着坐标切片读原始 `.tex`（例如 `exp1` 实际只切读了 `foundation.tex:L1-L104`、`what_to_evolve_table.tex:L1-L67`、`evaluation.tex:L245-L345` 和 `future_direction.tex:L52-L126`）；
- **如果综述没有叫 Taxonomy 的章节或对比总表怎么办？** 多级章节标题本身就是分类树，没有大表就切读 `Introduction`（引言末尾通常会交代分类逻辑）和 `Future Directions / Open Challenges`；如果这篇综述在 arXiv 上只有 PDF 没有 `.tex`，安装可选依赖 `pymupdf` 后脚本会提取分页文本并索引标题行号，或者宿主直接分页读 `paper.pdf`。

##### 4. 阶段产物 `01_scope.md` 示例（直接对比 Claw 的 `goal.md`）

> **01 Research Scope — 在线记忆与技能自进化智能体的晋升可靠性与安全控制（真实节选，全文仅 80 行）**
>
> - **算力红线**：仅限开源模型 API 或单卡 $\le 24\text{GB}$ VRAM，严禁多节点在线 RL 或百代全量 SWE-bench 容器演化。
> - **1. 核心概念铺垫**：先用准确定义铺垫自进化智能体五元组（权重 / 提示词 / 工作流代码 / 技能库 / 持久记忆），并划清三组边界——单回合自适应 vs. 跨任务持久化自进化、**存储权限 vs. 激活晋升权限**、内生失真与任务顺序脆弱性。
> - **2. 客观方法分类树与算力门槛**：
>   - **流派 I（提示词/规则自优化）**：`OPRO/DSPy → TextGrad/SPO → GEPA/TRUCE`｜算力低，但静态提示已饱和且多智能体归因被 ICML'26 `TRUCE` 卡位；
>   - **流派 II（工作流与代码框架演化）**：`ADAS/AFlow → MaAS/DGM → SEVerA/HarnessSafe`｜全量 SWE-bench 演化容器与 Token 成本过高；
>   - **流派 III（推理期持久记忆、策略手册与技能演化）**：`ExpeL/AWM → Dynamic Cheatsheet/ACE → OEP/SkillMisevo/Fragility`｜**单卡/API 完美适配**，且 2026 年中后期多篇独立实证暴露出随机乱序掉点 `-4.5%`、局部正确但不可迁移的干净经验引发 `50%–71%` 失败等清晰缺口；
>   - **流派 IV（参数级自博弈与多轮 RL）**：`STaR/SPIN → RAGEN/Absolute Zero/R-Zero`｜需 $8\times$–$64\times$ 80GB GPU，**超出算力直接排除**。
> - **3. 选定的细分线路（只锁问题域，绝不预设新算法）**：锁定流派 III $\times$ 跨回合状态晋升可靠性与安全控制；确定 **3 篇初始种子论文**：`ACE` (`2510.04618`)、`Fragility` (`2608.18066`)、`OEP` (`2605.18930`)。
> - **4. 明确排除的分支**：多节点 RL、百代全量 SWE-bench 容器演化、需人工写 Dafny 形式化规约路线、单回合 `Self-Refine`。

##### 5. Stage 1 的上下文去哪了？保留到什么时候？

| 上下文窗口 | 里面装了什么、重不重？ | 保留到什么时候？ |
| :--- | :--- | :--- |
| **`Survey Subagent`**（一次性脏活沙盒） | **较重**：10 几次 Web 搜索返回的网页片段 + Awesome 仓库 + 按行号切出来的综述 `.tex` 片段。 | 整理落盘 `search_logs/stage1_landscape_raw.md`（~260 行）并汇报完**立刻废弃**，原始搜索噪音零进主窗。 |
| **主 Agent 窗口**（和你讨论定方向的窗口） | **极轻**：只看 `AGENTS.md`（86 行）+ `stage1 SKILL.md`（59 行）+ 整理干净的 `stage1_landscape_raw.md`。 | **写完 80 行的 `01_scope.md` 那一刻就结束！** 协议建议直接 `/compact` 或**新开一个干净会话**进 Stage 2，新窗口连 `stage1_landscape_raw.md` 都不再加载。 |

---

#### Stage 2：四视角深搜、源码审计与论文地图（`idea-stage2-literature-map`）

**做什么：** 承接 `01_scope.md`，用 **“四视角深搜（`cite_graph.py` 确定性程序 + 子智能体多轮补搜）→ 临界淘汰表 10 秒防误杀 → 角色分层与 `fetch_paper.py` 无损抓源码/克隆代码 → 并行隔离 `L0–L3` 精读与代码审计 → 主 Agent 汇总生成 `02_paper_map.md`”** 五步，建起一张事实与主张彻底分家的文献地图（回应基石问题 4、5、6、7、10）。

##### 1. 怎么搜？程序和提示词分别管什么？

Stage 2 派发独立的 `Deep Search Subagent`，按 `skills/idea-stage2-literature-map/SKILL.md` 强制覆盖**四个正交视角**（彻底打破单一引文圈回音室）：

| 深搜视角 | 谁控制 / 用什么工具 | 具体怎么检索 |
| :--- | :--- | :--- |
| **1. 纵向演化**（`A → B → C`） | **Python 脚本 `cite_graph.py` 主力** + 宿主 Web/arXiv 补漏 | 对 `01_scope.md` 里的种子论文跑 `cite_graph.py --direction both --limit 50`（实战中发现重要节点还会继续追跑二跳）；API 没收录的最新预印本用 Web Search / arXiv API 补齐。 |
| **2. 横向路线**（同问题异流派） | **宿主 Agent 自主拟词** + Web / arXiv | 找同一任务设定下用其他技术流派的 2–4 篇高水平工作，看清本路线在全局坐标系里的位置。 |
| **3. 相邻机制**（跨领域同构数学） | **宿主 Agent 抽象换词** + Web / arXiv | 剥离当前业务包装词，提炼底层数学/优化机制词去搜相邻子领域（如 3DGS 剪枝去搜 `WoodFisher / CHITA`，早停去搜 `conformal risk control / optimal stopping`）。 |
| **4. 反证与失效（必做）** | **半固定触发词 + Agent 组合检索** + Web / arXiv / OpenReview | 强制组合 `rethinking`、`revisiting`、`limitations`、`failure`、`instability`、`reproduction`、`when does ... fail`，专门捞负面复现、伪增益揭露和失效边界研究。 |

##### 2. 确定性脚本 #1：`scripts/cite_graph.py`（660 行，纯标准库）怎么拉引文网？

相比 AutoResearchClaw Stage 4 只按 `(citation_count, year)` 全局降序导致近半年 0 引用新作被老论文全挤掉，`cite_graph.py` 做了 4 个很实用的确定性设计：

1. **双源容错 + 显式诊断（绝不编假数据）**：先查 **Semantic Scholar**（遇 `HTTP 429/5xx` 自动退避重试 2 次）；只要 S2 限流、报错或返回边数不足 `limit // 2`，自动切到 **OpenAlex** 补全（并从倒排索引还原摘要），同时把报错原样写进 `Provider Diagnostics`。如果本机网络把两个 API 全拦了（如 `exp1` 遇 `WinError 10013`），子智能体必须诚实记录、绝不伪造引文数，改由 Web Search + arXiv 官方页兜底；
2. **双向抓取 + 双桶均衡（核心防漏）**：后向查 `references` 找起点 `A`；前向查 `citations` 时，OpenAlex 显式拆成 **`publication_year:desc`** 和 **`cited_by_count:desc`** 两路各抓一半，合并后再按一半名额保**高引里程碑 `B`**、一半名额保**最新 0 引用前沿 `C`**；
3. **支持动态“二跳”追查**：程序只给工具，追几跳由子智能体看结果动态决定（比如在推理早停课题 `exp4` 里，子智能体一路顺藤摸瓜跑了 **23 次** `cite_graph.py`，初筛 320 多篇文献）；
4. **跨源三级去重 + 历史回测时间围栏 `--before-date`**：按 `arXiv ID → DOI → 归一化标题` 合并节点；开启 `--before-date YYYY-MM-DD` 后结合出版日和 `YYMM` arXiv 编号双保险硬截断未来论文。

- **真实运行产物片段（取自 `workspaces/exp4_reasoning_stopping/search_logs/cite_deer_2504.md`）：**

> ```markdown
> # Citation Graph — Dynamic Early Exit in Reasoning Models (Seed: 2504.15895, cites=306)
> - **Retrieved**: 50 references, 49 citing papers
> - **Provider Diagnostics**: Semantic Scholar unavailable: HTTP 429 ...
>
> ## Forward Citations
> 1.  **[2026]** Deep Think with Confidence (`arXiv:2508.15260`, ICLR, cites=279)     # 高引里程碑 B
> 13. **[2026]** Conformal Thinking (`arXiv:2602.03814`, ICML, cites=16)
> 33. **[2026]** Settle: Learning When to Stop Reasoning (`arXiv:2609.38997`, cites=0) # 当月 0 引用前沿 C
> 34. **[2026]** DyCon: Dynamic Reasoning Control (`arXiv:2606.07108`, ICML, cites=0)
> ```

##### 3. 搜回几百篇怎么筛？怎么防止漏筛和误杀？

没有 Claw 那种“算关键词重合度 + 800 字摘要截断 + 10 万字符硬截断”的粗暴脚本，而是走两道人工可见的关卡：

1. **`L0` 语义初筛 + 临界淘汰审计表（10 秒防误杀）**：`Deep Search Subagent` 扫标题、摘要、发表场所并核验候选代码的真实性，筛出 **15–25 篇**，同时按 `templates/search_audit.md` 写出 `search_logs/stage2_search_audit.md`，里面**必须附一张 `临界淘汰审计表（Borderline Excluded Top 5–10）`**，列出排在及格线边缘被踢掉的 5–10 篇及一句话理由。你花 10 秒扫一眼，觉得哪篇其实关键（例如 `exp1` 里当场捞回了 `admem2026`），一句话就能捞回来。
2. **四类角色分层与初始阅读等级（不锁死，后续随时动态升档）**：
   - **`Direct Baseline`（严控 1–3 篇，初始 `L3` 或 `L2`）**：必须同时满足 4 条硬标准——方法扎实、**有真实官方开源代码**（实战里甚至会查仓库文件与 commit 防空壳）、有认可度、较新；
   - **`Counter-Evidence`（反证论文）& 关键 `Recent Frontier`（5–10 篇，初始 `L2` 或 `L1`）**；
   - **`Foundational / Survey`（3–5 篇，初始 `L1`）**；
   - **`Cross-Domain`（默认 0 篇，按需加）**。

##### 4. 确定性脚本 #2：`scripts/fetch_paper.py`（577 行）+ 并行 `L0–L3` 精读与代码审计

名单定好后，先用 `scripts/fetch_paper.py` 批量落盘（内置 SSRF 与路径穿越防护、原始 `.tex` 一字不改存 `source/`、递归解析 `\input` 树生成含宏定义/章节/表格/定理行号的 `index.md`、给 `Direct Baseline` 浅克隆官方仓库到 `repo/` 并用 `git rev-parse HEAD` 锁死 `commit SHA`）。

接着**严禁主 Agent 亲自通读十几篇长文**——按**单篇（`L2/L3`）或同组 2–3 篇（`L1`）**派发多个并行的 `Paper Reader Subagent`，在各自独立窗口里先看 `index.md`、再按等级切读原始 `.tex` 和 `repo/` 源码，按 `templates/paper_note.md` 写出证据四分法档案 `papers/<slug>/notes.md`：
- **`L1`（机制阅读）**：读引言核心段 + 方法主干 + 主实验表（含 caption/脚注）；
- **`L2`（全文精读）**：加读定理推导、消融实验和 Appendix 超参/特殊设置；
- **`L3`（代码审计）**：对照 `repo/` 代码树逐行核对代码和论文公式是不是两张皮、有没有正文没写的工程 trick 或评测泄漏。

- **真实 `L3` 档案威力示例（`papers/ace2026_playbook/notes.md` 核心发现，直接对标 Claw Stage 6 的 6 行摘要卡）：**

> 光看 `ACE (ICLR 2026)` 的摘要和正文，你会以为它是一套完善的 `Generator-Reflector-Curator` 增量更新 + 元数据过滤 + 长度剪枝系统；但 `Paper Reader Subagent` 升到 `L3` 直接翻了官方双仓源码后，一针见血抓出了 **4 个决定下游科研切入点的铁证**：
> 1. **代码级纯 `ADD`，删除/修改全是空壳 `TODO`**：`repo/playbook_utils.py:L100-L143` 和 `repo_appworld/.../playbook.py:L104-L152` 里，`UPDATE / MERGE / DELETE` 全是注释掉的 `TODO`；`helpful/harmful` 计数从不触发过滤，在 AppWorld 仓里甚至被彻底删掉了；
> 2. **无监督模式藏着隐式真值泄漏**：`repo/ace/ace.py:L477, L499-L558` 在 `--no_ground_truth` 模式下依然调用 `answer_is_correct(final_answer, target)` 拿真值判对错并喂给 Reflector；而在真正无真值的金融 FiNER 在线流里，`ACE` 跌到 `67.3%`（比不加记忆的基线 `70.7%` 还低 `-3.4%`）；
> 3. **主表离线预热混杂 + 测试输入翻倍**：Table 1 的 AppWorld 在线 `59.5%` 混入了离线预热（纯在线实际 `56.1%`），且因无检索每步全表塞入，测试总输入 Token 暴涨 **`+117.4%`**；
> 4. **演化手册实测充斥重复和自相矛盾规则**：直接检查仓库附带的产物文件 `appworld_offline_trained_no_gt_playbook.txt:L47-L53`，发现 4 倍逐字重复条目以及前后紧挨着互相打架的硬规则（一条写“永远用笔记创建日期”，下一条写“永远用真实交易日期而非笔记创建日期”）。

最后，主 Agent **不碰任何一篇原始 `.tex` 或代码**，只通读这 15–25 份精炼的 `notes.md`，汇总生成 **`02_paper_map.md`**（在 `exp1` 里覆盖 26 篇文献，包含 `A → B → C` 演进故事、分层总表、机制与混杂对比矩阵、六大已确证反证、条件差异 vs 正面冲突辨析，以及**近期论文主实验 Benchmark / 指标 / 常规 Baseline 共识统计**）。

##### 5. Stage 2 的上下文怎么做到读 26 篇论文也不爆的？

| 上下文层级 | 里面装了什么、重不重？ | 保留到什么时候？ |
| :--- | :--- | :--- |
| **① `Deep Search Subagent`**（1 个一次性检索窗） | **很重**：十几到二十几份 `cite_*.md`（几百篇标题摘要）+ 多轮 Web/arXiv 搜索 + 仓库核验。 | 写完 ~80 行的 `stage2_search_audit.md` 汇报完**立刻废弃**，原始检索垃圾零进主窗。 |
| **② `Paper Reader Subagents`**（多个并行精读窗） | **各自中等、互不干扰**：每个子智能体只装 1 篇 `L2/L3`（或 2–3 篇 `L1`）的 `index.md` + 切片 `.tex` + 对应 `repo/` 核心文件。 | 写完那篇的 `papers/<slug>/notes.md` **立刻废弃**，原文与源码留在磁盘。 |
| **③ 主 Agent 窗口**（汇总对齐地图） | **轻到中**：只读 `01_scope.md` + `stage2_search_audit.md` + 汇总时读一遍各篇 `notes.md` 写出 `02_paper_map.md`（~150 行）。 | **`02_paper_map.md` 对齐落盘后立刻 `/compact` 或开全新窗口进 Stage 3！** |

---

#### Stage 3：锚点精读与受约束 Idea 推演（`idea-stage3-ideation`）

**做什么：** 彻底放弃 AutoResearchClaw Stage 8 的“三角色 Cosplay 辩论 / Best-of-N 锦标赛”。在清零后的干净窗口里，你和主 Agent 轻装挂载核心地图，沿着三类自然科研透镜开展受约束推演；讨论到具体公式或代码时靠 **JIT 40–120 行原片核验 + 动态升档**防脑补，靠 **四态控制（`Explore / Challenge / Refine / Pivot`）**防跑偏与防护短，阶段性落盘 `03_idea_discussion.md`（回应基石问题 7、8、11、12）。

##### 1. 开局怎么挂载上下文？怎么引导思考？（原版提示词精要）

`skills/idea-stage3-ideation/SKILL.md` 对启动和思考方向立了很清晰的规矩：

> ```markdown
> ## 一、启动准备（轻量上下文挂载）
> 会话开始时，主 Agent 仅读取：
> 1. `01_scope.md`   2. `02_paper_map.md`   3. `03_idea_discussion.md`（若续聊）
> 4. 仅 1–3 篇 `Direct Baseline` 的 `notes.md` 与 `index.md`
> 严禁预加载任何 `source/*.tex` 全文或 `repo/` 大代码文件。
>
> ## 二、三类受约束构思引导透镜（引导推理，非机械表单）
> 1. 演化末端破局与混杂剥离（默认主视角）：顺着 A → B → C 盯住最新前沿 C 没解决的失效边界，以及 `[作者声称]` 与 `[实验实证]` 之间的断层；
> 2. 直接基线代码级手术：对照 Direct Baseline 的真实公式与代码，通过增、删（化繁为简）、改关键环节消除冗余假设或实现缺陷；
> 3. 跨子领域同构机制迁移（仅按需或用户提出时启用）：必须先回答“为什么不能直接生搬硬套？结合本任务必须解决什么特有适配难点？”，拒绝 A + B 硬缝合。
> ```

##### 2. 讨论中怎么防 Agent 凭二手笔记瞎编公式/代码？

靠两条非常务实的机制：
- **JIT（Just-In-Time）行号精准加载**：平时聊思路只看地图和笔记；只要一触及“改第几个公式”、“某条定理前提满不满足”、“基线代码到底怎么写的”，主 Agent 立刻去查 `index.md`（顺手查 `macros.tex` 符号表），只切 **40–120 行原始 `.tex` 或 `.py`** 进来核实。如果需要同时横向对比 3 个以上代码仓，另派一个一次性子智能体输出带行号的对比文件，不撑爆主窗；
- **阅读深度动态升档（Dynamic Upgrade）**：Stage 2 定的 `L1` 等级不是死刑。聊着聊着如果发现某篇原本只粗读过的论文、或者突然新搜到的贴身预印本变成了关键支点/撞车威胁，当场跑 `fetch_paper.py` + 派子智能体把它临时升档到 `L2/L3`（例如 `exp1` 推演和复盘中就现场动态补抓升档了 `Anchor`、`SkillCommit`、`Skill++`、`Experience Rot` 4 篇 2026.08–11 贴身预印本）。

##### 3. 阶段产物 `03_idea_discussion.md` 长什么样？

遵守“轻对话、重节点”，只在形成初步候选方案、否决重要废案、聊满 15–20 轮准备清窗或准备送审前落盘。这份文档最核心的设计是把**“真凭实据”和“还没验证的猜想”物理分栏**，外加专门的**废案归档**（防止换窗后失忆绕回死胡同）：

> **03 Idea Discussion 骨架示例（取自 `exp1` 最终收敛版 `SCPA-v2` 摘要）：**
> 1. **当前研究问题**：在严格零真值验证器、不可重置环境、开放式代码/JSON 动作、任务乱序且中途可能静默漂移的单遍在线流里，如何在低 Token 税率（$\le 15\%$，单卡 $\le 24\text{GB}$ / API）下解决乱序崩溃、干净非可迁移经验劫持与静默经验腐败？
> 2. **已验证事实（每条必附 `source/` 或 `repo/` 行号）**：6 条逐行核实过的基线代码病灶、反证数据、最近邻边界和统计定理前提；
> 3. **当前工作假设（主动挂出风险，专供 `Challenge` 和盲审轰炸）**：显式列出 3 条尚未实验证实的前提（如“贪婪单步契约回放能区分有害劫持和合法重构——*风险：云端 FP8 API 非确定性抖动*”、“本地小 NLI 模型能处理否定词——*风险：长观测截断*”、“稀疏写后回读能抓静默漂移——*边界：纯盲写无读取接口的服务不可观测*”）；
> 4. **当前候选 Idea**：先立**防过度包装边界声明**（明确哪些表示/局部回放归功于前人，我方真正原创的是哪段闭环），再给出相对 `ACE` / `ReasoningBank` 的三模块精确改动规格（轻量本地 NLI 双边门控 + 纯基座干净见证池上的单步契约回放认证 + 稀疏写后回读与无连坐在线漂移吊销）；
> 5. **已排除的废案归档**：记录被毙掉的 3 个方案及原因（`FGSE` 探针变体因 Token 税太高排除；纯在线随机掩码因收敛太慢排除；**首轮盲审毙掉的初版 `SCPA-v1` 4 处数学漏洞**）；
> 6. **重议止损条件（Reopen Triggers）**：提前写死——如果下游实验发现 `ACE + Dense Top-3` 简单基线已能追平乱序流和漂移流，必须坦诚收缩方法复杂度。

##### 4. Stage 3 的上下文怎么控？保留到什么时候？

| 讨论节点 | 主窗口状态 | 清理 / 交接动作 |
| :--- | :--- | :--- |
| **启动时** | **极轻**：只装 `01_scope.md`、`02_paper_map.md` 和 1–3 篇基线的 `notes.md` + `index.md`。 | 其余 20 篇笔记和全部原始源码静躺磁盘。 |
| **多轮推演中途** | 查原文靠 **JIT 40–120 行切片**；临时升档或跨 3 仓比对扔给一次性子智能体。 | 聊满 **15–20 轮**上下文变重时，把最新进展同步到 `03_idea_discussion.md` 后直接 `/compact` 或开新窗续聊（废案归档防失忆）。 |
| **收敛进 Stage 4** | 主窗口已积累大量磨合讨论（天然有确认偏误）。 | **主窗聊天记录严禁传给下一阶段的独立审稿人**，进入物理隔离盲审。 |

---

#### Stage 4：历史隔离盲审反证与主实验交接（`idea-stage4-review-handoff`）

**做什么：** 解决主 Agent 陪你磨方案磨久了必然护短的确认偏误问题。本阶段**不做虚头巴脑的“7.5/10 算命打分”**，而是拉起一个**零历史包袱的全新 `Critical Reviewer Subagent`** 独立查重、抽查源码、验算证明并给出真阻断裁决；通过后，把 `02_paper_map.md` 的主实验共识与锁定 `commit` 的代码改动坐标打包导出为 **`04_handoff.md`**，平滑移交下一大阶段（实验设计）。

##### 1. “历史隔离”怎么实现？独立审稿人必须查哪五问？（原版提示词精要）

隔离靠的是**子智能体天然全新上下文实现的物理隔离**（见 `skills/idea-stage4-review-handoff/SKILL.md`）：

> ```markdown
> ### 信息隔离要求（防确认偏误）
> - 只允许提供给 Reviewer 的材料：
>   1. `01_scope.md` 的算力边界与时间截断约束；
>   2. `03_idea_discussion.md` 中“研究问题 / 已验证事实 / 工作假设 / 候选 Idea”前四个客观段落；
>   3. `papers/<slug>/` 下的 `notes.md`、`index.md`、`source/`、`repo/` 路径。
> - 严禁传入：主对话里双方的妥协过程、说服话术、主观偏好（以及多轮审查时的上一轮审查报告）。
>
> ### 必须独立回答的五项核查任务（输出 `search_logs/critical_review.md`）
> 1. 撞车与最近邻核查（Scoop Check）：剥掉自创包装名词，拆成多组底层同义术语独立搜近 6–12 个月 arXiv / OpenReview 与 `cite_graph.py`，查是否已有实质相同工作；
> 2. 核心前提真伪核查（Premise Audit）：亲自抽查 Direct Baseline 原始 `source/` 和 `repo/`，确认声称的“前人缺陷”是真的还是误读；
> 3. 平庸替代解释（Simpler Alternative Explanation）：如果指标涨了，审稿人最容易提什么更平庸的解释（如隐式降学习率、额外参数/Token 预算、过滤了粗糙自评）？实验必须锁死什么对照？
> 4. 实验可证伪性（Falsifiability）：在算力边界内，实验能否真正证伪核心假设？
> 5. 潜在翻车点预判（Failure Mode）：真实跑起来最可能死在哪一步？
>
> ### 审查定性结论（真阻断，不像 Claw 建议 abort 还放行 DONE）
> - `PASS`（放行导出交接包） / `NEEDS_EVIDENCE`（回 Stage 3 补查证据） / `FATAL_FLAW`（打回 Stage 3 重构）
> ```

##### 2. 实战里这个盲审到底有多狠？（`exp1` 两轮真实闭环）

在 `exp1_self_evolving_agents` 的真实运行中，这一关真成了“救命闸门”——没有敷衍夸两句放行，而是直接把初版方案拍死了重做：
- **Round 1 盲审（初版 `SCPA-v1`）→ 裁决：`FATAL_FLAW`**：
  - 独立 Reviewer 抽查基线代码确认属实、确认无整套撞车，但一举揪出 **5 处致命漏洞**：① 统计检验公式在小样本第 2 次异常时算出 `-93.5` 负值直接破产；② 风险控制原假设方向相对 `LTT` 写反了；③ 故障归因公式会把同局激活的无辜好规则连坐误杀；④ 固定窗口硬清零导致后期对 50% 致败规则彻底失明；⑤ 双编码器对否定词失明，且独立检索捞出 4 篇 Stage 2 漏掉的 2026.08–11 贴身预印本（`Anchor`、`SkillCommit`、`Skill++`、`Experience Rot`）。
- **退回 Stage 3 补抓 4 篇文献并重构为 `SCPA-v2` 后，重开 Round 2 全新盲审（同样彻底屏蔽 Round 1 报告）→ 裁决：`PASS`**：
  - 独立拆词查重至 2026 年 11 月底确认零撞车（还顺手再捞出 1 篇需要引用的相关工作 `arXiv:2603.07670`）；
  - 直接写 Python 跑全排列动态规划和 20,000 次蒙特卡洛仿真验算数学界，又抓出 **4 处极细的边界坑**（防止边界出现 `0 * inf = NaN`、修复大样本区间的功效悬崖、收紧有限样本风险的宣称边界、把多行代码的归因比对粒度细化到故障焦点防误杀良性编辑）；
  - 开出 5 条审稿人必问的平庸替代解释（例如“涨点是不是只是因为你砍掉了 `ACE` 全表拼接、只注 Top-3？”），全部锁进交接包的强制对照组，修完后才正式给 **`PASS`**。

##### 3. 交接包 `04_handoff.md` 交付什么？（解决基石问题 10）

审查通过后，主 Agent 综合 `02_paper_map.md`、`03_idea_discussion.md` 和 `critical_review.md` 导出 **`04_handoff.md`**，绝不让实验设计阶段重新拍脑袋编 Benchmark：

> **04 Idea-to-Experiment Handoff 核心四块内容（取自 `exp1` 真实交接包）：**
> 1. **研究问题与精确新颖性边界**：逐篇写清相对 2026 年 8–11 月全部近邻工作的精确区别；
> 2. **方法规格与锚点代码手术坐标**：明确写出主手术仓库路径、**锁定的 `commit SHA`**（如 `ace-agent/ace @ 82709de0`、`google-research/reasoning-bank @ ed806117`）以及待改动的具体文件与行号（先剥离 `repo/ace/ace.py:L477-L558` 真值泄漏，再替换 `playbook_utils.py:L96-L162` 纯 `ADD` 逻辑）；
> 3. **主实验（Main Table）文献共识设置**：直接继承 `02_paper_map.md` 近期顶会主表的共同标准——4 组单卡/API 可复现 Benchmarks（`AppWorld`、`ALFWorld`、`FiNER/Formula`、`OEP` & `Experience Rot`）、强制核算口径（$\ge 3$ 个随机任务顺序排列均值/方差 + 端到端 Token 税率），以及**对齐近期规模的 8 个 Baseline 阵容**（无记忆基线 + 经典基线 + 3 篇 `Direct Baseline` + 2026 最新防线/极简低税基线 + Iso-Token 对照）；
> 4. **移交实验设计阶段必控的 5 条风险清单**：把盲审揪出的平庸解释对照、阶梯消融、云端 API 确定性预检等打包移交（详细的消融矩阵、机制探针与图表规划留给下一大阶段“实验设计”展开）。

##### 4. Stage 4 的上下文怎么收尾？

| 上下文窗口 | 里面装了什么、重不重？ | 保留到什么时候？ |
| :--- | :--- | :--- |
| **`Critical Reviewer Subagent`**（独立盲审窗） | **较重**：多组跨术语查重搜索 + 抽查多个基线源码/代码 + Python 验算脚本输出。 | 写完 `search_logs/critical_review.md` 汇报完**立刻废弃**，过程噪音零进主窗。 |
| **主 Agent 窗口** | **轻**：只需读 `critical_review.md`（~50–180 行）和你复盘；通过后汇总写出 `04_handoff.md`（~100–130 行）。 | **`04_handoff.md` 导出落盘那一刻，整个 Phase I（Stage 1–4）的聊天上下文全部功成身退、彻底清零！** 下一大阶段只需开新窗读这一份 `04_handoff.md` 即可无缝接力。 |

---

以上是idea部分的v0.1版本开发内容解析，主要由gemini Neon撰写
(最说人话的gemini在写文档的时候还是很令人困惑，这部分是我在向他提问后迭代的一版，个人感觉应该算是稍微比较能理解了)

接下来是这个版本我自己和codex合作以及antigravity四个新会话的实验当中遇到的问题，以及做的系统改进。这里我会产出4篇auto的idea，领域分别是agent-self-evolving, continual-learning， llm-reasoning和3D生成方向。我对前两个领域比较熟悉，能基本判断idea的质量，后两个领域没接触过，主要让gpt评审。然后semi-auto一篇agent-self-evolving的论文。
总共五篇文章吧，我会开个新仓库公开中间产物以及最终论文，并且会在明年尝试投稿icml或者其他会议，相当于本系统的第一批论文实战。

---

#### v0.1 四方向实测复盘：GPT 评审、客观祛魅与真实根因

用 `ResearchFlow v0.1` 在 4 个无历史上下文的全新窗口跑完上述四个方向的无人值守实验后（其中 3 个方向专门加了 `--before-date` 严格历史时间截断做回测，屏蔽截断日之后的未来真值论文），我们把每个方向的最终方案交给了外部 GPT 做独立盲审，随后再回到各自工作空间对照 400+ 个原始文件、检索日志、`.bib` 和官方源码逐项做“不护短”的根因取证（原始 3,300+ 行评审与取证全纪录留存在 `ResearchFlow/review_ideaos_v1.md`）。

##### 1. 四组实测总览

| 实验方向与工作区 | 起点模式与时间截断 | v0.1 产出的最终候选 Idea | GPT 实验前评分 | 真实亮点（已核实） | 暴露出的核心硬伤（已取证坐实） |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **1. Agent 自进化**<br>(`exp1_self_evolving_agents`) | 方式 A（宽泛方向）<br>无截断（实时前沿） | **`SCPA-v2`**：基于正负作用域 NLI 门控、单步契约回放认证与 `e-CUSUM` 在线撤销的经验生命周期治理 | `7.2 / 10` | `L3` 源码审计抓实 `ACE` 纯 `ADD` 空壳 `TODO` 与无真值模式真值泄漏；核心思想“存储权/激活权/使用权分离”获认可 | 叠了 **7 个子模块**；零失败停时下赌博超鞅退化为 1 行超几何分布且功效更低；`20%` 稀疏回读耦合二值 `e-CUSUM` 产生 `-0.1726` 负漂移死锁；漏检 48h 新预印本 `ExpGuard` 及跳表漏读 `Library Drift` |
| **2. 持续学习 PEFT**<br>(`exp2_cl_lora`) | 方式 B（种子 `O-LoRA` + `InfLoRA`）<br>`--before-date 2026-10-01` | **`DeSS-LoRA v2`**：冻结正交输入基 $A_t$ + 输出矩阵 $B_t$ 柔性谱均衡 + 残余干扰控制 | `7.0 / 10`<br>*(复核调升)* | 严格屏蔽未来下，独立推演出次日（`10-01` 晚）发布的 `MuLoRA` 同构主干；`L3` 审计抓实 `InfLoRA` LLM 代码仓 5 处实现失真 | `cite_graph.py` 存在过滤前短路与两桶年份断层 Bug，丢掉 `InfLoRA` 310 篇施引并漏检 2025 顶会 `CLoRA`；已搜到的 `SPACE-LoRA` 与 `PRM` 停在 `L0` 未升档读附录定理/等范数对照表；漏搜 OpenReview Workshop（`DYRA`） |
| **3. 3DGS 剪枝**<br>(`exp3_3dgs_pruning`) | 方式 B（种子 `LightGaussian` + `PUP 3D-GS`）<br>`--before-date 2026-11-01` | **`LAPS + CPA`**：正则化 `PUP` + D-SSIM 结构加权 + 径向解屏蔽 + 曲率门控参数吸收 | `7.0 / 10` | 提前 23 天独立抓出后续真值 `LMnOP`（`11-23`）同款“互遮挡高斯单删无害、群删破洞”痛点；截止日前 8 篇核心威胁文献有 7 篇已入库 | 漏参跨流派逆算子论文 `3DGS-MCMC`（1 拆 $N$ 分裂恰是 $N$ 合 1 吸收的逆过程）；固定 $\Sigma$ 中心乘性合成在 $\sigma=0.6$ 双高斯重合时丢掉 `17.65%` 二维积分；二阶矩公式漏写根偏移外积项、全局 Top-$K$ 未强制保根；浓缩进讨论稿时将 `NanoGS` 稻草人化为“无门控” |
| **4. 推理大模型早停**<br>(`exp4_reasoning_stopping`) | 方式 B（种子 `TERMINATOR` + `CoDE-Stop`）<br>`--before-date 2026-10-01` | **`Gated ReCUSUM-Stop`**：去题干门控 + 多信号可重置 `CUSUM` + 双阈值 `Pareto-FST` + 前缀挽救 | `7.0 / 10` | 文献覆盖与反混杂意识扎实，提前定位了“可恢复回溯 vs. 不可恢复退化”的高价值核心问题 | 典型的“发现 4 个缺陷 $\to$ 拼 4 个模块 + 6 个手工权重”组合风险；$\beta_{\text{drop}}=\kappa_2=0.6$ 退化为首尾线性差；门控专挑 $>q_{90}$ 高波动步放行破坏了 `CUSUM` 负漂移，且高置信复读时上界在 $m=1$ 抢跑锁死下界；尾轮采纳审稿建议把异构数据集混合当成 `IID` 校准 |

##### 2. 客观祛魅：GPT 评审里“不能盲信”的 4 个防御性偏差

复盘时我们特意遵守一条原则——**既不替自己的系统护短，也不迷信外部 GPT 审稿人的每一个扣分项**。逐项核验后，发现 GPT 评审存在 4 个非常典型的防御性偏差：

1. **事后诸葛亮与“时间线移动球门”偏差（把回测命中当成了撞车扣分）**：
   在 `exp2`（截断 `< 2026-10-01`）和 `exp3`（截断 `< 2026-11-01`）中，GPT 口头承认截断线合理，打分时却把截断后十余小时发布的 `MuLoRA`（`2610.02283`）和截断后 23 天发布的封存真值 `LMnOP`（`2611.30102`）列为头号撞车威胁，直接把创新分压低。实际上在严格屏蔽未来信息的前提下独立推演出与次日/次月顶会工作高度同构的核心骨架与痛点，**证明的恰恰是系统对前沿演化趋势的预判力，而不是原创性差**（当然，若面向今天真实投稿，确实需要解除截断线重新规避这些已发工作）。【这个实际上就是怎么说呢，类似eval和test的区别吧，在我们测试这个产生idea能力的时候会设定文献搜集截止时间，然后看一下本系统是否能产生截止时间到现在的"撞车文章"，eval的时候撞车越多越好，说明insight准(也不能这么说其实，说不定撞车的也是auto论文，但是目前本领域Bench确实是这样做的,指AI-Researcher的Benchmark)，但是test的时候肯定是把截止时间设为目前，然后严格不允许有撞车文章的，包括有威胁的一些insight】
2. **“原子还原论”式的新颖性虚无主义（典型 Reviewer #2 套路）**：
   GPT 习惯把任何方法拆回最底层数学名词后逐个判“已有先驱”（如 `CUSUM` 早已有之 + `Pareto Testing` 是已有框架 + `PUP` 加阻尼是常规稳定化 $\implies$ 理论贡献 `5.5/10`）。按这种标准，大量顶会实证与机制类工作都会被拆成“旧工具应用”——而在真实机器学习顶会中，抓出前人在特定设定下的结构性失效（如前人校准删失 `55.6%` 错题、`InfLoRA` LLM 官方代码仓 5 处实现失真）并给出干净闭环，本身就是扎实的科学贡献。【这也是经典问题了，经常让gpt查重什么都能查重点东西。说白了科研无非这么多底层的改动吧，你非得说a和b用了同一种数学思路就是本质一样那肯定也不妥当】
3. **对自身“替代方案”的双标免审与多智能体官僚建议**：
   GPT 在 `exp4` 末尾建议改去直接预测继续推理的边际价值 $V(s_t)=\mathbb{E}[C_{\text{continue}}-C_{\text{stop}}\mid s_t]$，但未经过它自己同等严苛的查重——工作区早已精读入库的 `os_pruner_2607`（`2607.11089`）已经给出了完全相同的贝尔曼继续价值形式化，且 `problem_not_path_2609`（`2609.03436`）实证直接回归 $C_{\text{continue}}$ 会严重退化为拟合“题目固有难度”。同样，GPT 在 `exp2` 建议把 Stage 4 拆成 **6 个独立审稿子智能体**（`Novelty / Theory / Mechanism / Engineering / Experiment / Final`），纯属“多智能体官僚主义”——真按它拆成 6 个审稿人，只会制造更多边缘挑刺，把主 Agent 逼得叠出更多补丁模块。
4. **实验前评审的“7.0 分安全区”惯性**：
   四个跨度极大的领域，GPT 给分高度锁死在 `7.0–7.2`，结论清一色是“先做小规模机制验证，不要直接铺开完整实验”。这是因为任何核心经验假设在没跑真实代码前都不可能在纸面上被证实；把“尚未跑实验”算成 Idea 阶段的扣分项，本质上是混淆了**立项构思（Ideation）**与**先导验证（Pilot Validation）**的阶段边界。【这个地方我简单说下，我把小规模机制验证放到下一个阶段了，也就是实验设计和实验执行中。这个地方涉及到一个trade-off，放到idea阶段演化肯定是更加完整，但是我更想做的是把实验和idea阶段完全解耦，反正解耦之后该回退也能回退，我们这个工具各个阶段没有太大的分界线。】

##### 3. 剥掉偏见后，真正 100% 实锤的 5 类系统级硬伤与根因

去掉上述防御偏见后，GPT 在**数学退化检验、跨模块概率耦合、防拼盘化**上的批评几乎刀刀见血。结合本地检索日志和代码源码取证，问题收敛为 **5 类系统级根因**：

1. **加法式打补丁陷阱与“棘轮膨胀效应”（最高频病灶）**
   - **现象**：`exp1` 叠了 7 个子模块、`exp4` 发现 4 个前人缺陷就拼 4 个模块 + 6 个手工权重、`exp3` 堆叠 7D 评分 + 径向解屏蔽 + 矩匹配吸收。
   - **根因**：Stage 2 的 `L3` 代码审计越强，挖出的前人 Bug 就越多；进入 Stage 3 后，Agent 天然倾向于“一个痛点配一个新模块”。接着在 Stage 4 多轮对抗审查中，审稿人每指一个边缘反例，主 Agent 就外挂一个监控器或新权重，**审稿机制只单向推高复杂度，却没有任何触发器逼着它做减法**；同时 Stage 4 的 `Scoop Check` 只问“有没有单篇论文完整做过这整套系统”，从而掉进了**组合唯一性陷阱**（把借来的统计壳和修 Bug 剥掉后，核心创新核反而很薄）。
  【这个地方的问题其实在于ai总是能在已有论文中找到代码问题(好吧我已经没法吐槽了，很多科研没法经得起推敲感觉也是比较正常的，我反而感觉有的时候auto的论文可能在开源性，代码问题上小一点。我自己感受最深的是O-LoRA作为持续学习PEFT方法的权威论文，自己的LoRA符号在论文和代码中是反的，论文里说的是AB矩阵，自己约束的是A矩阵，但是代码实际上是BA矩阵约束的A矩阵，这完全是反的，和他的故事完全是不一样的，你要知道O-LoRA的核心故事就是他们约束了输出侧矩阵，代码中实际上是输入侧矩阵。为什么我会发现这个问题呢，是因为我自己的论文中推导，输出侧矩阵根本就是不符合逻辑的。然后这里可以夸我们ResearchFlow的一点是很好的发现了这个问题，并且在stage1_scope中就规定了一律使用BA表示LoRA矩阵，在推理中明确表述输入侧和输出侧矩阵)】
1. **“锤子找钉子”式的复杂数学包装退化为初等式**
   - **现象**：`exp1` 中 `Gate 2.3` 遇第 1 个失败就拒收，所有能通过的路径必然是全零序列，原本搬出来的 `WoR` 无放回赌博超鞅完全退化为 1 行闭式超几何概率 $\binom{M_+-K_0}{n}/\binom{M_+}{n} \le \delta'$——而且超几何检验不仅更简单，在 $M_+=20$ 时只需 $n=7$ 步（超鞅要 $n=8$ 步），在 $M_+=64$ 时还不存在超鞅的功效悬崖；`exp4` 中把置信度下降与上升系数都设成 `0.6`，分段公式直接合并成平凡的首尾伸缩差 $0.6(\tilde{c}_1-\tilde{c}_m)$。
   - **根因**：Stage 4 只检验公式“内部代数有没有算错（如 $\mathbb{E}[F_u]\le 1$）”，却没做**奥卡姆极简基线占优检验**（2 行初等闭式方法是否等价甚至更优）。
2. **单模块孤立仿真，彻底漏掉跨模块条件耦合**
   - **现象**：
     - `exp1` 中 `20%` 稀疏回读把未抽检的 `80%` 步隐式当成无错（$B=0 \implies E_k=0.5$）喂进 `e-CUSUM`，导致一条 **100% 每次都在静默写坏状态** 的腐败规则，期望对数增量竟然是 $0.20\ln(6.75)+0.80\ln(0.50)=-0.1726 < 0$，在线熔断直接死锁瘫痪；
     - `exp4` 中门控专挑 $\ge q_{90}$ 的右尾高波动步放行送入 `CUSUM`，无条件健康负漂移在条件分布 $\mathbb{E}[e_m-a_m\mid \text{Healthy},\text{Gate}=1]$ 上不再成立；且高置信错误循环（$\tilde{c}=0.95,\cos=0.99$）下，上界在 $m=1$ 抢跑触发提交错解，直接绕过需 $m\ge 3$ 的下界止损；
     - `exp3` 中全局 Top-$K$ 剪枝未强制保证供体绑定的根接收器存活，可能把供体和根一起删掉。
   - **根因**：主 Agent 与审稿人虽然写了 Python 数值验证脚本，但都是**拆开按单模块各自喂理想随机数**，从未把上下游门控、采样缺失步、双分支竞争和全局约束串进同一个级联状态机里联测。
3. **物理/统计前提偷换、文档浓缩稻草人化与尾轮补丁失审**
   - **现象**：`exp1` 把“单步移除 Prompt 记忆”错当成“无历史环境污染的干净基座状态”、把“动作改变且语法合法”当成“正向修复”；`exp3` 固定 $\Sigma$ 的中心透射率乘性合成在 $\sigma=0.6$ 双高斯重合时仍损失 `17.65%` 二维投影积分，且二阶矩公式漏写根偏移外积项；`exp4` 尾轮直接采纳二轮审稿建议，把 `MATH Train + 历史 AIME + MMLU-Pro STEM` 混成校准池去测 `GSM8K/GPQA-D`，把“无题目泄漏”误当成 `IID` 可交换性，且未控制低基率题目上的条件丢失风险分母稀释；`exp3` 在底层 `notes.md` 明明记清了 `NanoGS` 的 KL+SH 合并代价，写进 `03_idea_discussion.md` 时却压缩失真成了“无门控三维矩匹配”。
   - **根因**：对“代理指标 $\leftrightarrow$ 真实目标”的鸿沟过于乐观，且 Stage 4 最后一轮直接写入 `04_handoff.md` 的改动缺乏反向校验。
4. **检索脚本的两处代码 Bug、本地 `.bib` 未反查与“新增算子不回搜”**
   - **代码 Bug #1（过滤前计数短路）**：`cite_graph.py` 查 `InfLoRA` 时先拿 S2 返回的 60 篇，在执行 `--before-date` 过滤**之前**判断 `len(raw_cites) < limit // 2`（`60 < 30` 为假），直接跳过了 OpenAlex；过滤掉 48 篇超期论文后仅剩 12 篇，**硬生生把 OpenAlex 里真实的 310 篇历史施引全部短路丢弃**。
   - **代码 Bug #2（两桶年份/高引断层）**：查 `O-LoRA` 切到 OpenAlex 后按“最新年 Top-30 + 全年代高引 Top-30”分桶，结果 2026 年占满前 30 席，全年代高引门槛飙到 `47` 引，**把 2025 年 35 引的顶会中坚 `CLoRA` 完美漏进断层死角**。
   - **流程检索盲区**：① 48 小时内新预印本（如 `ExpGuard`）存在搜索引擎与 OpenAlex 收录滞后；② 漏搜 OpenReview Workshop（如无 arXiv 版的 `DYRA`）以及正逆对偶算子（如 `3DGS-MCMC` 的 1 拆 $N$ 分裂正是 $N$ 合 1 吸收的逆过程）；③ 综述子表跳读、已下载 `.bib` 未做零成本二跳扫描（`Library Drift`、`Useful Memories Become Faulty`、`3DGS-MCMC` 早已躺在本地磁盘里却没扫）；④ Stage 3/4 临时加补丁算子（如 `LiveSchema`）未回跳重搜直接撞上 `2605.10990`；⑤ 已命中高危预印本（如 `SPACE-LoRA`、`PRM`）仅凭摘要停在 `L0` 未升档读附录定理与控制表。
   【这个地方是我特意检查的检索问题】

---

#### 外科手术式迭代：`ResearchFlow v0.2.0` 升级方案

复盘完这 5 类根因后，我们刻意守住一条底线：**绝不为了解决系统问题就把系统自己改得臃肿不堪（拒绝拆成 6 个审稿 Agent）。** 我们在保持原有 4 阶段轻量工作空间协议不变的前提下，对工具、技能和模板做了 **5 块精准的外科手术式改造**（对应仓库 commit `26925f9`，全部 18 项单元测试通过）：

##### 1. 工具层零盲区检索升级（`scripts/cite_graph.py`）
- **修复短路 Bug + 升级三桶时间均衡**：先把 `--before-date` / `--year-min` 过滤前移，且默认始终合并 Semantic Scholar 与 OpenAlex 双源去重；将前向施引从“两桶”升级为**三桶均衡配额**——**最新预印本 `C`（40%）+ 近 1–2 年顶会中坚 `B_recent`（30%）+ 全年代经典高引 `B_early`（30%）**，根治 2025 顶会工作掉进断层死角的问题。
- **新增 `--scan-bib` 本地 `.bib` 二跳共引雷达**：零 API 开销一键扫描 `workspaces/<project>/papers/*/source/**/*.{bib,bbl}`，揪出被多篇核心论文共同引用却尚未入库的高频文献。在 `exp3` 上实测，`--scan-bib --year-min 2024 --limit 8` 在 **0.1 秒**内直接把此前唯一漏参的 **`3DGS-MCMC`（被本地 7 篇论文共引）** 抓进了前 8 名。
- **新增 `--arxiv-recent` 零延迟新预印本流**：直连 `export.arxiv.org` 按提交时间倒序拉取近 14–30 天（支持 `--categories` 与 `--before-date`）的原始预印本流，彻底绕过搜索引擎和 OpenAlex 对 48 小时新挂论文（如 `ExpGuard`）的收录滞后。

##### 2. Stage 1–2 建图防漏与反稻草人纪律（`idea-stage1` / `idea-stage2`）
- **综述附表全扫**：解包综述后强制通查 `index.md` 中的全部对比子表，杜绝挑表漏读；
- **多渠道与正逆对偶算子覆盖**：视角 2/3 显式覆盖 `OpenReview`（含 Workshop）与 `ACL / CVF`，跨机制检索强制同时搜正向与逆向对偶算子（如 `split <-> merge`）；
- **高危预印本禁止停在 `L0` + 反稻草人核查**：凡与核心问题直接同赛道的近 3–6 个月新预印本（哪怕 0 引用、无开源代码），严禁凭摘要打入淘汰表，必须拉源码升档至 `L2` 核查正文命题与附录控制表；写 `02_paper_map.md` 与 `03_idea_discussion.md` 时强制核对 `notes.md` 原记录，禁止矮化前人已有机制。

##### 3. Stage 3 奥卡姆复杂度预算与新增算子回搜（`idea-stage3-ideation` + `03_idea_discussion.md`）
- **强制剥离“基线修 Bug”与“核心科学机制”**：修前人代码失真/工程泄漏（如 `InfLoRA-Clean`、`Ans-Prefix`）单列为公平强基线 `Baseline-Clean`，严禁包装成核心方法支柱；
- **核心机制硬预算（Complexity Cap）**：候选方案严控在 **1 个核心原语（至多 2 个紧耦合机制）** 且手工超参最小化；遇到质疑或反例时优先修改核心目标函数统一消解（例如用训练折对数似然比取代 6 个手工权重、用方向性曲率椭球约束 $\delta\theta^\top H\delta\theta \le \epsilon$ 取代标量迹门控）或主动收缩适用边界，**严禁每见一个问题就外挂一个补丁模块**；
- **新增子算子强制回跳查重**：只要 Stage 3/4 新引入了 Stage 2 未专门搜过的新工具/子算子，必须立即用剥离业务词的通用词根触发 `Web + --scan-bib --keyword` 专项查重，确认没撞车才准合入。

##### 4. Stage 4 升级单审稿人的“五把手术刀”（`idea-stage4-review-handoff`）
继续保持 **1 个历史隔离的 `Critical Reviewer Subagent`**（省上下文、防官僚化），但把审查清单升级为五项硬核检验，并新增 `READY_FOR_PILOT` / `NEEDS_SIMPLIFICATION` 裁决：
1. **最小创新核剥离与近邻 `L2` 附录查重**：先剥掉所有通用统计壳（如 `LTT / Pareto Testing`）与工程修补，追问剩余的核心机制能否独立成文、能否由已有论文 `A + B` 组合替代；搜到的高威胁近邻必须拉源码看附录命题后再下判断；
2. **核心前提、代理断层与反稻草人核查**：重点拷问“代理指标 $\leftrightarrow$ 真实目标”的落差（如单步契约违背 vs. 完整 Rollout 负迁移）；
3. **奥卡姆初等基线占优检验**：凡引入高阶数学工具（赌博超鞅、复杂谱包络、分段启发式项），必须先检验 2 行初等闭式方法（超几何检验、逻辑回归似然比、常数阻尼）是否等价甚至更优，同时核查等范数/等可塑性控制；
4. **端到端级联状态机 Python 数值仿真**：禁止把上下游模块拆开喂独立随机数，必须写短脚本联合测试门控选择偏差、稀疏抽检未观测步（`UNKNOWN` 三值处理）、上下界抢跑竞争、全局 Top-$K$ 存活约束及解析极限反例（如双高斯重合积分、全真值表穷举）；
5. **统计可交换性（真 `IID` vs. `OOD`）与尾轮补丁反向核验**：防止把“无题目泄漏”误写成 `IID`，并强制对最终合入交接包的实验改动再做统计假设复核。

##### 5. 重构 `04_handoff.md`：引入 `Gate 0` 最小生死先导实验与两级漏斗
既然任何纯纸面方案都无法在跑代码前证明核心经验假设，我们干脆在协议层面把“构思”和“大规模主实验”之间的断层用一道轻量闸门焊死：
- **用多维就绪度替代单一 `PASS`**：明确拆分“形式与数值自洽性”、“文献非撞车边界”、“尚未验证的核心代理假设”三栏状态；
- **两级实验漏斗交接**：
  1. **`Gate 0` — 最小可行证伪先导实验（单卡 1–3 小时完结）**：只用 1 个代表模型/合成场景 + `Baseline-Clean` 与初等受控对照，直接检验整篇论文最脆弱的那 1 个核心代理假设，并提前写死**量化 Go / No-Go 门槛**；
  2. **`Main Table` — 文献共识主实验设置**：仅在下一阶段跑完 `Gate 0` 跨过门槛后才全面铺开。若 `Gate 0` 证伪原假设，则严禁硬调参挽尊，直接走 `PIVOT` 回流 Stage 3 或转为 `RETHINK_STUDY` 机制反证论文——这也直接为接下来开发 **Phase II（`Gate 0` 驱动的双向实验闭环模块）** 定下了清晰的数据接口。

该说不说这次升级后产出idea的速度好像有点慢，我会查一下问题在哪。v0.1大概是一小时产出一个还不错的idea，至少我从continual learning中看是这样的，我觉得insight还不错。

---

#### 逐阶段精确对账：多出来的 154.2 分钟花在了哪里？

| 阶段细分 | v0.1 (`exp2_cl_lora`) | v0.2 (`exp2_cl_v02`) | 差值 | 发生了什么 |
| :--- | ---: | ---: | ---: | :--- |
| Stage 1：定界 `01_scope.md` | 4.0m | 3.6m | -0.4m | 基本一致 |
| Stage 2.1：四视角深搜 + 防漏筛 | 18.3m | 14.0m | -4.3m | v0.2 加上零延迟 arXiv 流后反而更快 |
| Stage 2.2：拉取源码 + `.bib` 雷达 + Clone | 3.3m | 16.1m | +12.8m | v0.1 主会话单脚本直拉 22 篇 + 3 仓；v0.2 派生了独立子智能体跑 89 步，拉了 31 篇 + 8 个 GitHub 仓 + `.bib` 二跳补齐 |
| Stage 2.3：并行 Paper Reader 精读 | 18.2m | 17.1m | -1.1m | v0.1 8 并行读 22 篇；v0.2 6 并行读 31 篇（并行完全吃掉了增量） |
| Stage 2.4：合成 `02_paper_map.md` | 3.9m | 7.7m | +3.8m | 31 篇体量更大（输出约 34k tokens） |
| **Stage 1–2 小计** | **47.7m** | **58.4m** | **+10.7m** | **文献从 22→31 篇、`L3` 代码仓从 3→8 个，总共只多了 10.7 分钟！** |
| Stage 3（初轮）：收敛 + 回跳查重 | 12.7m | 16.1m | +3.4m | v0.2 增加了组件回跳查重与 2 个小验证脚本，耗时健康 |
| Stage 4（第 1 轮盲审） | 21.9m | 32.1m | +10.2m | v0.2 Reviewer 额外解包 9 篇 `L2` 近邻并跑仿真，精准抓出 `SW-LoRA` 与 `PoLoRA` 撞车及硬伤（`FATAL_FLAW`） |
| Stage 3（第 1 轮返修 / 重构） | 6.2m | 24.8m | +18.6m | v0.1 仅小修公式；v0.2 推倒重来换为 `VR-TSLoRA`，连写 4 个 CPU 训练脚本对打审稿基准 |
| Stage 4（第 2 轮盲审） | 5.6m | 49.0m | +43.4m | v0.1 用 `send_message` 热复用原审稿人仅验增量；v0.2 新开冷启动子智能体从头查文献 + 在 CPU 跑了 3,900+ 次神经网络训练网格 |
| Stage 3（第 2 轮尾修）+ 上下文压缩 | 0m | 15.6m | +15.6m | 主会话突破 515k tokens 触发 `CHECKPOINT` 压缩（1.8m）+ 再跑 5 种子四场景 CPU 验证 |
| Stage 4（第 3 轮盲审） | 0m | 48.2m | +48.2m | 仅因局部公式补丁，第 3 次新开冷启动子智能体：重扫文献 10m + 手写 1,446 行 CPU 残差网络仿真跑 30m + 写报告 8m |
| 导出 `04_handoff.md` | 2.6m | 6.6m | +4.0m | 补档第 3 轮新增的 2 篇文献并生成交接包 |
| **Stage 3–4 小计** | **49.0m** | **192.5m** | **+143.5m** | **占全部新增耗时的 93.1%！** |

耗时长的问题我已经定位了，不过暂时不太想改这个地方，等我把整个完整系统开发完再来权衡这个问题吧。一个原因是stage3和4混进去了一下实验仿真部分，一个原因是stage4更严格了所以反复次数多了一些。不想改的原因也很简单，就是目前的结果我很满意。。。还有就是这个地方其实不太好trade-off(当然我想吐槽的是我笔记本上也有GPU为啥放着不用hh)

总之这个问题在这里当做一个钩子吧，最后再来权衡一下。

---

#### 回收钩子：全系统跑通后的三会话耗时尸检与 `ResearchFlow v0.6.0` 不降质提速

等后面把实验模块（第二篇）和论文撰写模块（第三篇）全部开发完，并拿 `v0.3.2` 真刀真枪跑了一次端到端大课题（`e2e_agent_evolution_v032`）之后，我们终于腾出手来回收上面留下的这个耗时钩子。

为了不靠感觉瞎砍导致文献深度和反证质量退化，我们直接解析了三个完整课题会话的底层运行日志（剔除人类离开屏幕或思考的空闲间隔，**只统计 Agent 真正干活的活跃分钟数**），把时间到底漏在了哪个工具调用上一分一秒算了出来：

##### 1. 跨版本三组完整 Idea 会话的真实活跃耗时对账

| 阶段拆解 | `v0.1` (`exp2_cl_lora`) | `v0.2` (`exp2_cl_v02`) | `v0.3.2` (`e2e_agent_evolution`) | 耗时病灶诊断 |
| :--- | ---: | ---: | ---: | :--- |
| **Stage 1（广搜定界）** | 2.2 min | *(种子直入)* | 15.5 min | 正常范围 |
| **Stage 2（深搜 + 拉源码 + 精读建图）** | 41.6 min | 58.5 min | 38.1 min | 拆成了两个串行子智能体接力 + 手搓串行下载脚本 + 连刷 40 次近义词搜索 |
| **Stage 3（初轮构思推演）** | 5.0 min | — *(并入下栏)* | 18.0 min | 正常范围 |
| **Stage 4（独立反证盲审 + 返修循环）** | **48.0 min** *(1 轮)* | **192.3 min (76.6%)** *(3 轮)* | **217.3 min (75.2%)** *(3 轮)* | **头号时间黑洞！单阶段吃掉 3.2 ～ 3.6 小时！** |
| **Phase I 活跃总耗时** | **96.7 min (~1.6h)** | **251.0 min (~4.2h)** | **288.9 min (~4.8h)** | **超过 75% 的时间全卡死在 Stage 4 的三轮循环里** |

继续往下钻进 `Stage 4` 的子智能体日志后，真正的“时间刺客”水落石出——**根本不是读论文慢，而是下面三个纯工程与指令机制失误白白烧掉了两个半小时**：

1. **真凶 1（头号杀手，单轮白烧 60–100 分钟）：未经确认擅自在宿主 CPU 上跑上千行纯 Python 慢循环仿真马拉松**
   - 在 `e2e_agent_evolution_v032` 的 3 轮审稿中（`22.2m → 50.8m → 98.7m`），第 3 轮审稿子智能体手写了一个 **1,155 行的纯 Python 双层 `for` 循环模拟脚本 `review_coupled_sim_r3.py`**，单线程在宿主本机 CPU 上硬磨了整整 **64.5 分钟**！同样在 `exp2_cl_v02` 里，审稿人也在本机 CPU 上手写 1,446 行残差网络跑了 `3,900+` 次训练网格。
   - 最荒唐的是：跑这么重的实验前**完全没问过宿主人类一句**，既占着本机 CPU 狂转，又放着本机现成的 GPU 和远程租好的大显卡完全不用。
2. **真凶 2（二号杀手，白耗 60–90 分钟）：“返修轮必须当作全新投稿从零全量重审”的死教条**
   - 原版 `idea-stage4-review-handoff/SKILL.md` 第 23 行为了防止审稿人走过场，硬写了一句：*“若为返修后的复审，Reviewer 必须把返修后的完整方案当作全新投稿，从第一性原理重新执行全部五项核查！”*
   - 结果主 Agent 只改了一条局部公式送去复审，新拉起的冷启动 Reviewer 又把全网搜索重刷了 12–13 轮、把工作区里五六十个完全没动过的 `papers/*` 文件从头重读了一遍；到了第 3 轮，明明数学逻辑已经自洽，还在拼命改合成随机数分布试图“在纸面上猜准真实复杂数据集能涨几个点”。
3. **真凶 3（三号损耗，白耗 20–25 分钟）：`fetch_paper.py` 与 `cite_graph.py` 缺少原生并发批处理**
   - 两个脚本原本每次只能传 1 个 arXiv ID 或 1 条检索词，逼得 Stage 2 先派一个 `Deep Search Subagent`（12.8m，连刷 40 次近义词网页搜索），回主窗后再派第二个 `Fetch & Bib-Radar Subagent`（14.6m）现场手搓一次性 Python 包装脚本串行下载解包 18 篇论文和代码仓，最后才能启动精读。

##### 2. `ResearchFlow v0.6.0` 的三刀精准提速设计（commit `019a0f4`）

搞清楚病根后，改进就完全不需要牺牲 `L2/L3` 源码阅读深度或奥卡姆反拼盘硬度了。我们在 `v0.6.0` 里落了三刀非常干净的机制与工具升级：

1. **第一刀：Stage 4 耦合仿真前置一次性确认 + `.compute_policy.json` 循环自动复用 + 强制张量向量化（`<= 180s`）**
   - 把 Stage 4 的代码验算拆成两档：**① `<= 10 秒` 的零开销纯代数恒等式 / 极小真值表快检**（无训练、无权重，允许直接跑）；**② `> 15 秒` 的跨模块耦合状态机模拟或小型训练压力测试**。
   - **首次进 Stage 4 必问一次，循环内自动沿用**：当本课题第一次进入 Stage 4 需要跑耦合模拟时，主 Agent 必须先暂停（`⏸️`）向用户说明**为什么要跑这个小实验、验证什么耦合边界、规模多大、向量化后预计几分钟（严控 `1–3 分钟`）**，并请用户四选一指定运行位置：
     - `skip_heavy_sim`：不跑重型模拟（Stage 4 只做 `<= 10s` 纯公式/边界快检，经验表现统一留到 Stage 5 `Gate 0` 真机验）；
     - `local_cpu`：用本机 CPU 跑；
     - `local_gpu`：直接调用笔记本/工作站本机 GPU 跑（终于不放着本机显卡吃灰了）；
     - `remote_gpu`：通过 `scripts/remote_gpu.py` 连远程 GPU 跑（绑定后下一阶段 Stage 5 `Gate 0` 还能直接顺手沿用）。
   - 用户的选择当场写入 `workspaces/<project>/.compute_policy.json`。**后面如果退回 Stage 3 改了 Idea 再进 Stage 4 第 2 轮复审（或从 Stage 5 熔断回退复审），直接自动读取沿用之前批准的机器策略，绝不在循环里反复弹窗打扰用户！** 同时硬性规定所有仿真脚本必须用 NumPy / PyTorch 张量批矩阵向量化（硬超时 `<= 180 秒`），彻底终结千行纯 Python 慢循环。

2. **第二刀：废除教条重搜，改为“首轮全量盲审 + 次轮靶向增量与级联耦合复审（最多 2 轮封顶）”**
   - **第 1 轮（Round 1）**：保持零历史包袱的完整五把手术刀盲审，输出 `search_logs/critical_review.md`；
   - **第 2 轮（Round 2 — 靶向增量与耦合回归）**：不再装失忆从头重搜全网！改为向新 Reviewer 传入**首轮审稿报告 + 主 Agent 整理的《本轮变更与删减对照表（Delta Summary）》+ 更新后的 `03_idea_discussion.md`**。首轮已核实的领域背景与未改动的二十篇旧论文结论直接继承（严禁重复刷网页搜索和重读未改论文），第 2 轮集中全部火力死磕三件事：
     - **核查 A（反打补丁瘦身核查）**：首轮抓出的毛病究竟是靠**砍冗余模块 / 升级统一目标函数**干净解决的，还是靠外挂新超参、新门控补丁硬糊住的？叠补丁一律打回；
     - **核查 B（增量算子靶向查重）**：如果这轮是**纯减法瘦身（没引新外部算子）**，文献查重 **0 次额外网页搜索**直接过；只有新增或替换了具体数学算子时，才单独搜这个新算子并升 `L2` 查附录；
     - **核查 C（全链路耦合状态机回归验算）**：局部改公式最怕“修好 A 搞崩 B”，必须按 `.compute_policy.json` 批准的设备把修改后的完整上下游公式重跑一次 `<= 180s` 向量化耦合回归。
   - **最多 2 轮收敛上限（2-Round Convergence Cap）**：Stage 4 最多只审 **2 轮**。第 2 轮结束时，只要数学自洽、机制极简且无撞车，剩下“真实复杂数据分布下到底好不好使”的疑问**一律果断判 `READY_FOR_PILOT` 移交 Stage 5 `Gate 0` 拿真模型真数据说话**，严禁再开第 3 轮合成玩具仿真空转；若改了两轮数学根基还是立不住，直接诚实判 `FATAL_FLAW` 请用户 `Pivot`。

3. **第三刀：升级 `fetch_paper.py` 与 `cite_graph.py` 原生并发批处理 + Stage 2 单通流水线**
   - **`scripts/fetch_paper.py`**：新增 `--batch <json>` 清单模式、可重复/逗号分隔多 `--arxiv`、`--workers 4` 多线程并发拉取解包与浅克隆、以及 `--skip-existing`（哪怕没传自定义 `slug`，也会自动扫描本地 `papers/*/metadata.json` 里的 `arxiv_id` 智能跳过已归档论文，零重复网络请求）；
   - **`scripts/cite_graph.py`**：支持单条命令传入多个种子 ID（`cite_graph.py <seed1> <seed2> --workers 4`）并发拉取并跨种子自动去重合图，同时支持单条命令传入多组 `--arxiv-recent` 关键词并发扫零延迟预印本流；
   - **Stage 2 合二为一**：砍掉原来“搜索子智能体 → 拉取子智能体”的串行接力，由**单个 `Deep Search & Fetch Subagent`** 用 `8–15` 次合并布尔同义词的高信噪比查询（禁刷 40 条近义词）一通跑完多种子引文网 + 多路预印本 + `--batch` 4 线程并发解包 + `--scan-bib` 二跳共引补漏，回来直接启动并行 `Paper Reader Subagents`。

```bash
# Stage 2 单通并发检索与批量解包（v0.6.0 原生 CLI，彻底告别手搓临时循环脚本）
python scripts/cite_graph.py 2310.14152 2404.00228 --direction both --limit 50 --workers 4 --out search_logs/stage2_cite_graph.md
python scripts/cite_graph.py --arxiv-recent "continual learning lora" --arxiv-recent "subspace merging" --days 30
python scripts/fetch_paper.py --workspace workspaces/demo --batch search_logs/stage2_fetch_batch.json --workers 4 --skip-existing
```

经过这三刀改造，`v0.2` 引入的全部硬核质量保障（三桶引文均衡、`.bib` 二跳雷达、`L2` 附录查重、`L3` 代码审计、奥卡姆极简预算、跨模块耦合状态机验算）**一条没丢**，但整套 Idea 阶段（`Stage 1 → 4`）的活跃运行耗时直接从 `3.5–4.8 小时` 压回了 **`60–95 分钟`**（1 轮过审约 1 小时，含第 2 轮增量复审约 1.5 小时），算力开销和人机节奏终于彻底舒服了。





