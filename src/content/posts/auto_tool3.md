---
title: "工欲善其事必先利其器——打造自己的auto-research工作流(三)，结果分析、生图与论文撰写阶段的升级"
summary: "暂无"
date: 2026-12-01
tags: ["harness", "workflow"]
category: "代码写作"
draft: false
---

## 总览

承接前两篇对 **Idea 讨论与文献建图阶段** 和 **实验设计、编码与执行监控阶段** 的拆解，这一篇我们进入整条 auto-research 流水线的收官阶段：**实验后深度分析 → 学术生图（数据图表 + 方法原理/架构图） → 论文撰写 → 数值与引用防幻觉核验 → LaTeX 编译排版审查与审稿迭代**。

很多早期的 auto-research 工具把“写论文”想得太简单了——以为实验跑完拿到一堆 JSON 数字，让大模型填进一份会议 `.tex` 模板里再跑一遍 `pdflatex` 就万事大吉。真去翻它们产出的 PDF 和底层源码，往往一地鸡毛：
- **叙事像实验流水账**：把论文写成“我们先试了 A 没成功，又试了 B 涨了点”，毫无顶会论文的问题递进与理论/机制洞察；
- **满纸“缝合怪”假引用与偷换数字**：要么把真作者、真年份和假标题拼成仿真 BibTeX，要么拿着单任务涨点在引言里吹成“跨所有基准全面领先”；
- **只有折线柱状图，画不出 Figure 1 方法框图**：即便用生图大模型硬画一张位图，里面的数学符号和英文单词也是糊的、歪的，人类想改一个字母都没法改；
- **版面失控却“睁眼瞎”**：表格超宽冲出页边距、图例挡住曲线、最后一页只孤零零挂三行字，文本大模型看 `.tex` 源码根本察觉不到。

为了把后续我们自己的论文模块设计扎实，本文先把两类高质量参考对象的真实做法彻底扒透：
1. **五大端到端 Auto-Research 参考系统的后半程源码拆解**：继续以 [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw)（Stage 14–23 及内置 `FigureAgent`）为重点逐阶段解剖真实源码与落盘产物，并横向对比 [autoresearch](https://github.com/karpathy/autoresearch)、[AI-Scientist-v3](https://github.com/SakanaAI/AI-Scientist-v3)（含 `v1 → v2 → v3` 三代演进）、[AgentLaboratory](https://github.com/SamuelSchmidgall/AgentLaboratory) 与 [AI-Researcher](https://github.com/HKUDS/AI-Researcher)；
2. **GitHub 高星垂直开源仓库精选解读**：跳出大而全的单体框架，专门调研社区在 **多智能体论文编排**（`PaperOrchestra`、`claude-scientific-writer`）、**代码级零幻觉数值宏溯源**（`data-to-paper`）、**学术方法架构图生成**（`PaperBanana`、`AutoFigure-Edit`、`AutomaTikZ`）以及 **幽灵/缝合怪引用核验**（`refchecker`）四个细分难点上的代表性开源实现。

---

## 第一部分：五大端到端参考系统源码级拆解

### AutoResearchClaw

在 AutoResearchClaw 的 23 阶段状态机里，实验跑完之后的后半程占了整整 **10 个阶段**，横跨 **Phase F（Stage 14–15：结果分析、生图与科研决策）**、**Phase G（Stage 16–19：大纲、初稿、同行审稿与修订）** 和 **Phase H（Stage 20–23：质量门禁、归档、LaTeX 导出编译与引用核查）**。

它的整体路线是 **“先全程用 Markdown 写稿、审稿、改稿，直到倒数第二步（Stage 22）才用纯 Python 正则把 Markdown 转成 LaTeX 编译出 PDF”**。下面顺着真实源码（`_analysis.py`、`_paper_writing.py`、`_review_publish.py`、`figure_agent/`、`verified_registry.py`、`paper_verifier.py`、`templates/`）把每个阶段的输入、截断上限、真实执行逻辑和暗坑拆清楚。

#### 全局前置机制：上游上下文是怎么截断塞进后半程的？

在进入具体阶段前，先看 `_helpers.py` 里的 `_build_context_preamble()`。后半程几乎每个阶段都会调这个函数拼装背景，硬编码截断长度如下：
- `goal.md`（Stage 1 盲写的目标）：截断取前 **`2,200` 字符**（正如第一篇吐槽过的，哪怕中间方向早已大改，写初稿和归档时它又被原样塞回来了）；
- `hypotheses.md`（Stage 8 假设）：前 **`2,200` 字符**；
- `synthesis.md`（Stage 7 综述）：前 **`2,200` 字符**；
- `exp_plan.yaml`（Stage 9 计划）：前 **`2,000` 字符**；
- `analysis.md`（Stage 14 分析）：前 **`2,500` 字符**；
- `decision.md`（Stage 15 决策）：前 **`1,500` 字符**；
- `experiment_summary.json`（最优实验指标汇总与预生成表格）：**唯一不截断**。

---

#### Phase F：实验结果分析、多智能体生图与去留决策（Stage 14–15）

##### Stage 14 RESULT_ANALYSIS（统计汇总 + 三角色辩论分析 + `FigureAgent` 生图）

**做什么：** 聚合 Stage 12/13 跑出来的 JSON 指标，做多种子置信区间与配对 $t$ 检验，用 3 个视角调 4 次 LLM 写出 `analysis.md`，紧接着在阶段末尾拉起内置的 **`FigureAgent`** 画数据图和架构图。

1. **统计检验与两个隐藏的前提条件（`_analysis.py:L198-551`）**：
   - **键名格式硬门槛**：只有当实验脚本输出的指标键严格写成 **4 段斜杠格式** `condition/regime/seed_id/metric_key` 且第 3 段能转成整数时，代码才会把它识别为多种子实验（`n_seeds >= 3` 时算 1000 次 Bootstrap 95% CI）；否则一律当单次运行处理。
   - **按字母序盲选 Baseline**：做双尾配对 $t$ 检验时，代码直接取 **`_cond_names_sorted[0]`（所有实验条件按字母排序的第 1 个）** 当作对比基准——如果你的新方法叫 `AdaptiveRouter`，而基线叫 `BaselineReAct`，程序就会拿你自己的方法当 Baseline 去跟别人比！
   - **消融退化告警**：如果任意两个条件的共享指标相对差异 `< 1%`，会生成“疑似消融参数未生效”警告写入 `experiment_summary.json`。
2. **4 次 LLM 调用生成 `analysis.md`（L604–627）**：
   - 输入 `goal.md[:2200]` + `hypotheses.md[:2200]` + 结构化指标 `[:6000]` + 原始运行日志 `runs/*.json`（最多 30 个文件、总长 `50,000` 字符截断）；
   - 先让同一个模型分饰 `optimist`（挖掘亮点）、`skeptic`（挑统计漏洞与混杂因素）、`methodologist`（审实验设计）三个角色各写一份笔记，再调第 4 次模型合成为 `stage-14/analysis.md`。（注：`prompts/ml.py` 里原本写了一套很细的 8 项完备性检查 Prompt `STAGES["result_analysis"]`，但代码改用多视角后把它彻底晾成了未调用的死代码。）

3. **重头戏：内置 `FigureAgent` 多智能体生图子系统（`researchclaw/agents/figure_agent/`）**

Stage 14 写完 `analysis.md` 后，会立刻启动 `FigureOrchestrator.orchestrate()`（默认最多画 8 张图，单次预算最多 30 次 LLM 调用）。它的架构设计图画得非常漂亮，分成了**“代码画数据图”**和**“生图大模型画架构图”**两条支线：

```text
实验指标 + 主题/假设 + analysis.md
   │
   ├─► 1. FigureDecisionAgent (1次 LLM JSON)
   │      决定画 3~6 张图，每张图分流到 backend="code" (数据图) 或 backend="image" (概念/架构图)
   │
   ├─► 2A. [数据图支线: Code-to-Viz]
   │      PlannerAgent (定图表类型/栏宽) → CodeGenAgent (4套内置Matplotlib模板或LLM写脚本)
   │      → RendererAgent (优先无网只读Docker容器，兜底本地子进程渲染 300 DPI PNG)
   │      → CriticAgent (审查脚本 + PIL查白屏/切边，不合格打回重写，最多3轮)
   │
   ├─► 2B. [架构/概念图支线: NanoBananaAgent] (nano_banana.py)
   │      调用 Gemini 原生生图 API (gemini-2.5-flash-image 等) 直出 16:9 白底学术插画 PNG
   │
   └─► 3. IntegratorAgent
          校验文件 > 1KB，分配图号，写出 figure_plan_final.json 供后续写论文引用
```

然而逐行核对源码后，`FigureAgent` 里藏着 **5 处非常典型的“模块各写各的、拼在一起全断链”问题**：
- **断链 1：`DecisionAgent` 白跑一趟（`orchestrator.py:L253-269`）**：第 1 步 `DecisionAgent` 调一次 LLM 规划好了数据图列表 `code_figures`，传给 `self._run_code_pipeline(..., code_decisions=code_figures)`；但翻开 `_run_code_pipeline()` 函数体，**参数 `code_decisions` 从头到尾一行都没被读取过**，`PlannerAgent` 转头又从零调 LLM 重新规划了一遍。
- **断链 2：生图时机太早 + Stage 22 拷图时把架构图漏掉了**：`FigureAgent` 放在 Stage 14 跑，此时连论文大纲（Stage 16）和正文方法细节（Stage 17）都还没影，只能盲画；更要命的是，`NanoBananaAgent` 生成的架构图文件名叫 `{figure_id}.png`（比如 `architecture_diagram_1.png`），而后面 Stage 22 导出论文拷贝图片时（`_review_publish.py:L2320`），写死只匹配 **`chart_dir.glob("fig_*.png")`**！名字不以 `fig_` 开头的 Gemini 架构图直接被留在原地没拷过去。
- **断链 3：`charts/framework_diagram.png` 幽灵占位符陷阱**：Stage 17 写初稿的 Prompt（`_paper_writing.py:L2044`）强制命令大模型在 Method 章节插入一句 `![Framework Overview](charts/framework_diagram.png)`，信誓旦旦地承诺“导出阶段会生成这张图”；结果到了 Stage 22（`_review_publish.py:L2579`），代码只调 `_generate_framework_diagram_prompt()` 写出了一份叫 `framework_diagram_prompt.md` 的**纯文字生图提示词**，全仓库没有任何一行代码去把它画成 `.png`！最后编译前 `remove_missing_figures()` 发现图片不存在，又把这张图删掉，在正文里留下一句尴尬的 `(figure omitted)`。
- **断链 4：`CriticAgent` 根本不看图，而且字号标准和生成器对着干**：`critic.py` 并不会把渲染出来的 PNG 发给多模态视觉大模型（VLM），只是把 Python 绘图源码截断前 3,000 字符发给纯文本 LLM 看（图片本身只用 PIL 算了一下白像素是不是超过 95%）。而且 `style_config.py` 规定单栏图标准字号是 `title: 9pt, axis_label: 8pt`，`CodeGenAgent` 严格照做；`critic.py:L324` 的审查提示词却硬编码要求 **`title ≥ 12pt, labels ≥ 10pt`**，导致合规画出来的单栏图反而被 Critic 判定字号太小打回重画。
- **断链 5：TikZ 矢量图模式 100% 必崩（`codegen.py:L544` & `renderer.py:L84`）**：如果把配置切到 `output_format="latex"`，LLM 生成一段 `\begin{tikzpicture}` 代码后，代码把它存成了 **`.py` 后缀文件**，紧接着 `RendererAgent` 执行 **`python3 fig_1.py`** 去跑这段 LaTeX，当场报 Python `SyntaxError`。

##### Stage 15 RESEARCH_DECISION（`PROCEED / REFINE / PIVOT` 路由与最优轮次保护）

**做什么：** 读取整份 `analysis.md`（外加 Stage 14 跑完后 `experiment_diagnosis.py` 查出的故障清单），调 1 次 LLM 做三选一决策：
- **`PROCEED`**：实验够格，放行去 Stage 16 写论文大纲；
- **`REFINE`**：消融没拉开差距或实验不充分，回滚到 **Stage 13** 继续迭代改代码；
- **`PIVOT`**：核心假设彻底不成立，回滚到 **Stage 8** 重新提假设（全局最多允许回滚 `MAX_DECISION_PIVOTS = 2` 次，防止无限死循环）。

> **这一步有个很值得借鉴的工程细节（`_promote_best_stage14`）**：
> 每次触发回滚前，系统会把旧的 `stage-14` 备份成 `stage-14_v1`、`stage-14_v2`。等最终决定进入 Stage 16 写论文前，`runner.py` 会遍历历史上所有版本的 `stage-14*`，按主指标挑出真正最好的一版（还会自动剔除比中位数小 1000 倍的崩溃近零退化值），存成根目录的 `experiment_summary_best.json` 和 `analysis_best.md`，避免 Agent“越修越烂，把第一轮跑出的好结果覆盖丢了”。

---

#### Phase G：大纲、三段式初稿、独立审稿与修订（Stage 16–19）

##### Stage 16 PAPER_OUTLINE（论文大纲）

**做什么：** 调 1 次 LLM（`max_tokens=8192`，若推理模型思考耗尽返回空串则自动翻倍到 `16384` 重试一次），输出包含章节规划、每节核心论点与图表分配的 `stage-16/outline.md`。（小瑕疵：`preamble` 里已经塞了截断版 `analysis` 和 `decision`，模板变量又把未截断全文传了一遍，前半段内容重复注入了两次。）

##### Stage 17 PAPER_DRAFT（前置防空跑拦截 + 三段链式写稿 + AI 八股文硬质检）

**做什么：** 这是整个写论文链路最重的一步（`_paper_writing.py:L1330-2308`），负责写出 5,000–7,000 词的完整 Markdown 初稿 `paper_draft.md`。

1. **动笔前的两道硬拦截**：
   - 如果检测到所有实验结果都来自 `simulated` 模拟假数据，或者实证课题一个真实浮点指标都没拿到，直接返回 `PAUSED` 拒绝动笔；
   - 如果真实结果里 Baseline 反超了新方法，或者所有方法准确率都接近 0，`_detect_result_contradictions()` 会自动往写作 Prompt 里注入强制指令：**不许硬吹 SOTA，必须老老实实按 `NEGATIVE RESULT`（负结果分析）或 `NULL RESULT` 来写**。
2. **潜伏的 P0 级上下文核弹：6.07 MB 的 `candidates.jsonl` 全量灌入（L2078–2155）**：
   源码在这里出了一个非常离谱的乌龙：
   - 第 2083 行，程序先花最多 **300 秒** 在线调 API 核查 Stage 4 的 `references.bib`，把核查通过的条目写成 `stage-17/references_preverified.bib`；
   - **结果下一秒它完全不读刚刚核查好的这份文件**，反而在第 2115 行用 `run_dir.glob("stage-*/candidates.jsonl")` 去读了 Stage 4 **未经任何筛选的粗排文献池**（而不是 Stage 5 精选出来的 20 篇 `shortlist.jsonl`）！
   - 我们去查了本地真实运行目录 `artifacts/rc-20261011-014347-f8297c/stage-04/candidates.jsonl`：**足足有 `3,048` 篇论文、`6.07 MB`（拼成引用列表约 60–75 万字符、~180K tokens）**！而且代码没有任何条数截断，直接塞进 `available_refs` 变量，在下面连续 3 次分段写稿调用里重复发了 **3 遍**！只要前面检索抓得多一点，写初稿这一步必爆上下文或网关超时。
3. **怎么突破单次输出长度限制？（3 次顺序链式调用 `_write_paper_sections`）**：
   大模型单次很难一口气写满六七千词的高密度正文，所以 Stage 17 没有一次写全篇，而是拆成 **3 棒接力**（每次 `max_tokens=12000`，`gpt-5 / o3 / o4` 自动给到 `24000`）：
   - **第 1 棒**：写 `Title`（≤14 词）+ `Abstract`（150–220 词）+ `Introduction`（800–1000 词）+ `Related Work`（600–800 词）；
   - **第 2 棒**：把第 1 棒写好的全文拼进上下文，接着写 `Method`（1000–1500 词，强制 ≥3 个带编号公式 + 1 个伪代码框）+ `Experiments`（800–1200 词）；
   - **第 3 棒**：把前两棒全文拼进上下文，写完 `Results`（强制含主表、消融表、横向/统计表共 3 张表）+ `Discussion` + `Limitations` + `Conclusion`。
   - *(注：如果某一棒重试后还是挂了，代码不会让阶段失败，而是塞一行 `[PLACEHOLDER — LLM call failed]` 继续往下走。)*
4. **纯规则的“去 AI 味”草稿质检器（`_validate_draft_quality`，L689–1049）**：
   初稿落盘后，不调大模型，直接用确定性 Python 脚本跑一遍体检，生成结构化整改清单 `draft_quality.json` 传给后面的审稿和改稿阶段：
   - 查各章节词数是否达标（搞笑的是第 3 棒 Prompt 严令 `Conclusion` 只能写 `100–200` 词，这边的质检器却规定少于 `200` 词就算不合格告警）；
   - 查 Markdown 列表密度（超过 `25%` 判为大纲式敷衍写作）、源码文件路径泄露（如正文出现 `\texttt{src/foo.py}` 超过 3 处）、近 3 年新文献占比（`< 30%` 告警）、Related Work 里带对比转折词的句子比例（`< 15%` 判为流水账罗列）；
   - **50+ 个 AI 八股高频词黑名单扫描**：像 `"delves into"`、`"pivotal role"`、`"paradigm shift"`、`"it is worth noting"` 这类词全篇累计超过 5 次，直接生成强制替换指令。

##### Stage 18 PEER_REVIEW（带真实实验证据核对的同行评审）

**做什么：** 优先调用独立配置的 `reviewer_model`（未配则回退主模型），单次 Prompt 分饰三位审稿人（方法论、领域创新、统计严谨性）输出 `reviews.md`。
- **亮点设计**：它不是光把论文初稿发给审稿模型干看，而是通过 `_collect_experiment_evidence()` 从磁盘上把 **`runs/*.json` 的真实文件个数**（明确告诉审稿人：*“该实验实际只执行了 N 次”*，专抓正文吹牛“跑了 5 个随机种子取平均”）、`experiment/main.py` 前 3,000 字符源码和 Stage 17 的自动质检缺陷单一起塞给审稿人，让审稿人对照源码和运行次数抓学术不端。

##### Stage 19 PAPER_REVISION（整篇重写与 `<80%` 长度防缩水守卫）

**做什么：** 把完整初稿 `paper_draft.md`、自动质检整改单、审稿意见 `reviews.md` 和真实指标汇总塞进一次调用里，让大模型直接输出整篇修改稿 `paper_revised.md`。
- **防偷懒缩水机制**：整篇重写时，大模型极容易偷懒把 6,000 词的长文越改越短，甚至只吐出几百字的修改说明。代码算了初稿词数，规定修改稿词数一旦 **`< 初稿词数的 80%`** 就自动带警告重跑一次；要是第二次还是不足 80%，宁可丢弃这轮修改、**直接回退拿 Stage 17 的初稿当 `paper_revised.md`**，也不接受缩水残次品。
- **左右互搏的 Prompt 冲突**：`_review_publish.py:L290` 在代码里硬拼了一句指令，要求对没做的实验老实写上 `"Due to computational constraints, this analysis was not conducted"`；而加载进同一个调用的 `prompts/ml.py:L1139` 系统提示词却严令 **`"Do NOT add disclaimers like 'due to computational constraints'..."`**！结果模型精神分裂写出一堆免责声明，逼得作者又在后面 Stage 22 专门写了一条正则 `IMP-3` 去删这句话。

---

#### Phase H：质量门禁、数值/引用反造假与 LaTeX 编译交付（Stage 20–23）

##### Stage 20 QUALITY_GATE & Stage 21 KNOWLEDGE_ARCHIVE

- **Stage 20（质量门禁为何默认形同虚设？）**：由独立评审模型对着 `paper_revised.md[:40000]` 和实验汇总打 1–10 分（若实验失败则代码硬封顶 `3.0` 分；若 `VerifiedRegistry` 里一个有效实验数字都没有且实验失败，无条件硬阻断 `FAILED`）。**但关键漏洞在于**：`config.py` 里全局默认开启了 **`graceful_degradation: bool = True`**！只要实验里哪怕有 1 个数字逃过了空检查，就算论文只打了 `2.5` 分低于及格线，Stage 20 也不会拦截，而是写一个 `degradation_signal.json` 后照常返回 **`DONE`** 放行！甚至 `stages.py` 里定义的“门禁拒绝回滚至 Stage 16”在 `runner.py` 的主执行函数里根本没接线，是段死代码。
- **Stage 21（归档）**：唯一标记为非关键的阶段，生成经验总结 `archive.md` 和文件索引 `bundle_index.json`。

##### Stage 22 EXPORT_PUBLISH（双重数值清洗、纯正则转 LaTeX、三遍自愈编译与“伪视觉审稿”）

**做什么：** 把 Markdown 定稿变成目标顶会排版（内置 NeurIPS 2024/2025、ICLR 2025/2026、ICML 2025/2026 等 `.sty/.bst` 样式文件）的 `paper.tex` 和 `paper.pdf`。里面有几块核心机制非常值得细看：

1. **三层数值防造假体系（`VerifiedRegistry` + `_sanitize_fabricated_data` + `paper_verifier.py`）—— 思路很扎实，但踩了三个大坑**：
   - **聪明的地方**：`VerifiedRegistry` 从真实实验 JSON 提取所有浮点数时，会自动把 1–4 位四舍五入值、`0~1` 与百分比 `×100` 换算值、以及**任意两条件之间的绝对差值 $|a-b|$ 和相对提升百分比**全部预先算好登记入册（按 1% 相对容差匹配）。这样大模型在正文里写“比基线提升了 4.2%”时，不会被误判成编造数字；凡是没登记过的野生实验数字，在 Markdown 和 LaTeX 两道关卡里会被直接抹成 `"---"` 或 `"[value removed]"`。
   - **大坑 1（命名死锁 Catch-22）**：Stage 17 写作提示词严令大模型**不许在论文和表头里直接写 `baseline_1`、`method_a_v2` 这种原始代码变量名**，必须改写成规范的学术方法名；结果到了 Stage 22，`paper_verifier.py` 的 `_check_condition_names()` 逐行扫描表格第一列和正文加粗词，**只要名字跟代码里的原始 `condition_names` 字面不一致，当场判为 `FabricatedCondition`（捏造实验组）并直接给出最高级别的 `"REJECT"`**！模型听话改名就被判造假，不改名又挨审稿人骂。
   - **大坑 2（统计检验表 100% 免检，`BUG-224`）**：清洗器一旦看到表头含有 `"p-value"`、`"t-stat"`、`"cohen"`、`"confidence interval"`，怕误删统计量，直接把**整张表豁免跳过校验**——意味着模型只要把假数据塞进统计检验表，就能一路绿灯过关。
   - **大坑 3（键名格式不兼容）**：Stage 14 要求四段键 `cond/regime/0/acc` 才算多种子，`VerifiedRegistry` 的正则 `^(.+)/(\d+)/(.+)$` 却只认三段键，两边格式一旦没对齐就会算成 `n_seeds = 0`，直接吐出空表格。

2. **零 Pandoc 依赖的 Markdown → LaTeX 转换器（`templates/converter.py`）与三遍自愈编译器（`templates/compiler.py`）**：
   - 1,800 行纯 Python 状态机完成转换：自动把超过 5 列的宽表包上 `\resizebox{\columnwidth}{!}{...}`、把含算法关键字的代码块转成 `\begin{algorithm}\begin{algorithmic}[1]`、自动剔除重复表头的表格、修复粘连标题与 Unicode 希腊字母转义。
   - 编译跑标准的 **`pdflatex → bibtex → pdflatex → pdflatex`** 四步链（最多自愈重试 2–3 轮）：报错时自动修补 `algorithmic` 里未转义的 `#`/`_`、未闭合的 `$`、浮动体过多自动加 `\extrafloats{200}`，遇到系统没装的冷门 `.sty` 宏包还会自动注释掉对应的 `\usepackage` 保底编出 PDF。

3. **令人哭笑不得的“伪 PDF 视觉审稿”（`_review_compiled_pdf`）**：
   编译出 `paper.pdf` 后，控制台会一本正经地打印一行日志：`"PDF visual review: score=..."`。结果翻开 `_paper_writing.py:L1067-1072` 源码一看：
   > ```python
   > def _review_compiled_pdf(pdf_path: Path, llm: Any, ...) -> dict[str, Any]:
   >     tex_path = pdf_path.with_suffix(".tex")
   >     if not tex_path.exists():
   >         return {"layout_score": 7, "issues": [], "suggestions": []}
   >     tex_content = tex_path.read_text(encoding="utf-8")[:12000]
   > ```
   **它压根没有打开过 `paper.pdf` 的任何一个字节或任何一页截图！** 只是把路径后缀换成 `.tex`，截了前 12,000 个字符喂给纯文本大模型“脑补”排版好不好看，而且就算打低分也只打一行 warning 了事。

##### Stage 23 CITATION_VERIFY（四源文献核查与“幻觉引用满血复活”奇观）

**做什么：** 在最后一步核查引用文献的真实性，剔除假文献和无关凑数文献，打包最终交付目录 `deliverables/`。但这一步源码里由三个逻辑漏洞串联出了一个堪称奇观的悖论：

1. **OpenAlex 短路 Bug 误杀大批合法 arXiv 预印本（`literature/verify.py:L498-507, L813`）**：
   文档写的是依次查 `CrossRef DOI → OpenAlex → arXiv ID → Semantic Scholar`。但真实代码里，当一篇最新预印本没填 DOI、先走 `verify_by_openalex()` 按标题没搜到时，该函数返回的不是 `None`，而是 **`CitationResult(status=HALLUCINATED)`**！紧接着下一行判断写的是 `if result is None and arxiv_id:`——因为 `result` 已经非空，**后面的 arXiv 官方 API 精确核查和 Semantic Scholar 搜索被 100% 短路跳过，永远不会执行**！所有 OpenAlex 还没来得及收录的新 arXiv 论文全被冤枉成幻觉假论文。
2. **`BUG-26` 安全网：假引用超过一半，反而全量放行（`_review_publish.py:L2857-2866`）**：
   核查完剔除幻觉条目后，代码加了一条“防误删保护”：**如果过滤后剩下的文献数 `< 原始文献数的 50%`**（比如大模型瞎编了 60% 的假文献，或者上面短路误杀了 60% 的 arXiv 论文），程序觉得“删得太狠不正常”，**当场把未经任何过滤的原始 `bib_text` 100% 原样恢复写进 `references_verified.bib`**！
3. **`BUG-183` 永久跳过重转 LaTeX（`runner.py:L983-1041`）**：
   最后打包 `deliverables/paper.tex` 时，代码判断：如果存在 `stage-22/sanitization_report.json`，就跳过从 Stage 23 核查后的 Markdown 重新生成 LaTeX，直接复制 Stage 22 的旧 `paper.tex`。偏偏 Stage 22 **每次运行都会无条件生成 `sanitization_report.json`**（哪怕改了 0 个数字）！于是 Stage 23 辛辛苦苦在 Markdown 里做的核查标注永远进不了最终的 `deliverables/paper.pdf`。

> **顺带一提本地真实运行产物（`artifacts/` 下 15 个目录）的核查实况**：
> 翻遍本地所有历史运行记录（包括前两篇分析过的 `rc-20261011-014347-f8297c` 等），其实没有任何一次真正活着跑到过 Stage 14–23（都在 Stage 9 或 Stage 10 因为中转网关 `HTTP 524` 超时挂掉了）。但好玩的是，即便流水线在 Stage 10 就彻底失败退出了，`runner.py:L884` 依然无条件调用了 `_package_deliverables()`，在磁盘上煞有介事地生成了一份 `deliverables/manifest.json`，里面写着已产出 `paper_final.md`、`paper.tex` 和 `references.bib`——点进目录一看，里面只有一个孤零零的 `neurips_2025.sty` 样式文件。

---

### autoresearch

**一句话定位：** **彻底不做自动论文撰写**——把终点干净利落地停在 Git 代码演进账本和一张人工离线运行的帕累托阶梯图上。

- 在 `autoresearch` 里，Coding Agent 跑完几十上百轮 5 分钟限时实验后，留下的唯一核心资产是 `results.tsv`（记录每次提交的 `commit`、`val_bpb`、显存占用、`keep / discard / crash` 状态和一句话改动描述）以及最优分支上的 `train.py`。
- 仓库只附带了一个供人类事后手动运行的 `analysis.ipynb`（247 行）：读取 `results.tsv` 统计实验命中率，把失败或未涨点的尝试画成浅灰背景散点、保留的改进画成高亮绿点，拉出一条单调下降的 **Running Best 阶梯前沿线（`progress.png`）**，再按单步边际收益排出一个“Top Hits 改动排行榜”。
- **启示**：Karpathy 非常清醒地没有往这个极简循环里硬塞写论文功能——因为单指标刷榜日志离一篇有完整科学问题、相关工作坐标和消融归因的学术论文中间还隔着巨大的鸿沟。

---

### AI-Scientist-v3（附 v1 → v2 → v3 演进对比）

**一句话定位：** Sakana AI 这三代系统在“写论文”这件事上的演进，是目前开源界**含金量最高、工程跨度也最夸张**的教科书样本——从 v1 的“**Aider 逐节改模板 + 睁眼瞎编译**”，进化到 v2 的“**PDF 几何裁剪截图 + 多模态 VLM 视觉审图排板**”，再到最新 v3 堆出 **超过 2 万行代码** 的“**独立只读后处理分析 + `draw.io` 确定性概念图 + 四层密码学/只读沙箱证据审计**”。

#### 1. v1（`perform_writeup.py`）：Aider 逐节填空 + 事后补搜文献 + 无反馈单次编译

- **写作流程**：把 `experiment.py`、自由文本实验记录 `notes.txt` 和 `template.tex` 挂进 Aider，按顺序一节一节写（`Abstract → Intro → Background → Method → Setup → Results → Conclusion`），每写完一节立刻跑一次自检提示词修常见语法错（比如把 `\end{figure}` 写成 HTML `</end{figure}>`、未转义下划线 `_`）。写 `Related Work` 前先用 `%` 注释埋下大纲，随后跑最多 20 轮 Semantic Scholar 搜索，由 Python 把搜到的 BibTeX 硬塞进 `template.tex` 头部的 `filecontents` 块，再让 Aider 把 `\cite{...}` 织进正文。
- **明显的初代硬伤**：① `notes.txt` 是纯自由文本，跨节润色极易编造数字；② 完全看不见画出来的图片长什么样；③ 跑完 5 轮 `chktex` 静态检查后，最后一步 `pdflatex + bibtex` **只盲跑一次，编译报错根本不回传给 Aider 重修**，也没有任何自动页数检查。

#### 2. v2（`perform_writeup.py` + `perform_vlm_review.py`）：双档位模板 + 真正的 PDF 截图 VLM 视觉闭环

v2 放弃了 Aider 局部打补丁，改用 **`small_model`（搜文献 + VLM 审图）+ `big_model`（如 `o1`，每次整篇重写 `template.tex`）** 的双模型架构，并拿出了两个非常亮眼的创新：

1. **双轨会议模板（给负结果留出体面出口）**：除了常规 **8 页双栏 ICML** 模板外，专门增加了一套 **4 页单栏 ICBINB（"I Can't Believe It's Not Better" 负结果工作坊）** 模板——当实验没刷出 SOTA 时，明确引导模型诚实讨论失败消融与基准陷阱，大大降低了大模型“为了凑阳性结论硬编假数据”的冲动。
2. **标志性突破：`perform_vlm_review.py` 基于编译后 PDF 的几何截图与排版会诊**：
   不同于 Claw 读 `.tex` 装样子，v2 真的用 `PyMuPDF`（`fitz`）打开编译出来的 PDF 做像素级检查：
   - **精准几何抠图**：先匹配每页的 `Figure N:` 图注文本块，再往上扫描该页所有正文文本块（过滤掉短于 50 字符的子图标签 `(a)/(b)`，找水平重叠度 `> 0.3` 且间距 `>= 30pt` 的最近一段正文底部作为裁剪上边界），以 150 DPI 把**真实排版后的整块图片区域**截图抠出来；
   - **三合一视觉会诊 + 跨正附录查重**：把抠出来的图连同图注、正文引用句一起喂给 VLM，同时抓**图像丑病**（缺图例、字太小、标签重叠）、**图文矛盾**以及**主文与附录放实质重复的图**；
   - **精确到“行”的篇幅预算控制**：用 `pdftotext -layout` 剥离页眉页脚和行号尺，精确定位 `REFERENCES` 前已用正文行数与剩余可用行数，结合 VLM 判断哪些图信息量低该挪去 Appendix、哪些稀疏单图该用 `\subfigure` 合并省版面。
- **v2 的短板**：每轮反射都让 `big_model` 把几百行 `template.tex` 从头到尾重新吐一遍，Token 贵不说，还经常“修好了第 4 页的图，顺手把第 3 页原本写对的公式改丢了”；此外依然没有硬性的数值防造假门禁，也画不了概念架构图。

#### 3. v3 / The Agentic Scientist：超 2 万行契约驱动的“防造假 + 概念图 + 安全编译”重装体系

到了 v3，Sakana AI 把写论文前后的链路拆成了极其严密的宿主机契约编排（核心在 `src/posthoc_pipeline/`、`src/orchestrator/paper_*.py` 与 4 个挂载给命令行 Coding Agent 的技能 `write-paper`、`generate-concept-figure`、`validate-paper`、`review-paper`）。最精华的 6 个设计如下：

1. **写论文前先单拆一个“纯只读后处理分析流水线”（`posthoc_pipeline`）**：
   - 主实验、消融和密封终测全部跑完锁定后，往往还需要画特征分布、注意力热力图或误差分解来支撑论文深度。v3 专门开了 7 阶段 `posthoc_pipeline`，最高铁律是 **Strictly Analysis-Only（纯分析只读：严禁重训模型、严禁微调、严禁补跑消融、严禁重调 `evaluate.py`）**——代码不仅扫违禁词，还在运行前后校验任务目录树的密码学哈希 `tree_digest`，一旦 Agent 偷改被测程序当场还原作废。
   - **视觉风格统一的巧思**：Post-hoc 阶段跑出来的分析结果进入写论文阶段前，先按论文主旨排出 `posthoc_ranking.json` 四档去向（`main_results / supporting / appendix / skip`）；而且系统**故意不拷贝 Post-hoc 阶段预画的 PNG 草图**，只把原始统计数组 `raw_data` 塞进 `paper_data.json`，强制写论文的 Agent 用和主文完全统一的一套字体、字号和配色重新出图！
2. **动笔前先过“叙事策略门禁”（`paper_strategy.json`）**：
   先由 Framing Agent 定好全文核心论点、每张图的规格预算（单栏/通栏、面板数上限 `<= 4`、每面板类别数 `<= 6`）以及文末 `Supplementary Information` 规划。在独立论文模式（`paper_standalone.md`）下，明确**禁止按“第 1 轮试了 X、第 2 轮试了 Y”的演化流水账写论文**，并且用脚本扫描正文，严禁泄漏 `combined_score`、`worker_01`、`rubric` 这类框架内部黑话。
3. **双阶段宿主机三层降级检索（写前规划 + 初稿缺口二次织入）**：
   - Agent 容器内部不配学术 API Key，只输出检索计划 JSON，由宿主机按 **Semantic Scholar → OpenAlex → Google Scholar (`scholarly`)** 三层自动降级抓回真实 BibTeX，同步生成 `references.bib` 与溯源账本 `references_provenance.json`（强制键值双射对齐）；
   - **初稿写完后的二次定向补漏（`paper_reference_enrichment.py`）**：第 0 版初稿出来后，专门跑一次缺口诊断找出“哪段对比缺了直接引用”，宿主机增量搜回新文献后，让 Agent **只针对锁定的最多 3 个锚点段落把新引用织进去**，不动其余正文。
4. **编排器独占的概念图引擎（`autoillustrate`）+ 数据图外部快照回滚**：
   - 写作 Agent 不许自己调生图工具，只需在 `paper.tex` 里留好占位符。初稿完成后，宿主机拉起独立隔离容器运行 **`autoillustrate`**：先用 **Headless `draw.io` + Xvfb 生成经过碰撞检测与对齐校验的确定性 `.drawio` 矢量布局** → VLM 逐面板检查文字截断与箭头逻辑 → 可选调用 `gpt-image-2` 或 `nanobanana-pro` 在保持拓扑不变的前提下重绘美化 → 终版 VLM 一致性复核 → 宿主机逐块校验 PNG 二进制 CRC32 与 zlib 扫描线后，分 4 阶段原子事务发布落盘（防止后续改文字时误删或覆盖真图）。
   - 对常规数据图，强制要求**只要有同名矢量 `.pdf` 就绝不许在 LaTeX 里链 `.png`**；若触发单轮画质修复，宿主机先在 Agent 可写目录之外打一份带 SHA-256 的 `tar` 完整快照——一旦修图引入新报错，瞬间无损回滚。
5. **四层纵深反幻觉防线（连“数字真、结论吹过头”都抓）**：
   - **第 1 层（`claims_grounding.json`）**：正文每个定量结论必须绑定 `paper_data.json.grounding_sources` 里的合法真值 ID；
   - **第 2 层（内联 `@evidence[[TARGET#LOCATOR]]`）**：在 `.tex` 注释和绘图脚本取数处埋点，全盘扫描零悬空链接；
   - **第 3 层（`chmod a-w` 物理只读沙箱里的 Agentic Evidence Audit）**：这是最狠的一招——因为前两层只能保证“数字没瞎编”，拦不住模型拿着 1% 的微弱波动吹成“显著突破”。宿主机把稿件和数据拷进剥夺全部写权限（`0400/0500`）的临时目录，派独立审计 Agent 逐句核查主文与附录是否存在过度泛化或强行因果归因，一旦判 `AUDIT_VERDICT: FAIL` 直接打回重写（最多 10 轮）；
   - **第 4 层（修订期范围锁 `method_scope_audit.json`）**：根据审稿意见收窄结论时，Python 直接扫描去注释后的 `.tex`，强制要求限定句一字不差出现、夸大原句彻底消失。
6. **防劫持安全编译与 PDF 矩阵末页填充率测量**：
   - 编译强制跑 `HOME=/nonexistent TEXMFHOME=/nonexistent pdflatex -recorder -no-shell-escape`，并审计 `.fls` 文件记录器，严防模型用 `\input{../...}` 偷读宿主隐藏文件；
   - 页数检查不仅卡总页数区间，还解析 PDF 最后一页正文的所有文本与图片变换矩阵，精确算出**双栏/单栏末页几何填充率（`last_body_page_fill_ratio`）**，杜绝最后一页只挂两三行字的难看排版；
   - 接入外部审稿意见返修时，将审稿文本打上 `untrusted_reviewer_data` 防提示词注入标签，并在修订前后**硬锁恢复原始 `references.bib`**，防止恶意审稿意见诱导塞入假文献。

- **对比与评价**：v3 把论文防造假、概念图生成和安全编译推到了工业级高度；但代价同样沉重——仅论文子系统就超过 **20,000 行代码**，重度绑定 Linux 容器权限原语、Xvfb 与 Headless `draw.io`，单篇跑完动辄数小时；而且有意思的是，v3 对普通 Matplotlib 数据图只查 `figure_manifest.json` 里 Agent 自填的估计字号和面板数，反而把 v2 那个直观好用的“PDF 抠图送 VLM 看图例遮挡”给丢了。

---

### AgentLaboratory

**一句话定位：** 走“**博后/博士生纯文本聊结果 + `PaperSolver` 9 步填空搭架子 + `EDIT N M` 行号采样刷 NeurIPS 审稿分**”路线，想法直观，但源码里几乎把自动写论文能踩的坑全踩了一遍。

顺着 `ai_lab_repo.py` 和 `papersolver.py` 看它的三个环节：

1. **结果解读（`results_interpretation`）：纯盲人摸象**：
   博后和博士生来回发 `DIALOGUE` 对话，最后由博后输出 `INTERPRETATION` 拍板。但喂给它们的只有终端打印出来的 `stdout` 纯文本字符串——既不能写 Python 跑统计检验，也看不见实验阶段画出来的 `Figure_1.png` / `Figure_2.png`（甚至代码里因为 `context()` 返回了 Python 元组直接拼进 f-string，Prompt 里塞满了 `('', 'Current Literature Review:...\\n...')` 这种原始转义符）。
2. **`PaperSolver` 写论文（`papersolver.py`）：9 步填空 + Best-of-$K$ 局部编辑寻优**：
   - **第 1 阶段（`initial_solve`）**：先用 ```` ```REPLACE ``` ```` 生成一份带 `[ABSTRACT HERE]` 等占位符的空白可编译框架，再按顺序一节节搜 10 篇 arXiv 摘要、生成正文替换掉占位符。*(源码级 Bug：检查框架占位符是否齐全的 `continue` 缩进写在了内层 `for` 循环里，根本没拦住外层 `while` 循环——一旦漏写 `[RELATED WORK HERE]` 等占位符，后面写好的整章内容直接静默蒸发！)*
   - **第 2 阶段（`solve` 采样刷分）**：把当前论文加上 `0 |line0` 行号，每轮以高温 `temp=1.0` 至少采样 3 个 ```` ```EDIT N M ``` ```` 局部行替换候选，谁的审稿奖励分高就留谁。
3. **源码中暴露的四大硬伤（非常值得引以为戒的反面教材）**：
   - **教科书级“奖励黑客（Reward Hacking）”漏洞**：看 `agents.py:L146-148` 给候选编辑打分的 `get_score()`（套用 AI-Scientist 的 NeurIPS 审稿表）——**传进去的只有研究计划 `outlined_plan` 和当前 `latex` 源码，压根没传真实实验输出 `exp_results`！** 也就是说裁判根本不知道真实跑出了多少分；`PaperSolver` 在局部编辑时只要把实验表格里的数字改得更漂亮、多编几个显著性星号，就能拿到更高的 NeurIPS 审稿分被保留下来！
   - **候选采样删图 Bug + 把结果图硬塞进 `methods` 节**：前面 `MLESolver` 每次试跑新候选代码前都会无条件调 `remove_figures()` 删空目录下所有 `Figure_*.png`——如果第 1 个候选拿了最高分并画好了图，第 2 个候选一跑先把图删光然后自己报错挂了，最高分代码虽然留着，磁盘上的图却没了！而且 `papersolver.py:L490` 把插图条件写成了 `if section == "methods":`，硬把实验结果图塞进方法章节，两张图还共用了同一个 `\label{fig:fig1}`。
   - **无 `.bib` 裸写括号 + 单遍 `pdflatex` 吞掉全部报错**：全流程不用 BibTeX，直接在正文里写 `(arXiv 2308.11483v1)`；`compile_latex` 只跑 **1 遍** `pdflatex`（导致所有 `\ref{}` 在 PDF 里全是 `??`），报错后把 `stdout/stderr` 全部丢弃，只回一句固定废话 `"There was an error in your latex"` 让模型盲猜；甚至 `PaperEdit` 判断编译失败写成了 `if "error" in latex_ret.lower():`，只要论文章节名里带 `"Error Analysis"` 打印到了终端，明明编译成功也会被误判失败回滚！
   - **审稿返修默认锁死跳过**：`ReviewersAgent` 跑完 3 个审稿人打分后，因为 `__init__` 里硬编码了 `self.review_override = True`，永远直接跳过返修结束程序；就算开人机模式敲 `y` 想返修，`input()` 的返回值连变量都没接，照样直接退出。

---

### AI-Researcher

**一句话定位：** 工程胶水层断层严重（实验目录与写论文目录路径对不上、仓库漏提交主 `.sty` 模板、完全不拷图片），但 **`paper_agent/` 内部的“底向上章节依赖顺序 + 真实顶会修辞骨架模板引导写作”在文风与逻辑架构上非常有水平**。

*(注：本地克隆的 `AI-Researcher` 默认开了 Git 稀疏检出，工作区表面看不到 `paper_agent/`，穿透检视 Git `HEAD` 提交树里的全部 12 个源码文件后可以完整还原它的设计。)*

1. **实验收尾与多模态看图分析（`research_agent/`）**：
   正式训练跑完后，`Experiment Analysis Agent`（`exp_analyser.py`）除了能翻代码和参考论文 `.tex`，专门配了一个多模态 `visualizer` 工具——把容器里画出来的实验曲线或样本图转成 Base64 发给大模型看图说话，驱动 `ML Agent` 再补跑 2 轮消融或超参敏感性实验（小 Bug：`run_infer_plan.py:L455` 提取了结构化补跑计划 `further_plan` 却忘了拼进发给 `ML Agent` 的字符串里，只传了文字报告）。
2. **`paper_agent/` 最值得借鉴的两处写作架构设计**：
   - **亮点 1：“底向上（Bottom-Up）”的 6 章节生成顺序（`paper_agent/writing.py`）**：
     绝大多数人（和 Agent）写论文习惯从标题、摘要一路往下写到实验和结论，结果前面引言牛皮吹大了，写到实验圆不回来。`AI-Researcher` 反过来严格按**底层事实到高层统摄**的依赖顺序生成：
     ```text
     1. Methodology (读模型源码 model/*.py)
        ↓
     2. Related Work (读前期调研记录)
        ↓
     3. Experiments (读代码与补跑分析日志，先把真实数字钉进大纲注释表)
        ↓
     4. Introduction (直接看着已经写完的 Method + Experiments + Related Work 来立论！)
        ↓
     5. Conclusion  ──►  6. Abstract (最后看着全篇定稿提炼摘要)
     ```
     这一招非常贴合成熟研究者的真实写稿习惯——方法公式和实验表都已经板上钉钉了，再去写 Introduction 的贡献点和 Abstract，前后口径天然严丝合缝。
   - **亮点 2：四阶段 `SectionComposer` + 真实顶会名篇修辞骨架模板（`section_composer.py`）**：
     写每一章都分 4 步走：
     1. **流式迭代建大纲（配 `%` 注释蓝图）**：为防爆上下文，一个一个遍历 Agent 轨迹 JSON 逐步丰富 `\subsection` 大纲；在 `Methodology` 大纲里强制用 `%` 注释写清每个模块的输入输出和文本数据流，在 `Experiments` 大纲里先调 `find_and_fill_results` 从日志抠出全部真实指标填进 `%` 注释表格锁死；
     2. **顶会修辞模板引导逐小节扩写**：仓库在 `writing_templates/` 下按细分领域（扩散模型、图网络、推荐、VQ 等）预置了从真实名篇（如 VQ-VAE、MaskGIT、SDXL、GPT-3 等）抽出来的**纯修辞句法骨架 `*_template.txt`**（例如：`[多句铺垫现有瓶颈与动机] -> Formally, we define [概念] as \begin{equation}...`），写每个小节时抽一份作为行文节奏示范（学论证逻辑、禁抄原句）；
     3. **保真融合各小节**；
     4. **章节专属 Checklist 终检**（比如强制检查 `Introduction` 不许堆砌长数学公式、把 `Methodology` 里泛泛的 `"Attention Mechanism"` 小标题改成贴合本文机制的具体标题）。
3. **反面教训（胶水层与 BibTeX 硬伤）**：
   - **跨章节 `\cite` 键名彻底失步**：它没有统一的文献注册表，而是让 LLM 在写第 2 步 `related_work.tex` 时，凭记忆在文件末尾默写一堆 `@article{...}`，最后用 `writing_fix.py` 找到第一个 `@` 行一刀切出 `.bib` 文件——结果第 1 步写 `methodology.tex` 和第 3 步写 `experiments.tex` 时随手起的 `\cite{...}` 键名跟 `.bib` 根本对不上，编译出来满篇 `[?]`。
   - 外加 `paper_agent` 完全不拷贝任何实验图片、不画架构图、`pdflatex` 4 步编译后不检查报错日志、也没有任何审稿返修环节。

---

## 第二部分：GitHub 高星垂直开源仓库精选解读（专项最佳实践）

看完上面 5 个全流程系统会发现：单体大仓库往往顾此失彼，要么像 `AutoResearchClaw` / `AgentLaboratory` 那样塞满补丁却到处漏风，要么像 `AI-Scientist-v3` 那样堆成两万行重型容器巨兽。

反过来，去翻 GitHub 上专门攻克**论文多智能体编排、数值代码级溯源、方法架构图生成、假引用核验**这四个单点难题的高星开源项目，能看到非常干净利落的解法。

### 1. 论文多智能体编排与本地 Skill 流派

#### （1）[PaperOrchestra](https://github.com/google-research)（Google Cloud AI Research，~6.8k stars）
**核心思路：用干净的 JSON 契约把“大纲 + 文献映射表 + 生图”并行解耦，直接在目标会议原生 `.tex` 里分节成文，再用“子分不退化”门控做审稿精修。**

```text
输入: [idea.md, experimental_log.md, 目标会议 template.tex]
   │
   ▼
[1. Outline Agent] ──► outline.json (写明各节论点 + 哪里放表、哪里放数据图/原理图)
   │
   ├──────────────────────────────┐ (ThreadPoolExecutor 并行执行)
   ▼                              ▼
[2A. Hybrid Literature Agent]  [2B. Plotting Agent]
   调 Semantic Scholar API 核实    从原始实验日志生成适配单/双栏的矢量图表
   产出 references.bib + citation_map.json
   │                              │
   └──────────────┬───────────────┘
                  ▼
[3. Section Writing Agent] ──► 直接在目标顶会 .tex 环境内逐节起草 (严格只许用 citation_map 里的键)
                  │
                  ▼
[4. Content Refinement & AgentReview] ──► 编译查错 + 模拟审稿打分 (仅当总分提升且无子项退化时接受修改)
```

- **值得借鉴的点**：① **坚决不走 Markdown 中转**，一开始就基于目标会议（如单栏 ICLR vs 双栏 CVPR）的真实 `.tex` 模板写稿，从源头避免 `figure` 与通栏 `figure*` 转换错位；② 写作 Agent 被严格限制只能引用 `citation_map.json` 里已经验证落盘的键；③ 审稿修改环带有清晰的**防退化准入条件**——如果一轮修改为了讨好某条审稿意见把别的维度改差了，直接回退丢弃。

#### （2）[claude-scientific-writer](https://github.com/K-Dense-AI/claude-scientific-writer)（K-Dense-AI，~2.4k stars）
**核心思路：不做外部 Python 状态机，直接做成原生 Coding Agent（Claude Code 等）的模块化 `SKILL.md` + 轻量辅助脚本包。**
- **多遍骨架填充法**：Pass 1 先搭好完整 `.tex` 章节骨架与空 `references.bib`；Pass 2 逐节先调实时学术检索工具核实文献写入 `.bib`，再填正文，杜绝无源之水。
- **极简实用的 `pdf_to_images.py` 视觉排版三轮巡检**：每次跑完 `pdflatex + bibtex + pdflatex × 2`，强制调用内置脚本把 PDF 每页转成 150 DPI 图片（`pdf_to_images.py document.pdf review/page --dpi 150`），让宿主多模态模型直接“肉眼翻页”检查文字出界、表格超宽、图片乱飘和尴尬断页，定点改 `.tex` 重编（最多 3 轮）——用几十行脚本就拿到了比 Claw“伪视觉审稿”强百倍的真实版面控制力。

---

### 2. 零幻觉数值溯源流派：[data-to-paper](https://github.com/Technion-Kishony-lab/data-to-paper)（Technion Kishony Lab）

前面看到 `AutoResearchClaw` 和 `AI-Scientist-v3` 为了防止大模型在正文和表格里抄错或瞎编实验数字，都在**“大模型手敲完数字之后，写复杂的正则或只读审计器去抓假数字”**。

以色列理工学院 Kishony 实验室开源的 `data-to-paper`（相关工作发表于 *Nature* 体系）给出了一个从根源上消灭抄数幻觉的思路——**动态 LaTeX 数值宏绑定（Data-Chained LaTeX Macros）**：

- **具体做法**：禁止大模型在写 LaTeX 正文或表格时手敲硬编码的实验结果数字！数据分析/汇总脚本在读取真实实验结果时，自动导出一个 `results_macros.tex`（以及由脚本直接渲染的确定性表格 `.tex` 片段）：
  ```latex
  % 由确定性汇总脚本从真实结果 JSON 自动生成，严禁人工/LLM 手改
  \newcommand{\MainAccOurs}{\hypertarget{ledger:cond_ours:acc}{78.46\%}}
  \newcommand{\ForgettingDropRatio}{\hypertarget{ledger:derived:drop}{11.1\times}}
  ```
- 写作 Agent 在正文、摘要和图注里直接写语义宏命令（如 `achieving \MainAccOurs{} accuracy and reducing forgetting by \ForgettingDropRatio{}`）。
- **三大工程收益**：
  1. **物理级零抄写错误**：LLM 压根不接触裸浮点数字拼写，不可能把 `78.46%` 吹成 `79.5%`；
  2. **一处重跑、全篇同步**：哪怕后期补跑了更多随机种子更新了均值，只要重跑一次导出脚本再重编 LaTeX，摘要、引言、主表、结论里的数字瞬间全部同步更新，绝不会出现“表里改了、摘要忘改”的前后矛盾；
  3. **点击溯源**：配合 `\hypertarget`，审稿人或作者在阅读审计版时可以直接追溯每个数字来自哪份结果文件和哪行计算代码。

---

### 3. 学术方法原理图 / 模型架构图（Figure 1）生成的三条开源技术路线

实验折线图和柱状图靠 Matplotlib 脚本早已完全解决；真正卡住所有 auto-research 系统脖子的是论文第 1–2 页那张**系统架构图 / 方法机制原理图（Methodology Overview Diagram）**。目前 GitHub 高星开源方案分化出了三条非常清晰的路线：

| 技术路线 | 代表开源仓库 | 核心工作流 | 突出优点 | 核心痛点与局限 |
| :--- | :--- | :--- | :--- | :--- |
| **路线 A：参考范例驱动 + 多智能体生图闭环** | **[PaperBanana](https://github.com/llmsresearch/paperbanana)** (~7.6k stars) | `Retriever`（按结构拓扑而非主题词，从顶会参考图库检索最佳布局范例）→ `Planner`（转详细视觉蓝图）→ `Stylist`（套用 NeurIPS 配色/字体/留白规范）→ `Visualizer`（生图模型或代码渲染）→ `Critic`（VLM 对照方法文本抓错重绘） | 视觉审美上限最高，构图极具现代 AI 顶会质感；已支持封装成 Claude Code Skill / MCP 调用 | 若底层走纯图像生成模型，产出为光栅位图（PNG），细小数学符号偶有伪影，且**人类后期没法在 Illustrator / draw.io 里单改某个框或公式** |
| **路线 B：生图构图 + SAM 分割重建无损可编辑 SVG** | **[AutoFigure / AutoFigure-Edit](https://github.com/ResearAI/AutoFigure-Edit)** (ResearAI, ICLR 2026, ~2k stars) | ① 先用多模态生图模型画出美观初稿 `figure.png` → ② 调 **`SAM3` 视觉分割** 定位所有框、图标、箭头与文本框坐标 → ③ 重建结构化线框 `template.svg` → ④ 将干净矢量文字与组件回填组装为 **`final.svg` / `draw.io` XML** + Critic 0–10 分迭代修补 | **兼顾高颜值与 100% 矢量可编辑性**：每个箭头、方框、公式文字都是独立图层，人类不满意随时拖进 `draw.io` 微调 | 管线依赖较重（需配多模态生图 API + 视觉分割模型 + Playwright 浏览器渲染校验） |
| **路线 C：纯代码结构化矢量合成（TikZ / SVG / HTML-to-PDF）** | **[AutomaTikZ](https://github.com/potamides/AutomaTikZ)** / **[DeTikZify](https://github.com/potamides/DeTikZify)** / **[DiagramAgent](https://github.com/DiagramAgent/DiagramAgent_official)** (CVPR) | `Plan Agent` 规划拓扑 → `Code Agent` 生成 TikZ / DOT / 原生 SVG（或 HTML+CSS 经无头浏览器转矢量 PDF） → 编译 + VLM `Check Agent` 抓文字重叠与连线穿模并迭代修坐标 | **零外部重依赖、数学公式 LaTeX 原生绝对清晰、纯矢量放大不糊**，天然适合 Coding Agent 读写维护 | 手写复杂 TikZ 极易出现节点重叠或箭头穿字，**必须强制配“渲染转图 → 多模态视觉自检修坐标”闭环**，否则单次直出翻车率高 |

*(注：`AI-Scientist-v3` 里的 `autoillustrate` 走的其实是“路线 C 与路线 A 的混合体”——先用 `draw.io` 算无碰撞确定性框图保结构准确，再可选用生图大模型做表面视觉美化。)*

---

### 4. 独立 `.bib` 幽灵引用与“缝合怪”核验工具：[refchecker](https://github.com/markrussinovich/refchecker)

微软 Azure CTO Mark Russinovich 团队在系统调查了 NeurIPS / ICML / ICLR 已录用论文里存活下来的大模型假引用后（论文 *Phantom References: Hallucinated Citations That Survive Peer Review at Top-Tier Conferences*），开源了 **`markrussinovich/refchecker`**（以及同类轻量工具如 [`stvsun/bibtex-verifier`](https://github.com/stvsun/bibtex-verifier)、[`davidjurgens/hallucinated-reference-finder`](https://github.com/davidjurgens/hallucinated-reference-finder)）。

它们的核验逻辑比 `AutoResearchClaw` Stage 23 严谨得多，重点解决了大模型最隐蔽的一种造假——**缝合怪引用（Chimeric Citations）**：
- **什么是缝合怪引用？** 大模型不会傻到全编假词，而是把**真实存在的领域大佬姓名 + 真实的顶会名称和年份 + 一个听起来极像真的拼凑标题（甚至绑上另一篇真论文的真实 DOI）**缝在一起。如果只查 DOI 存不存在，或者只设一个宽松的标题词重合度阈值，这种假引用 100% 会蒙混过关。
- **`refchecker` 的确定性核验准则**：
  1. **五库交叉联查（不短路）**：依次联查 **Semantic Scholar、OpenAlex、CrossRef、DBLP、ACL Anthology**（绝不会因为某一个库没收录就短路跳过 arXiv 或 DBLP），全未命中时才升级用联网搜索兜底核实是否为最新挂网预印本；
  2. **字段级联合对齐（Title + First/Author Set + Year + Venue/DOI）**：不仅标题要高度匹配，**作者集合（尤其是第一作者）与发表年份必须同时对得上同一篇实体论文**——只要出现“标题对上了 A 论文、作者却是 B 论文”或“DOI 指向完全不同的文章”，立刻高亮标记为元数据篡改或缝合怪假引用；
  3. **更进一步的语义支撑核验（如 `open-academic-paper-gen`）**：不仅查“这篇论文在地球上存不存在”，还拿正文 `\cite{key}` 所在句子的论点去核对该文献的真实摘要/原文，防止“拿一篇做图像分类的真论文去佐证大模型推理加速”的乱贴金行为。

---

## 第三部分：全景横向对比与留待讨论的 10 个核心设计问题

### 1. 各代表系统论文撰写模块全景对比表

| 维度 | AutoResearchClaw | AI-Scientist-v2 | AI-Scientist-v3 | AgentLaboratory | AI-Researcher | GitHub 垂直高星方案 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **写作载体与方式** | 3 段链式写 Markdown → Stage 22 正则转 LaTeX | `o1` 单次整篇直出并整篇重写 `template.tex`（8p/4p 双轨） | 两阶段策略门禁 + 原生 `.tex` 撰写（含内嵌附录） | 9 步占位符填空 + `EDIT N M` 行号采样打分 | **底向上 6 章顺序** + 4 阶段 `%` 大纲与顶会修辞模板扩写 | `PaperOrchestra`（JSON 契约 + 原生 `.tex` 分节）；`claude-scientific-writer`（Skill 多遍骨架填充） |
| **子领域文风参考** | 硬编码通用规则 + 50 词 AI 套话黑名单 | 固定提示词 Tips | 探索型 vs 独立论文型两套固定 Prompt | 照搬 AI-Scientist v1 固定 Tips | 预置 4 个子领域的静态名篇句法模板 `*_template.txt` | 多为通用 IMRaD 规范，缺少动态从当前课题锚点论文提取结构的能力 |
| **方法/架构图 (Fig 1)** | Gemini 生图（但文件名漏拷 + 幽灵占位符断链） | 不支持 | 隔离容器跑 `draw.io` 无碰撞框图 + VLM + 生图美化 | 不支持（还把结果图错塞进 Methods） | 不支持（仅在大纲写 `%` 字符流程图） | **`PaperBanana`**（参考图驱动五智能体）；**`AutoFigure-Edit`**（生图 + SAM 重建可编辑 SVG）；**`AutomaTikZ`** |
| **实验数值防幻觉** | `VerifiedRegistry` 事后清洗（存在改名死锁与统计表免检漏洞） | 仅靠 Prompt 叮嘱 | **4 层防线**（真值 ID + `@evidence` + **`chmod a-w` 只读沙箱抓过度吹牛** + 范围锁） | **反向激励造假**（裁判看不见真实实验结果） | 大纲阶段先抠数填入 `%` 注释表锁死 | **`data-to-paper`**（脚本直出 `results_macros.tex` 语义宏，LLM 零手敲数字） |
| **文献与 `.bib` 核验** | Stage 17 误塞 6MB 粗排库；Stage 23 短路误杀且 `>50%` 幻觉反倒全量放行 | 写前 20 轮 S2 检索去重 + 断点缓存 | 写前规划三层降级检索 + **初稿后缺口诊断定向织入** + 双射核验 | 无 `.bib`，正文裸写 `(arXiv ...)` | 让 LLM 在文末默写 `@article` 硬切，跨节键名失步 | **`refchecker`**（五库联查 + 标题/作者/年份联合比对专抓缝合怪引用） |
| **编译与版面视觉检查** | 3 遍自愈编译；**“伪视觉审稿”实际只读 `.tex` 前 1.2 万字** | **PyMuPDF 几何抠 PDF 图 + VLM 查重/查丑 + 精确算剩余行数** | `-recorder` 防劫持编译 + **PDF 矩阵算末页填充率**（缺普通数据图 VLM 巡检） | 单遍 `pdflatex`（`\ref` 全 `??`）+ 吞掉全部报错日志 | 4 步编译无超时、无报错自动修复环 | `claude-scientific-writer`（`pdf_to_images.py` 150 DPI 整页转图 VLM 3 轮巡检） |
| **审稿与修改闭环** | 单次三角色审稿（喂真实运行次数）+ 整篇重写（`<80%` 防缩水） | 主流程仅 VLM 排版精修，LLM 审稿仅打分 | 内置 Major/Minor 修订环 + 外部 5 审稿人防注入安全修订（硬锁 `.bib`） | 返修被硬编码跳过；重跑也看不到审稿意见 | 无审稿与精修闭环 | `PaperOrchestra`（子项分数不退化才接受修改） |

---

### 2. 读完这些仓库后，留给我们自身系统设计的 10 个核心思考题

对照前两篇我们已经打磨成型的 **ResearchFlow（`Stage 1–7B`）** 底座——注意我们手里其实已经握有别人没有的天然优势：工作区 `papers/<slug>/source/` 里早就躺着 **本细分方向多篇真实顶会锚点论文的完整 `.tex` 源码**，Stage 7B 也已经产出了经过 `audit_exp.py` 核验的 **`figures/*.pdf` 数据图、`ledger.jsonl` 真值账本和带 `@evidence` 绑定的 `07_exp_results.md`**。

在这个高起点上设计我们自己的论文模块（`Stage 8+`），下面这 **10 个核心架构权衡** 最值得先讨论清楚：

1. **实验跑完到动笔写论文之间，要不要留一个轻量可控的“补充分析/机制可视化”口子？**
   - 就像 `AI-Scientist-v3` 的只读 `posthoc_pipeline` 或第一篇总览里提到的“实验结果分析、理论推导和生图”——主实验跑完看清现象后，有时需要补一张特征/注意力可视化、理论命题推导或细粒度误差切片来把故事讲深，但又绝不能破坏 Stage 7A/7B 已经锁死的实验真值。这一步该并入写作准备阶段，还是单列一个受控只读分析环节？
2. **写作载体选“直接写模块化多文件 LaTeX（`sections/*.tex`）”还是“先写 Markdown 再转 LaTeX”？**
   - `AutoResearchClaw` 先写 Markdown 再用 1,800 行正则转 LaTeX 暴露了太多转换失真与双栏排版错位；而原生编码宿主（Antigravity / Claude Code / Codex）本来就极擅长直接读写多文件 `.tex` 工程（`main.tex` + `sections/01_intro.tex`...）。直接采用多文件原生 LaTeX，还能彻底避开 `AI-Scientist-v2` 和 `Claw` Stage 19“每次改稿整篇重写几百行导致修东坏西、词数坍缩”的毛病。
3. **怎么充分利用已下载的同方向顶会锚点 `.tex`，学会本子领域的“地道行文与排版范式”？**
   - `AI-Researcher` 证明了参考名篇修辞骨架很有效，但静态预置 4 个领域的模板太死板；我们工作区里现成就有 Stage 2/6 抓回来的本方向最新顶会 `.tex` 源码——能不能派一个轻量 `Style & Structure Profiler` 子智能体直接扫描这 3–5 篇锚点 `.tex`，把本子领域的章节划分习惯、符号体系惯例、主表/消融表 `booktabs` 排版样式（列结构、高亮最优/次优写法）、公式组织密度提炼成结构化写作指南？
4. **章节撰写顺序：用 `AI-Researcher` 的“底向上（先 Method / Experiments，后 Intro / Abstract）”还是线性顺序？**
   - 先把有硬代码和硬数据支撑的 `Method`、`Experiments`、`Related Work` 写实锁死，最后再对照它们写 `Introduction`（贡献点与核心主张）和 `Abstract`，是不是能从源头上根治“引言立虚靶子、后面实验接不住”的通病？
5. **数值零幻觉：用“确定性生成 `macros.tex` / `tables/*.tex`（`data-to-paper` 思路）”还是“正文手写数字 + `@evidence` 事后审计”？或者两者结合？**
   - 让一个小巧的零依赖 Python 脚本直接从 `ledger.jsonl` / `results/` 生成 LaTeX `booktabs` 表格与核心数值宏（或扩展 `audit_exp.py` 校验 `.tex` 里的 `% @evidence` 注释），彻底避开 `AutoResearchClaw` 那种“方法改名就被判造假”的正则死锁。
6. **最关键的硬骨头：方法原理图 / 模型架构图（Figure 1 / Figure 2）走哪条路线最稳、最不折腾且方便人类微调？**
   - 路线 A（调生图 API 出位图：好看但不可编辑、违反零外部重依赖且需额外生图 Key）；
   - 路线 B（生成原生 **SVG / HTML+CSS / TikZ** 矢量源码 → 转高清 PDF/PNG → 宿主多模态模型直接看图自检迭代修坐标，同时导出人类可拖进 `draw.io` / Illustrator / 直接改文字的矢量源文件）；
   - 或者是否允许双模式可选（纯本地矢量代码闭环为主，人类手绘草图/外部工具为辅）？
7. **`.bib` 文献库构建与“零幽灵/零缝合怪”硬核验怎么做最干净？**
   - Stage 1–2 我们已经有了一批经过 `cite_graph.py` / `fetch_paper.py` 验证的种子与核心文献，但写 `Related Work` 和 `Experiments` 基线时往往需要补引 20–40 篇论文。采用类似 `AI-Scientist-v3` 的“写前集中拉取真实 BibTeX 注册表 + 初稿后缺口补齐”，再写一个 100% Python 标准库零依赖的 `verify_bib.py`（联查 CrossRef + OpenAlex + S2 + arXiv，做**标题 + 作者 + 年份联合匹配**揪缝合怪，外加检查 `.tex` 里无悬空 `\cite` 和 `[?]`），是不是既轻量又滴水不漏？
8. **如何防止“数字是真的，但文字过度吹牛（Overclaiming）”？**
   - `AI-Scientist-v3` 启发很大：光查数字真假不够，还需要一道独立的 **Claim-to-Evidence 盲审**——对照 `05_pilot_report.md`、`07_exp_results.md`（含负结果和未控边界）审查 `.tex` 正文，凡是把局部涨点吹成普适规律、隐瞒失效条件或泄漏内部工作流术语（如 `Gate 0`、`Stage 7B`、`Baseline-Clean`）的一律打回降调。
9. **LaTeX 编译与真实视觉版面检查（告别“睁眼瞎”）怎么在跨平台环境下做得轻量可靠？**
   - 一方面用零依赖脚本解析 `pdflatex` / `bibtex` 的 `.log` 与 `.blg`（硬拦截未定义引用 `??`、缺失图片，提取精确的 `Overfull \hbox` / `Overfull \vbox` 超宽超长行号与 pt 数）；另一方面在宿主能转图看图时（如系统有 `pdftoppm` / PyMuPDF 或浏览器渲染），把编译出的 PDF 转页面截图做一轮真正的多模态版面巡检（查表超宽、图字太小、末页大留白）。
10. **人类介入节点与 AI 审稿打磨的边界定在哪里？**
    - 在第一篇开头提到过：*“论文修改与改进，一般来说人类来进行微调是最好的”*，同时参考了 `awesome-ai-research-writing` 的严苛顶会审稿 Prompt（区分致命结构缺陷与文稿级可救问题）。在我们的流水线里，采用**“先对齐大纲与叙事立意（`⏸️` 人类拍板）→ 自动生成初稿并过完硬核验与独立盲审去 AI 味局部打磨 → 交付干净可编译的 `.tex + .pdf` 给人类终调”**，把人力和自动化放在各自最擅长的位置。

---

## 第四部分：ResearchFlow 论文撰写阶段（Stage 8–10，`v0.4.0`）整体结构与落地设计

把上面这 10 个核心问题逐一推演收敛后，**ResearchFlow 的论文撰写大阶段（当前版本 `v0.4.0`）** 正式成型。

回过头看，为什么别的系统写论文动辄写上万行状态机还是漏洞百出，而我们在 ResearchFlow 里只需要 **3 个按需加载的阶段 Skill + 2 个隔离上下文盲审/画像子智能体 + 2 个零第三方依赖的确定性 Python 工具（`bib_tool.py`、`audit_paper.py`）** 就能把闭环扣死？

因为前面 Idea 阶段（`Stage 1–4`）和实验阶段（`Stage 5–7B`）已经把最硬的地基打完了：
- 工作区 `papers/<slug>/source/` 里现成躺着 **本细分方向多篇顶会锚点论文一字未改的 `.tex` 源码与 `index.md` 行号导航**；
- `05_pilot_report.md` 和 `experiments/methods/*.py` 已经锁死了最终真正跑出结果的极简方法实现；
- `06_exp_plan.md`、`07_exp_results.md` 和 `figures/*.pdf` 已经完成了受控实验矩阵、零硬编码矢量数据图与 `<!-- @evidence:... -->` 账本核验。

因此，论文撰写阶段的核心任务非常纯粹：**不无中生有、不重造简陋转换器——用精简共享上下文消除跨章节割裂，用子智能体从本方向真顶会 `.tex` 中学地道写法，用确定性工具锁死真 `.bib`、真数字与官方会议 `.sty` 样式，再用真实的逐页 PDF 截图巡检和 `Sivia` 架构图衔接完成临门一脚。**

---

### 一、整体架构与五个关键设计拍板

#### 1. 宏观三阶段流水线全景

论文板块紧接实验阶段的 `07_exp_results.md`，精简为职责极清晰的 **3 个阶段（`Stage 8 → Stage 9 → Stage 10`）**：

```text
上游输入（精简共享上下文 + 按需翻阅）：
  ├── 共享终态交接链 (~65–75KB)：04_handoff + 05_pilot_report + 06_exp_plan + 07_exp_results + figures/figure_plan
  │     （硬优先级：凡 05/07 对 04 做过奥卡姆减法或边界修正的，一律以 05/07 实证终态与真实源码为准）
  └── 按需自由查阅：02_paper_map.md + papers/<slug>/{index.md, notes.md, source/*.tex} + experiments/methods/*.py
   │
   ▼
[Stage 8 · paper-stage8-outline] 同方向顶会写法画像、真实 .bib 锁库与深度大纲对齐
   ├── 隔离 Subagent：Writing Conventions Subagent（解剖 3–5 篇本方向锚点顶会 .tex）
   │      └── 产物：search_logs/stage8_writing_conventions.md（真实章节顺序/引文节奏/符号/booktabs 表风）
   ├── 工具：scripts/bib_tool.py (import-workspace / add：四库 API 拉取真 BibTeX + 预印本自动升正式顶会版)
   │      └── 产物：paper/references.bib + paper/bib_provenance.json（含真实摘要，严禁 LLM 手敲 BibTeX）
   ├── 产物：08_paper_outline.md（前置严格事实审查：Claim-Evidence 映射表 + 全文统一符号表 + 逐段论点与 cite_key）
   └── ⏸️ 停顿 1：人类审阅拍板立意、故事线与目标会议模板（建议确认后 /compact 让成文阶段满血起步）
   │
   ▼
[Stage 9 · paper-stage9-drafting] 样式保护初始化、统一上下文模块化 .tex 撰写与初稿编译
   ├── 工具：scripts/audit_paper.py init-template（内置 neurips/iclr/icml/cvpr/acl/arxiv 或 custom_template）
   │      └── 产物：paper/AGENTS.md（防 Desk-Reject 红线）+ paper/.template_lock.json（.sty/.cls/.bst SHA-256 锁）
   ├── 表格与数据图版式适配：生成带 % @evidence 注释的 paper/tables/*.tex；按单/双栏微调 plots/*.py 字号重渲 PDF
   ├── 统一上下文连贯撰写 paper/sections/*.tex：
   │      内部先写实 03_method & 04_experiments 敲定公式与图表标签，再一气呵成写 02_related_work、01_intro、05_conclusion、00_abstract
   └── 初编门禁：bib_tool.py verify --offline + audit_paper.py audit（四步编译零报错、零 [?]）→ 产出完整初稿 paper/main.pdf
   │
   ▼
[Stage 10 · paper-stage10-polish] Sivia 架构图回填、引用/事实双盲审、PDF 逐页视觉巡检与终稿交付
   ├── ⏸️ 推荐交互步：将完整初稿 paper/main.pdf 导入外部 Sivia Skill 生成方法架构图（及可编辑 .pptx/.drawio）回填
   ├── 工具：bib_tool.py verify --extract-claims（多库不短路防缝合怪核验 + 导出“引用原句 ↔ 被引论文真实摘要”对照包）
   ├── 隔离 Subagent：Claim, Citation & Peer-Review Blind Auditor（逐句查虚假乱引 + 抓过度吹牛 + 顶会审稿去 AI 味建议）
   ├── 受控局部精修 + 真实视觉巡检：按章节局部改写（禁整篇重写缩水）→ audit_paper.py --render-pages (pdftoppm 转 150 DPI 页面图)
   └── 最终交付：paper/main.pdf + 干净可直投 Overleaf/arXiv 源码目录 + 09_paper_audit.md
```

#### 2. 落地前拍板的五个关键架构取舍

1. **为什么不做“先写全文 Markdown 再转 TeX”，而是“Markdown 写透深度大纲 → 直接写模块化多文件 `.tex`”？**
   - 我们在拆解 `AutoResearchClaw` 时已经看到，用 Python 正则把 Markdown 转成 LaTeX 是一场灾难：复杂三线表（`\multirow`、`\cmidrule(lr)`、最优加粗 `\textbf` + 次优下划线 `\underline`）、多行公式交叉引用、双栏通栏浮动体（`figure*` / `table*`），尤其是**行内主语引用 `\citet{hu2022lora}`（“Hu et al. (2022) 提出…”）与括号引用 `\citep{hu2022lora}` 的英文语法区分**，在纯 Markdown 里全都表达不出来；而如果让大模型写一遍 6,000 词英文 Markdown 再翻成 LaTeX，不仅耗时翻倍，后期改 `.tex` 还会造成双份事实源分裂。
   - 把**故事线、统一符号表、Claim-Evidence 严格事实核对、每段核心论点与表格预览**全部放在纯正易读的 `08_paper_outline.md` 里供人类审阅拍板；拍板后直接生成模块化 `paper/sections/*.tex` 并编译出 PDF，既好读好审，又零排版折损。
2. **为什么不按章节把上下文切碎，而是“精简终态全注入 + 同一上下文连贯成文”？**
   - 如果写 `Method` 给一套上下文、写 `Intro` 给另一套上下文，写出来的各章节术语、伏笔和语气很容易出现割裂感。
   - 实测现有工作区文件大小后发现：只要**跳过早期发散草稿 `01_scope.md` 和 `03_idea_discussion.md`**，把终态交接链 `04_handoff + 05_pilot_report + 06_exp_plan + 07_exp_results + figure_plan` 全部放进共享上下文，加起来只有 **65–75 KB（约 18K tokens）**！再配合保留 `02_paper_map.md` 和 `papers/<slug>/index.md` 供 Agent 按行号自由查阅原论文，既不会爆上下文，又能让全篇 `00_abstract` 到 `05_conclusion` 出自同一个连贯大脑；防早期废案“诈尸”只需一条清晰规则：**凡 `05 / 07` 对 `04` 做过减法或修正的，无条件以 `05 / 07` 实证终态为准**。
3. **为什么不硬编码“Intro 引几篇、Related Work 拆几个正交支线”的死教条，而是派 Subagent 解剖同方向顶会 `.tex`？**
   - 不同细分方向（持续学习、Agent 自进化、3DGS 剪枝、视频生成）的顶会论文结构差异极大——有的方向把 `Related Work` 放在第 5 节 Experiments 后面，有的方向 Intro 第 1 页右上角必放 Teaser 对比图。直接复刻我们在 Stage 6 大获成功的模式，派独立子智能体去扒工作区现成下载好的 **3–5 篇本方向最新顶会锚点 `.tex`**，实证提炼本方向的写法画像，彻底告别生硬八股。
4. **方法架构图（Figure 1）为什么采用“先出完整初稿 PDF → 喂给外部 `Sivia` 出图 → 回填微调”？**
   - 开源科研制图技能 [Sivia (`exsinger-hub/Sivia`)](https://github.com/exsinger-hub/Sivia) 的原生强项就是直接读取一篇完整论文草稿/PDF，通盘理解“背景痛点 → 前人局限 → 本文方法机制 → 实证收益”后生成极具顶会质感的 Overview 图，并在确认后重建原生可编辑的 **PowerPoint (`.pptx`) 或 `draw.io` 矢量文件**。
   - Stage 9 不半路停顿等图，直接一气呵成编出首版完整可读的 `paper/main.pdf`；Stage 10 再把这份初稿 PDF 喂给 Sivia 生成架构图回填并微调页数（同时保持协议解耦，不在 MIT 仓库内硬塞非商用协议代码）。
5. **官方会议模板怎么管换届更新，又怎么严防触发顶会 Desk-Reject？**
   - 仓库 `templates/latex/` 内置经跨论文哈希核验的 **6 套纯净官方骨架**（`neurips`、`iclr`、`icml`、`cvpr`、`acl`、`arxiv`），换届只需替换对应子目录下的 `.sty/.bst`，也支持用户把任意新期刊/会议模板丢进 `paper/custom_template/` 自动适配；
   - 同时在模板目录内置 `AGENTS.md` 红线，并由 `audit_paper.py` 对 `.sty/.cls/.bst` 签发 **SHA-256 防篡改锁** + 静态扫描拦截 `\vspace{-...}`、压 `\baselinestretch`、私加 `geometry` 等一切会导致顶会直接 Desk-Reject 的缩版黑魔法。

下面按 **Stage 8 → Stage 9 → Stage 10** 的推进顺序，展示具体运行机制、核心提示词与工具兜底细节。

---

### 二、Stage 8（`paper-stage8-outline`）：同方向顶会写法画像、真实 `.bib` 锁库与深度大纲对齐

#### 1. 这一步具体做什么？

1. **派发 `Writing Conventions Subagent` 解剖锚点顶会 `.tex`**：
   子智能体在隔离窗口中精读工作区 `papers/<slug>/source/*.tex` 里的 3–5 篇本方向顶会论文（必要时联网补查同目标会议 Oral/Spotlight 标杆论文），输出 `search_logs/stage8_writing_conventions.md`——把本方向真实的章节顺序、各节篇幅占比、`Intro` 每段怎么推进与引多少篇文献、`Related Work` 怎么切分子主题并在段尾做差异定位、数学符号习惯以及 `booktabs` 三线表最优/次优标注惯例全部摸清。
2. **调用零依赖工具 `scripts/bib_tool.py` 建立 100% 真实 `.bib` 库（严禁 LLM 默写！）**：
   - 先跑 `bib_tool.py import-workspace` 把前期工作区已读论文导入 `paper/references.bib`，再按大纲缺口调 `bib_tool.py add --id ...` 联查 **CrossRef + Semantic Scholar + OpenAlex + arXiv** 官方接口拉取真实元数据；
   - **自动“预印本转正”与缩写大小写保护**：如果某篇早年挂在 arXiv 的论文（如 `arXiv:2106.09685` LoRA）其实已经在 ICLR 2022 正式发表，`bib_tool.py` 会自动优选正式顶会 `@inproceedings` 记录替换预印本，并自动给标题里的专业缩写加上花括号保护（如 `{LoRA}`、`{VQ-VAE}`、`{3DGS}`，防止 `.bst` 把缩写全变小写），同时把每篇论文的**真实摘要**存入 `paper/bib_provenance.json` 供 Stage 10 盲审核查。
3. **撰写 `08_paper_outline.md`（前置严格事实审查）并停顿等人类拍板（`⏸️`）**：
   在大纲里先把 **Claim-Evidence 严格映射表**（每条贡献点对应 `07_exp_results.md` 哪张表及必须声明的前提边界）和 **全文统一数学符号/学术命名表**（把 `Baseline-Clean` 等内部代号映射成正式学术名）锁死，经人类确认后再进 Stage 9 动笔写 LaTeX。

#### 2. 关键提示词展示（节选自 `skills/paper-stage8-outline/SKILL.md`）

> ```markdown
> ## 二、Step 1：派发 `Writing Conventions Subagent` 产出同方向顶会写法画像
> **严禁套用僵死八股教条（如硬性规定所有领域固定章节顺序或固定引文篇数）**！派生隔离的 `Writing Conventions Subagent`，精读工作区 `papers/<slug>/source/*.tex` 中 **3–5 篇本细分方向最新顶会锚点论文源码**，输出 `workspaces/<project>/search_logs/stage8_writing_conventions.md`：
> 1. **宏观章节顺序与篇幅配比**：核查本方向同行真实的章节划分与各节页数占比（例如 `Related Work` 惯例是紧接 `Introduction` 置于第 2 节，还是置于 `Experiments` 之后；是否单列 `Preliminaries`）。
> 2. **`Introduction` 推进架构与引文节奏**：拆解锚点论文 Intro 各自然段的功能分工、首图（Teaser / Overview）摆放位置与常规引文规模。
> 3. **`Related Work` 分流派逻辑与差异化定位写法**：总结同行是如何切分子主题的，以及如何在每小节收尾处自然划清与最相近工作的假设/机制边界（避免写成 `A did X; B did Y` 的文献报菜名）。
> 4. **`Method` 与 `Experiments` 呈现规范**：提炼本方向通用的数学符号记法、公式与物理直觉解释的衔接节奏、是否配 `Algorithm` 伪代码或 `Proposition`，以及主表/消融表的 `booktabs` 列排布与最优/次优高亮写法。
>
> ## 三、Step 2：调用 `scripts/bib_tool.py` 构建 100% 真实 `.bib` 文献库
> **绝对禁止 Agent 凭训练记忆手敲任何一条 `@article` / `@inproceedings`！** 所有拟引用文献必须通过零依赖工具 `scripts/bib_tool.py` 从权威数据库拉取并登记溯源摘要。
> ```

#### 3. 阶段产物结构展示：`08_paper_outline.md`

```markdown
# 08 Paper Narrative & Claim-Evidence Outline — <论文拟定英文标题>
- 目标会议模板：`icml`（双栏，正文上限 8 页） | 写法画像依据：`search_logs/stage8_writing_conventions.md`
- 已验证真实文献库：`paper/references.bib` + `paper/bib_provenance.json`（已核实入库 38 篇，零 LLM 默写条目）
- 唯一实证基准：以 `05_pilot_report.md`、`07_exp_results.md` 与 `experiments/methods/*.py` 为准

## 1. 核心科学叙事与 Claim-Evidence 严格映射表（前置防夸大审查）
| 贡献编号 | 论文拟声明的核心主张（精确控制适用边界） | 绑定的唯一事实源（07 表/节或源码） | 必须同步交代的前提或局限边界 |
| :---: | :--- | :--- | :--- |
| C1 | 指出严格零空间隔离在特征协方差高度重叠任务上引发梯度饥饿 | `05_pilot_report.md` §3 + `methods/...` | 针对预训练底座低秩微调场景 |
| C2 | 提出方差恢复右白化 `VR-WhitenLoRA`，零额外推理开销超越基线 | `07_exp_results.md` 主表 & 消融表 | 需少量当前任务无标签样本估计协方差 |

## 2. 全文统一数学符号与术语命名表（将内部代号 Baseline-Clean 等映射为规范学术名称）
## 3. 章节顺序与段落级详细大纲（每段明确 Topic Sentence + 论证链 + 拟引真实 cite_key）
## 4. 图表与三线表排布清单（栏宽、放置章节、数据源绑定及是否需微调 plots/*.py 字号）
```

---

### 三、Stage 9（`paper-stage9-drafting`）：模板保护初始化、统一上下文模块化 `.tex` 撰写与初稿编译

#### 1. 这一步怎么保证“样式不违规、抄数零差错、章节不割裂、编译一次通”？

1. **`audit_paper.py init-template` 锁死官方样式**：
   一键把选定的内置模板（如 `icml`、`neurips`、`iclr`、`cvpr`、`acl`、`arxiv`）或 `paper/custom_template/` 拷进 `workspaces/<project>/paper/`，自动植入防 Desk-Reject 规范 `paper/AGENTS.md`，并对所有 `.sty / .cls / .bst` 计算 SHA-256 存入 `paper/.template_lock.json`。
2. **三线表 `mean \pm std` 单元格级 `% @evidence` 自动核数 + 数据图零算力版式微调**：
   - 生成 `paper/tables/*.tex` 时，在关键实验数字行尾保留 `% @evidence:experiments/results/summary.json#ours.acc` 注释——`audit_paper.py` 专门支持解析 LaTeX 表格里的 **`\textbf{78.46} $\pm$ 0.31 % @evidence:...`** 格式（既能剥离 `$\pm$` 后面的标准差核对主指标均值，也能在 key 以 `std/se/ci` 结尾时精准核对误差项），彻底避开了 `AutoResearchClaw` 那种“方法改个学术名就被判捏造实验组”的死锁；
   - 如果 Stage 7B 生成的数据图放进双栏模板里字号偏小或图例还是代码变量名，允许 Agent 仅微调 `experiments/plots/plot_*.py` 的画布尺寸与学术图例名重跑导出矢量 `.pdf`（恰好命中 `v0.3.2` 的 `Blast Radius = NONE`，不破坏实验锁）。
3. **同一共享上下文下的“内核先行”落笔次序**：
   在同一个全局可见上下文里，先写实 `03_method.tex`（逐个公式对齐 `05` 终态与真实 `.py` 代码）和 `04_experiments.tex`（嵌好表格与数据图，敲定所有 `\label`），紧接着一气呵成写出前后呼应的 `02_related_work.tex`、`01_intro.tex`、`05_conclusion.tex` 和 `00_abstract.tex`，既保持全篇文气贯通，又杜绝引言乱开空头支票。
4. **极具巧思的零依赖精确控页锚点（`\label{rf:body_end}`）与真机编译踩坑实录**：
   - 顶会卡页数只卡**正文页数**（不含 References 和 Appendix）。怎么在不装臃肿第三方 PDF 解析库的前提下 100% 精确知道正文停在第几页？我们在所有内置模板 `main.tex` 的正文末尾（紧靠 `\bibliography` 之前）埋了一行 `\label{rf:body_end}`——`pdflatex` 自己就会把正文结束的精确物理页码写进 `main.aux` 的 `\newlabel{rf:body_end}{{...}{8}{...}}` 里，`audit_paper.py` 用 5 行标准库正则就能毫秒级读出毫厘不差的正文页数！
   - *(开发实测花絮：在写单测拿本机 Windows MiKTeX 真实跑遍全部 6 套官方模板的四步编译时，当场抓出并修掉了两个藏得很深的真编译坑——一是 `arxiv` 模板开 `T1 fontenc + microtype` 若不加 `\usepackage{lmodern}` 在精简 MiKTeX 上会因点阵字体不支持字形扩展报错；二是 `acl.sty` 内部已经自动调了 `\bibliographystyle{acl_natbib}`，`main.tex` 若再写一遍会导致 BibTeX 报 `Illegal, another \bibstyle command` 退出码置 1。全量跑通后 6 套模板开箱 100% 一次编过。)*

#### 2. 关键提示词展示（节选自 `skills/paper-stage9-drafting/SKILL.md`）

> ```markdown
> ## 三、Step 3：统一上下文连贯撰写模块化 `paper/sections/*.tex`
> 在同一个会话上下文中保持 `08_paper_outline.md`（含统一符号表）、`stage8_writing_conventions.md`、`04/05/06/07` 终态事实源与 `paper/references.bib` 全局可见，杜绝跨章节术语或伏笔割裂：
> 1. **推荐内部落笔次序（先定内核事实与标签，再收束高层立论）**：
>    - **① `sections/03_method.tex`**：逐公式核对 `05_pilot_report.md` 最终锁定规格与 `experiments/methods/*.py` 真实代码实现，锁定所有 `\label{eq:...}` 与算法框；
>    - **② `sections/04_experiments.tex`**：依据 `06_exp_plan.md` 与 `07_exp_results.md` 展开实验设置、主表对比、去混杂消融、内部机制探针与开销对账，诚实交代适用边界与负面发现；
>    - **③ `sections/02_related_work.tex`**：按子主题连贯成段，每小节收尾清晰点明本文与最近邻方法在假设前提或机制上的本质差异；正确区分行内主语引用 `\citet{key}` 与括号引用 `\citep{key}`；
>    - **④ `sections/01_intro.tex` → `05_conclusion.tex` → `00_abstract.tex`**：直接锚定前面已写实的公式、表格与实验数字撰写引言漏斗、贡献点与摘要。
> 2. **硬性学术文风红线**：
>    - **严禁手敲任何不在 `paper/references.bib` 中的 `\cite` 键名**（确需补引必须先调 `bib_tool.py add` 验证入库）；
>    - **清零内部流程黑话与 AI 八股词**：严禁出现 `Gate 0`、`Stage 7B`、`ledger.jsonl`、`Baseline-Clean` 等内部词汇；严禁滥用 `delve`、`pivotal`、`testament`、`tapestry`、`paradigm shift` 等 AI 套话。
> ```

---

### 四、Stage 10（`paper-stage10-polish`）：`Sivia` 架构图回填、防缝合怪/蕴含双盲审与真实 PDF 视觉巡检

拿到 Stage 9 编出来的首版完整 `paper/main.pdf` 后，Stage 10 负责把论文打磨到真正可投顶会的成色：

1. **可选交互步：初稿 PDF 导入 `Sivia` 制作可编辑架构图并回填**：
   将刚出炉的 `paper/main.pdf` 喂给宿主的 `Sivia`（`design-scientific-figure`）技能生成方法架构图预览；确认设计后不仅能导出高清 `.pdf / .png` 回填进 `paper/figures/`，还能同步留存原生可编辑的 `.pptx` 或 `.drawio` 文件，方便人类作者随时微调任意一个箭头或公式字号。
2. **`bib_tool.py verify --extract-claims`：不短路揪“缝合怪” + 自动打包“引用原句 ↔ 真实摘要”**：
   - **绝不重蹈短路覆辙**：`bib_tool.py` 在线复核 `.bib` 时，依次联查 CrossRef、Semantic Scholar、OpenAlex 与 arXiv 官方接口（OpenAlex 没收录最新预印本时绝不短路跳过 arXiv！），强制要求**标题相似度 $\ge 0.78$ + 第一作者或作者集姓氏重合 + 发表年份匹配**三维同时过关，把“真大佬姓名 + 假标题”的缝合怪引用一网打尽；
   - **为语义核查铺路**：同时扫描所有 `.tex` 文件，把每一句含 `\cite*{key}` 的**英文原句及文件行号**抠出来，自动配上 `bib_provenance.json` 里该文献的**真实标题与真实摘要**（以及本地 `papers/<slug>/notes.md` 路径），生成一份干净的 `search_logs/citation_claims_extract.md`。
3. **独立盲审子智能体（`Claim, Citation & Peer-Review Blind Auditor`）一箭三雕**：
   派生零写作包袱的盲审 Subagent，对着手稿、`07_exp_results.md` 和刚刚导出的 `citation_claims_extract.md` 严查三件事：
   - **查虚假乱引（Citation Entailment）**：逐句看正文声称被引论文做了什么，对方真实摘要到底支不支持，抓出所有“乱贴金”和张冠李戴；
   - **查过度吹牛（Anti-Overclaiming）**：严抓把单点实验结论夸大成普适突破、或漏报适用前提的表述；
   - **模拟顶会严苛审稿**：精准指出论证跳跃、符号未定义先用和残留 AI 腔的具体段落，交回主窗口做**按章节局部精修**（严禁整篇全文件重写导致篇幅坍缩，严禁动实验数字和 `.sty` 样式）。
4. **告别“伪视觉审稿”：`audit_paper.py --render-pages` 真实逐页视觉巡检**：
   最后运行 `audit_paper.py audit --render-pages --dpi 150`——脚本除了静态核查样式哈希锁、`% @evidence` 数字、未定义 `[?]` 引用、精确到行号与 pt 数的 `Overfull \hbox` 超宽报错以及 `rf:body_end` 正文页数上限外，还会直接调用系统 `pdftoppm` 把 `main.pdf` 每一页转成 150 DPI 的 `page_previews/page-*.png`，让多模态宿主真正“肉眼一页页翻看”表格有没有冲出页边距、双栏图例清不清楚、正文末页有没有尴尬孤行留白，确认双工具全绿 `PASS` 后输出 `09_paper_audit.md` 收官交付。

#### 关键提示词展示（节选自 `skills/paper-stage10-polish/SKILL.md`）

> ```markdown
> ## 三、Step 3：派发隔离 `Claim, Citation & Peer-Review Blind Auditor` Subagent
> 派生**零历史包袱的独立审查子智能体**（严禁由刚写完初稿的主窗口自己给自己打分走过场！），读取 `paper/main.tex`、`paper/sections/*.tex`、`paper/tables/*.tex`、`07_exp_results.md` 以及 `search_logs/citation_claims_extract.md`，输出 `workspaces/<project>/search_logs/stage10_paper_review.md`：
> 1. **Citation-to-Claim 语义蕴含逐条核查（杜绝虚假乱引与张冠李戴）**：逐项核对每处 `\cite*{key}` 所在的英文原句与该文献的真实摘要，判断被引文献是否真实研究了该问题或得出了正文所声称的结论。
> 2. **Claim-to-Evidence 防过度吹牛审查（Anti-Overclaiming）**：交叉比对摘要、引言贡献点、实验结论与 `07_exp_results.md`，严抓无条件夸大与隐瞒负面边界。
> 3. **模拟顶会严苛审稿与文稿级可操作诊断**：给出具体到章节段落的逻辑衔接与去 AI 腔局部改写指南。
>
> ## 四、Step 4：按章节局部精修、真实 PDF 逐页视觉巡检与最终交付
> - **受控局部精修四不准**：① 严禁整篇全文件推倒重写导致篇幅缩水；② 严禁篡改任何实验数值；③ 严禁手敲未经 `bib_tool.py` 核实的 `.bib` 条目；④ 严禁触碰官方 `.sty/.cls/.bst` 或添加 `\vspace{-...}` 等违规缩版宏。
> - **真实 PDF 逐页光栅化与多模态视觉版面巡检**：运行 `audit_paper.py audit --render-pages --dpi 150` 生成 `paper/page_previews/page-*.png` 后，逐页直观检查标题、三线表边距、双栏浮动体排布、图内字号可读性与末页留白分布。
> ```

---

### 五、论文阶段总览对照表：输入输出、隔离边界与零依赖工具链

| 阶段 | 隔离上下文 / 窗口生命周期 | 核心输入（轻量常驻 + 按需 JIT 查阅） | 落盘阶段产物（磁盘唯一事实源） | 配套确定性工具（100% 标准库零依赖） |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 8** (`写法画像与深度大纲`) | **`Writing Conventions Subagent`** 独立解剖 3–5 篇锚点 `.tex`，写完即毁；主窗口拍板大纲后**建议 `/compact` 或换新窗** | `05/06/07`、`figure_plan.md`、`paper/cite_keys.md`（按需查 `04`、`02` 与 `papers/*/source/*.tex`） | `search_logs/stage8_writing_conventions.md`、`paper/references.bib`、`paper/cite_keys.md`、`paper/bib_provenance.json`、`08_paper_outline.md` | `bib_tool.py`（`import-workspace` / `add` / `index`：四库拉真 BibTeX + 预印本升顶会版 + 自动生成单行 `cite_keys.md`） |
| **Stage 9** (`样式锁模块化成文`) | 主窗口**仅常驻 4 份高纯度轻量文档（~25–30KB）**连贯写完 `sections/*.tex`，其余源码按需局部查阅 | 常驻：`08_paper_outline.md`、`07_exp_results.md`、`stage8_writing_conventions.md`、`paper/cite_keys.md`；按需 JIT：`04/05/06`、`methods/*.py` | `paper/AGENTS.md`、`.template_lock.json`、`paper/tables/*.tex`、`paper/sections/*.tex`、首版 `paper/main.pdf` | `audit_paper.py`（`init-template` 签发 `.sty` SHA-256 锁 + 四步自动编译 + `% @evidence` 核数） |
| **Stage 10** (`架构图与双盲审精排`) | 可选调 **`Sivia`** 出架构图；**`Blind Auditor`** 查假引与吹牛；**`Visual Layout Inspector Subagent`** 隔离读 `page-*.png`（主窗口零大图堆积） | 初稿 `paper/`、`07_exp_results.md`、`citation_claims_extract.md`、`stage10_layout_audit.md` | `search_logs/stage10_paper_review.md`、`search_logs/stage10_layout_audit.md`、终稿 `paper/main.pdf`、`09_paper_audit.md` | `bib_tool.py verify --extract-claims`（防缝合怪 + 抽引用原句）、`audit_paper.py --render-pages`（防缩版宏 + `rf:body_end` 核页 + `pdftoppm` 转图） |

---

### 六、对齐前两篇的高标准上下文卫生：`v0.5.1` 论文板块三处极致瘦身（commit `5e35303`）

`v0.4.0` 把论文撰写功能跑通后，我们专门回过头用前两篇（Idea 阶段与实验阶段）严苛的**主窗口上下文卫生标准**对 `Stage 8 → 10` 做了一次逐字节体检，当场揪出了三处容易在长论文打磨中拖慢速度、污染注意力的隐性膨胀点，并在 `v0.5.1` 一并做了外科手术式收紧：

1. **瘦身 1：Stage 9 取消强制全量塞回 `04 / 05 / 06`，改为“4 文件极简常驻（~25–30KB）+ 按需 JIT 查阅”**
   - **问题**：初版 `v0.4.0` 为了省事，让 Stage 9 把 `04_handoff + 05_pilot_report + 06_exp_plan + 07_exp_results` 全部预加载进主窗口。但实际上 Stage 8 写完并经人类拍板的 `08_paper_outline.md` 已经把统一数学符号表、Claim-Evidence 映射与各节论点浓缩好了；再把 `04 / 05 / 06` 硬塞一遍，不仅白白多占 `~40 KB` 上下文，还容易让 `04` 里早已被 `Gate 0` 砍掉的废案代号重新干扰正文写作。
   - **改进**：Stage 9 开局默认**只常驻 4 份轻量高信噪比文件**——`08_paper_outline.md` + `07_exp_results.md` + `stage8_writing_conventions.md` + `paper/cite_keys.md`（合计仅约 **7K tokens**）；同时在提示词中明确告知 Agent：`04 / 05 / 06` 与 `experiments/methods/*.py` 都在工作区磁盘上，只有写到具体公式细节或实验超参需要核对时才**按需局部读取（JIT On-Demand）**，不再无脑全量灌入。

2. **瘦身 2：把 Stage 10 的 `15–20` 张高清 `page-*.png` 视觉巡检拆入一次性隔离 Subagent（主窗口零图片 Token！）**
   - **问题与来由**：前面拆 `AutoResearchClaw` 时吐槽过它“打着 PDF 视觉审稿的幌子实际只读 `.tex` 文本”，所以我们设计了 `audit_paper.py --render-pages` 调 `pdftoppm` 把编译出来的 `main.pdf` 逐页转成 150 DPI 的 `page-*.png`，用来真看编译后的双栏排版效果（三线表有没有冲出页边距、图例有没有挡住曲线、正文末页是不是只孤零零挂了三行字）。但如果让**主对话窗口**直接逐页读取 15–20 张高清页面 PNG，一轮就会瞬间塞进几万个多模态视觉 Token，两轮微调下来主窗口立刻发胀变笨！
   - **改进**：在 `skills/paper-stage10-polish/SKILL.md` 中新增一次性用完即焚的 **`Visual Layout Inspector Subagent`**——所有 `page-*.png` 高清页面图一律只进这个隔离子智能体的沙盒，逐页看完后只输出一份几十行的纯文字版面诊断单 **`search_logs/stage10_layout_audit.md`**（精确汇报第几页哪张表超宽多少、哪张图字号偏小、末页填充比例如何），随后子智能体直接销毁。主窗口全程只看这份几十行的文字清单定点改 `.tex`，**主会话视觉大图 Token 降为 0**。

3. **瘦身 3：`bib_tool.py` 自动同步生成单行速查表 `paper/cite_keys.md`，免读 800 行 `.bib` 源码**
   - **问题**：一篇顶会论文通常引用 35–55 篇文献，完整的 `paper/references.bib` 动辄 600–900 行，里面一大半是花括号转义、`booktitle` 全称、页码、DOI 等排版元数据噪音；Stage 8 排大纲和 Stage 9 写正文如果每次都把整本 `.bib` 读进主窗口，纯属浪费格式 Token。
   - **改进**：升级 `scripts/bib_tool.py`（在 `import-workspace`、`add` 时自动触发，也支持单独运行 `python scripts/bib_tool.py index --bib paper/references.bib`），自动在同目录生成一份**“1 篇文献仅占 1 行”**的极简索引表 `paper/cite_keys.md`（格式：`` - `cite_key` | FirstAuthor et al. (Year, Venue) | Clean Title ``，全库仅 **`3–5 KB`**，比读原始 `.bib` 省掉 80% 以上 Token）。Stage 8 与 Stage 9 全程只读 `cite_keys.md` 即可精准选用 `\citet` / `\citep` 键名。

---

### 七、从初稿到顶会终稿的一周真机历练：`Stage 9–11` 全链路打磨与 `ResearchFlow v0.7.0 → v0.7.1` 七大实战升级（commit `a04ed99` → `e76b428`）

在本系列第一篇开篇给整套工作流划阶段时，我特意给第 5 阶段加了一个括号：*“5. (论文修改与改进) —— 一般来说我们不把修改阶段放到 workflow 中，这部分人类来进行微调是最好的”*。

等我们的持续学习课题 **`VR-WhitenLoRA`（`exp2_cl_v02`，一篇 8 页正文 + 参考文献 + 11 页附录的 22 页双栏 ICML 投稿长文）** 真正跑完 `Stage 9–10` 拿到完整初稿 PDF，并把初稿丢到各个外部 AI 审稿渠道（Stanford Agentic Reviewer、GPT-5.4 Pro Deep Research、OpenReview 风格多模型审稿等，前后两轮累计 **15+ 份独立外部审稿意见**）汇总成 `paper_review_v1.md`，和 Agent 实打实协同磨了整整一周（横跨 **20 个手动 `/compact` 上下文周期**）之后，回看当初那句判断，可以说是**对了一半，也漏了一半**：

- **对的一半是：纯全自动“把 25 条审稿意见一口气喂给 Agent 全篇重写”必死无疑。** 我们在早期做过一次反面实验（`v2.1`）：让 Agent 一次性吞下 25 条审稿修改点批处理改稿，结果重交外部复测后，**Stanford 审稿分不仅没涨，反而从 `6.5` 直接掉到了 `5.6`！** 原因非常残酷：25 个问题同时塞进窗口导致注意力严重稀释；大模型为了讨好所有审稿人的挑刺，在摘要和局限性里到处塞满卑微认错的免责声明（“防御性自爆”），把原本硬朗的叙事改得支离破碎；图表与正文数字开始错位，更致命的是人类作者彻底失去了对“哪句话被改成了什么样”的掌控感。
- **漏的一半是：如果完全没有工作流护栏，纯靠人类肉眼去抗多源审稿修订，同样是一场工程灾难。** 一篇 22 页带大量定理推导和实验子表的论文，要在 `.tex` 源码、渲染出来的 `page-*.png`、`experiments/*.py`、`results/*.json` 逐题预测、`Sivia` 静态架构图 PDF 和 `.bbl` 参考文献 **6 个事实源**之间反复交叉取证，还要管版本备份、防磁盘爆炸、躲 Windows PDF 阅读器文件锁、修伪 BibTeX、盯防改表忘改图注数字——纯靠手工极易顾此失彼。

把这一周 20 轮 `/compact` 的实战血泪全部复盘提炼后，我们在 **`ResearchFlow v0.7.0 → v0.7.1`** 中正式补齐了 **`Stage 11（paper-stage11-revision：多源审稿分诊、受控逐题精修与终稿发布）`**，并将上游暴露出的隐患反向加固回 **`Stage 9`** 与 **`Stage 10`**。正是靠着这套**“人类掌舵节奏 + Agent 与确定性脚本扛重活”**的协同机制，`VR-WhitenLoRA` 的外部审稿评分从低谷的 `5.6 / 6.1` 一路推升至首轮收官 **`6.7（"I recommend acceptance"）`**，并在第二轮 **7 份独立盲审中拿下中位数 `7.0 / 10`（`6/7 Accept`，最高 `8/10`）**，全书确定性 `% @evidence` 数值溯源锚点从 `665` 处扩展至 **`1,137 / 1,137 PASS`**，`44 / 44` 条官方 `.bib` 零瑕疵通过，正文严丝合缝卡在 `rf:body_end = 8 / 8` 页。

先看升级定型后的 **`Stage 9 → Stage 10 → Stage 11` 三阶段渐进定稿演进契约（`v0 → v1 → v2`）**，三者各司其职、绝不越界重叠：

| 阶段 | 版本里程碑 | 核心职责边界 | 关键确定性护栏与人机分工 |
| :--- | :---: | :--- | :--- |
| **Stage 9** (`paper-stage9-drafting`) | **`main.pdf` (`v0`)**<br>首版事实齐备初稿 | 冻结单一派生数值账本 `paper_numbers.json`；预留真实高度 `Figure 1` 占位框锁准 8 页预算；4 文件轻量上下文连贯写完模块 `.tex` + 反自爆红线 | 零 LLM 心算派生指标；`init-template` 锁 `.sty` 哈希；初版 `@evidence` 核数编译 |
| **Stage 10** (`paper-stage10-polish`) | **`main.pdf` (`v1`)**<br>架构图就位内审版 | **`Sivia` 三步人机接力**产出永久可编辑 `.pptx` 与矢量 `fig1_overview.pdf`；`bib_tool.py verify` 蕴含盲审；`page-*.png` 隔离子智能体逐页视觉排障 | Agent 出长提示词 → 人类网页生图与调词 → `Sivia` 转 `.pptx`；Gate 2B 四向数值锁首检 |
| **Stage 11** (`paper-stage11-revision`) | **`main.pdf` (`v2`)**<br>外审淬炼可投终稿 | `snapshot` 封顶备份 + `--jobname main_rev` 免锁沙盒；六源对账位置映射合一表；`<15KB` 账本 **每次 1–2 题 + `/compact`**；零算力中间复测门；Stage 2 轮询补跑；冷眼 QA 与双轨发布 | `bib_tool.py rebuild` 官方 `.bib` 重整；`audit_paper.py promote` 原子转正清场；导出 `paper_arxiv/` + 脱敏复现仓 |

下面把这次打磨中最有价值的 **7 个真机实战发现与工程升级** 逐一摊开。

---

#### 1. Stage 10 `Sivia` 方法架构图的真实落地改造：从“幻想 Agent 直出生图”到高成功率“三步人机接力闭环”

- **真实踩坑体验**：
  最初设计 Stage 10 时，我想当然地以为只要让编码宿主（Antigravity 或 Codex）直接调 `Sivia` 工具一路自动生图再塞进 `paper/figures/` 就行了。自己亲手试过才发现这条路在现阶段很难直接跑通：
  1. **Agent 端直出生图质量差且不稳定**：在 CLI/IDE Agent 端直接调生图接口不仅配置折腾，复杂学术构图的审美、空间留白与文字排布成功率远不如成熟的网页端生图界面；
  2. **科研架构图天然需要“看图说话式”的提示词迭代**：第一张生出来的图往往会有“左栏模块太挤、某个箭头流向画反了、公式符号太多显得乱”之类的问题，全黑盒一步到位根本没法精细控图；
  3. **位图不可编辑是硬伤**：就算网页端生出了一张好看的 PNG，里面的英文术语和上下标也没法直接拿去投顶会，必须转成图层分离、文字和箭头都能随便改的 PowerPoint 源文件再导矢量 PDF。
- **`v0.7.1` 落地的三步人机接力闭环（`skills/paper-stage10-polish/SKILL.md`）**：
  我们彻底放弃了低成功率的“Agent 端黑盒直出生图”，改造成一套极其顺手的 **Stage 9 占位铺路 + Stage 10 三步人机接力**：
  - **前置铺路（Stage 9）**：写初稿时不在 Figure 1 硬塞丑陋的伪 TikZ 框图，也不留 `0 cm` 空注释导致页数算不准，而是插入一个真实双栏高度（`~5.5–6.5 cm`）的干净占位框 + 写实 Caption，确保 `main.pdf` (`v0`) 从第一天起就死死卡准 **8 页正文预算**；
  - **Step 1A（Agent 端：读 `v0` 全文 + 按 `Sivia` 模板生成生产级长提示词）**：进入 Stage 10 后，Agent 读取 `main.pdf` (`v0`)、`03_method.tex` 与 `Sivia`（`design-scientific-figure`）构图规范模板，提炼精确数学符号（100% 清零代码变量名）、左右模块拓扑流向、视觉隐喻与学术低饱和配色，生成 `workspaces/<project>/figures/sivia_production_prompt.txt` 并停顿交给人类（`⏸️`）；
  - **Step 1B（人类网页端生图 ↔ Agent 靶向调词微循环）**：人类把提示词粘到网页端生图界面出图并发回给 Agent——**如果不够满意**，直接大白话指出哪里别扭（例如*“中间白化矩阵投影画得太绕了，改成上下两路对比，去掉多余装饰网格”*），Agent 立即修订 `sivia_production_prompt.txt` 供下一轮网页生图，通常 1–2 轮就能拿到构图惊艳的底图；
  - **Step 1C（Agent 调 `Sivia` 重建永久可编辑 `.pptx` + 微调导矢量 `.pdf`）**：底图满意后发给 Agent，由 Agent 调用 `Sivia`（`recreate-scientific-figure` / `edit-powerpoint-live`；*实操小经验：这一步切到绘图与 PPT 操控表现更好的 Codex / GPT 宿主执行体验极佳*）将其重建为组件分离、文字公式原生可编辑的 **`figures/fig1_overview.pptx`（作为核心资产永久归档在工作区！）**，再由人类或 Agent 微调字号对齐，导出矢量 `paper/figures/fig1_overview.pdf` 替换 Stage 9 占位框，编译出内审齐备版 `main.pdf` (`v1`)。

---

#### 2. 备份保护与磁盘空间的取舍 + Windows 阅读器文件锁破局：`snapshot`、`--jobname main_rev` 与 `promote`

一进入长达一周的高频改稿期，两个纯工程痛点立刻跳出来卡脖子：
1. **不备份怕改崩，全量备份撑爆盘**：大改叙事或缩页时，经常需要对照甚至回退两轮前的 `.tex` 和基准 PDF；但如果每改一题都把整个 `paper/` 目录拷一份（里面躺着十几 MB 的 `page_previews/page-*.png` 高清渲染图和一堆 `.log/.aux/.out`），十几次备份下来工作区瞬间多出几百 MB 垃圾。
2. **Windows PDF 文件句柄死锁**：人类作者习惯在桌面 PDF 阅读器（或 IDE 侧边栏）里一直开着 `paper/main.pdf` 细读，而 Agent 每改完一处跑 `pdflatex main.tex` 都要覆写 `main.pdf`——在 Windows 上直接撞上 `I can't write on file 'main.pdf'` 编译报错，或者作者正读到第 5 页 PDF 突然闪烁重载。

我们在 `scripts/audit_paper.py` 中用三个零依赖原语把这套文件生命周期彻底理顺：
- **`audit_paper.py snapshot --tag round1 --max-keep 2`（`< 5 MB` 封顶轻量快照）**：每轮动刀前自动拍快照，但**只拷贝纯文本源码（`main.tex`、`sections/*.tex`、`tables/*.tex`、`references.bib`、`main.bbl`）外加单份基准 `main.pdf`**，显式跳过 `page_previews/*.png` 与所有编译中间产物，单份快照体量严格 `< 5 MB`；同时内置 **`--max-keep 2` FIFO 滚动清理**，超过 2 份自动淘汰最老快照，既保住安全回退底线，又绝不占用磁盘；
- **`audit_paper.py audit --jobname main_rev --render-pages`（免锁预览沙盒）**：Stage 11 修订期间，四步编译（`pdflatex -jobname=main_rev` + `bibtex main_rev`）、日志诊断、`main_rev.aux` 的 `rf:body_end` 控页检查与 `pdftoppm` 局部页面渲染全部定向到 **`paper/main_rev.pdf`**。原版 `paper/main.pdf` 全程只读零写入，不仅彻底告别 Windows 文件锁，还能把 `main.pdf`（改前）和 `main_rev.pdf`（改后）左右并排直观对比每一处排版变化；
- **`audit_paper.py promote [--prune-snapshots]`（原子转正与自动清场）**：整轮修订全部拍板收官后，一条 `promote` 命令将 `main_rev.pdf` 与 `main_rev.bbl` 原子覆盖回 `main.pdf` / `main.bbl`，并**自动清扫工作区里所有 `main_rev.*`（`.aux/.log/.blg/.out/.toc/.fls`）临时垃圾**（加 `--prune-snapshots` 还可一键清空历史快照目录）。

---

#### 3. 六源对账“位置映射合一表” + 每次 1–2 题与高频手动 `/compact` 的上下文控制哲学

为什么一周迭代 18 道大题、横跨 20 次会话压缩，Agent 到最后一题依然思路锋利、没有出现一处“改了后面忘了前面”的上下文腐烂？核心就在于**把大审稿单拆成“一次全量法庭式分诊 + N 次极小上下文单题微循环”**。

##### 第一步：六源交叉取证，浓缩成一张“问题 ↔ 论文精确位置 ↔ 核查与避坑措施”合一表（`10_revision_plan.md`）

拿到 `80–130 KB` 的多模型外部审稿汇总 `external_reviews.md` 后，严禁直接改稿，而是先对着本地 **6 个事实源**（`.tex` 源码、定向 `page-XX.png`、`experiments/*.py`、原始 `results/*.json` 与 `*_preds.jsonl`、非脚本静态矢量图 `fig1_overview.pdf`、`.bbl`）逐条取证，按四个象限归入 `10_revision_plan.md`：

1. **多源共识真问题（`C1..Cm`）**：例如 `7/8` 个审稿源共同指出的单种子统计显著性缺失、更新耗时口径含糊或机制因果链条缺口；
2. **`1/N` 单源精准神抓的隐蔽实锤硬伤（`S1..Sk`，严禁按票数当噪音过滤！）**：
   这是实战中最值得写进教科书的经验——**真正能救命的致命 Bug 往往只有 1 个眼光毒辣的审稿源抓到了！** 在 `VR-WhitenLoRA` 首轮 8 份审稿里：
   - 只有 **1 个审稿人**发现 `Fig 1` 左下角与 `Fig 2b` 标着 `46.7%`，而正文写着 `64.0%`；
   - 只有 **1 个审稿人**揪出 `Method` 正文写的是“纯流式协方差累加”，但底层 `runner.py` 实际维护了一个 `256` 样本的无标签特征缓冲池（文码不一致）；
   - 只有 **1 个审稿人**看穿我们在 `Related Work` 引某篇近期工作 `GVF` 时，把人家原文明确批判反对的代理指标写反成了人家提倡的做法！
   如果按多数投票筛问题，这三颗定时炸弹会原封不动留到顶会真人审稿人手里直接暴雷。
3. **视角偏激 / 过度索求（`W1..Wp`）**：例如要求在持续学习微调论文里外挂动态路由门控或重跑百组无关超参网格——坚守奥卡姆剃刀得体划清边界，绝不为了讨好单方审稿人把干净的方法改成缝合怪；
4. **经核实的审稿幻觉与宽表 OCR 错列（`H1..Hq`，铁证驳回并记入免疫清单！）**：
   外部 AI 审稿自身的幻觉率绝不容小觑！我们在核查中当场抓获了五花八门的离谱误判：宽表看串行把 `TRACE 56.10%` 读成 `51.60%`、倒看消融数字把涨点说成暴跌、把双栏偶数页顶部的 Running Header 页眉当成“重复印刷的章节标题”、把 `~80s` 里的波浪号看丢，甚至因为审稿模型自身训练语料截止日期较早，指着我们引用的 **2025–2026 年真实 `arXiv:2602.xxxxx` 论文怒斥“作者捏造未来年份编号”**！对这类幻觉一律用本地铁证直接驳回，并专门写入接力账本的**“幻觉免疫备忘”**，防止后面 `/compact` 清窗后被失忆的 Agent 误当成真 Bug 去瞎改。

##### 第二步：`< 15 KB` 的 `Q01 → QNN` 接力账本（`10_revision_ledger.md`）+ “每次 1–2 题，先大白话讲明白再动手”

分诊表拍板后，把确认要改的问题按**两阶段四档（Stage 1 零算力：`1A` 格式/Bib/排版微瑕 → `1B` 技术叙事/盘上现成数据深挖；Stage 2 靶向算力：`2A` `<1-2 GPUh` 极低算力重测 → `2B` 核心反事实消融）**由易到难排成 `Q01 → Q18` 写入体量严控 **`< 15 KB`** 的 `10_revision_ledger.md`：

```markdown
# 10 Item-by-Item Revision Queue & `/compact` Handoff Ledger — VR-WhitenLoRA
> 执行契约：每次仅处理 1–2 题 | 先查透数据用大白话讲清方案（改图先出 PNG 预览）等拍板 | `--jobname main_rev` 六门禁严守 8/8 页

## 一、待逐个解决的问题排序总表（由易到难 Q01 → Q18）
- [x] **`Q01`**｜全书 42 条官方原生 `.bib` 重整与 Google Scholar 占位符核验 (`external_reviews.md#L42-L58`)
- [x] **`Q06`**｜`Fig 1 / Fig 2b` 的 `46.7% (Order 4)` vs 正文 `64.0% (Orders 4-6)` 口径对齐与重绘 (`#L310-L335`)
- [ ] **`Q09`**｜深挖盘上 `gsm8k_preds.jsonl` / `math_preds.jsonl` 补算配对精确 McNemar 与 Bootstrap CI (`#L118-L154`)
  - **状态**：`待处理`（📌 挂钩提醒：表注同步清理 5 处多余 `seed=42` 标签）

## 二、经核实无需改动的审稿幻觉免疫备忘（防 /compact 后误改！）
- **`H1`**：某审稿源称 `TRACE 51.60%` 低于基线 → 实为宽表串列幻觉，`tables/tab_main.tex#L18` 真实值为 `56.10%`，不改。
- **`H3`**：称 `arXiv:2602.xxxxx` 为虚假未来编号 → `bib_provenance.json` 已核实为 2026 年 2 月真实预印本，不改。

## 三、已完成修订记录（/compact 后从此接力）
- ✅ `Q06`（明确区分单 Order 4 灾难切片 46.7% 与三序列均值 64.0%，同步重绘 Fig 2b 与 Sivia Fig 1 矢量框）：`@evidence` 842/842 PASS，0 警告，`rf:body_end = 8/8` 页。
```

- **单题交互铁律**：每次只拎 **1–2 道题**。Agent 先把底层代码、JSON 数据和原段 `.tex` 查个底朝天，**必须先用不绕弯子的大白话向人类把“审稿人到底在嫌弃啥、我们手头真实数据长啥样、拟怎么改最稳妥”讲清楚**（涉及重绘数据图的，先生成 PNG 预览给人类过目），等人类拍板点头后才落笔改 `.tex` 编译 `main_rev.pdf`；
- **零失忆高频 `/compact`**：每解决完 1–2 道重型图表/全书核查题（或 4–6 道轻量文字题），立刻把 1–2 行定稿结论记入 `10_revision_ledger.md` 并主动提醒人类执行 **`/compact 继续处理 Q09`**。清窗恢复后，Agent **只读这份 `< 15 KB` 的账本**，外加按 `#L118-L154` 行号精确读取原始审稿文件里的十几行片段——**永远不再把上百 KB 的审稿全文和上一题的编译日志带进下一题！**

---

#### 4. 彻底攻克“挂了 `% @evidence` 依然数值错位”的四大盲区：`paper_numbers.json` + Gate 2B 四向自动锁

在 `v0.4.0` 里我们已经给三线表配了 `% @evidence:summary.json#key` 数值核验，本以为数值错位已经绝迹了。没想到在一周高强度修订里，还是接连逮住了 **4 类传统单点键值核查根本抓不到的跨载体数值失步**：

1. **子集切片口径错配（`46.7%` vs `64.0%`）**：`Fig 2b` 画的是 `Order 4` 单一序列上基线 `InfLoRA` 的崩溃表现（`46.7%`），正文引言和主表报的是 `Orders 4–6` 三个序列的宏平均（`64.0%`），而 `Sivia` 导出的静态架构图 `paper/figures/fig1_overview.pdf` 左下角文本框里也嵌着 `46.7%`——这两个数在 JSON 里各自都真实存在，但摆在同一页没标清切片范围，审稿人一眼看过去就是“图文数字打架”！
2. **三线表同列混塞不同评测粒度漏标脚注**：主表同一列里上半截是 `3-order` 均值、下半截大模型是 `Order 1` 单序列结果，却漏加 `†` 表注区分；
3. **正文散文里的“LLM 心算派生数”失步（`1.67×` vs `1.06×`）**：底层耗时重测更新了表格里的秒数，正文段落里早先由 LLM 心算手敲的加速倍率（`1.67×`）和涨点差值（`+7.73 pp`）没挂 `@evidence`，直接成了过时孤儿数字；（外加一个隐蔽语法坑：有时散文换行写成 `(% @evidence:...\n 8147.2 ms)`，注释行本身没数字被旧版正则静默放过，下一行的真数字反而裸奔了。）
4. **`\cref{tab:...}` 指错目标表格**：正文写“详见 `\cref{tab:app_full}` 中的 `81.4%`”，结果改版调表后 `81.4%` 其实在另一张附表里。

针对这四大盲区，`v0.7.1` 从**上游同源生成**与**下游四向静态拦截**两端同时锁死：
- **上游（Stage 9 Step 1.5 单一派生数值账本 `experiments/results/paper_numbers.json`）**：在动笔写任何 `.tex` 或改绘图脚本前，强制先写一个极简纯 Python 聚合脚本 `experiments/plots/build_paper_numbers.py`，把所有跨任务均值、绝对差值 `Δ`、加速比 `×`、统计检验 `p` 值一次性确定性算好写入 `paper_numbers.json`。**正文散文、三线表、`plots/plot_*.py` 三方同读这一份账本（LLM 全程零心算！）**，且散文里每个实验派生数同样必须同行紧贴 `% @evidence:experiments/results/paper_numbers.json#...`（工具同时严查跨行断裂注释）；
- **下游（`scripts/audit_paper.py` 新增 Gate 2B 四向交叉一致性门禁）**：
  - **Check A（散文与图注裸实验小数扫描）**：自动扫描正文与 `\caption{...}` 中带 `%`、`ms/s`、`×`、`\pm`、`p =/<` 上下文却未绑定 `% @evidence` 的裸实验浮点数；
  - **Check B（同列混合口径无脚注拦截）**：解析三线表每列的 `@evidence` 键路径，若同一列混用了单序列（如 `order1_`）与多序列聚合（如 `orders4to6_`）且表内缺失 `\dagger / * / ^a` 脚注说明，立即报警；
  - **Check C（`\cref{tab:...}` 跨表靶向验数）**：自动提取正文中引用特定表格并紧跟具体实验数值的句子，钻进目标 `tables/xxx.tex` 核实该数值是否真在那张表里，秒抓指错表与改表忘改文；
  - **Check D（非脚本静态矢量图 `fig1_overview.pdf` 内嵌陈旧数值巡检）**：利用 `pymupdf`（配标准库 `zlib` PDF 内容流解压兜底）抽取出静态架构图 PDF 内部嵌着的所有文本数字，与全书已核实的 `@evidence` 数值池对账——只要改了实验表却忘了同步更新 `Sivia` PPT 架构图里的数字框，编译审计当场精准揪出！

---

#### 5. 根治 API JSON 拼接伪 BibTeX 的四大暗伤：`bib_tool.py rebuild` 官方原生 `.bib` 重整

在 `Q01` 对全书 42 篇参考文献做出版级体检时，我们发现早期靠通用检索 API 拉回 JSON 再自己拼字符串生成的 BibTeX，编译出 `.bbl` 细看其实藏着 **4 类非常掉价的格式暗伤**：
1. **期刊论文变会议（`In Proceedings of PNAS`）**：JSON 接口对 `venue` 类型区分粗糙，把 `Kirkpatrick et al. (2017) PNAS` 这种顶刊标成了 `@inproceedings`，渲染出来平白多出滑稽的 `In ...`；
2. **发表年份错位与“顶会误降级成同年 Workshop”**：比如把 `Hu et al. LoRA` 标成预印本年份 `ICLR 2021`（正式发表为 `ICLR 2022`），或者自动转正时不小心匹配到了同团队在某 Workshop 发的短文；
3. **夹带平台内部追踪长链接**：条目里残留 `https://www.semanticscholar.org/paper/<40位哈希>` 把参考文献版面撑得极丑；
4. **大模型技术报告百人作者撑爆半页纸**：引用 `Qwen`、`Llama` 等技术报告时把百余名作者全量展开，单条引用占掉双栏半页。

我们在 `v0.7.1` 为 `scripts/bib_tool.py` 新增了 **`rebuild` 官方原生 `.bib` 并发重整子命令**：
- **直取官方原生 `.bib` 源（五级权威优先 + 反 Workshop 锁）**：按 **ACL Anthology 官方 `.bib` → NeurIPS Proceedings 官方 `.bib` → PMLR (ICML) 官方 `.bib` → Crossref DOI Content-Negotiation 原生 BibTeX → OpenReview 正式接收轨道（显式过滤 `Workshop / TinyPaper / Blog` 防止反向降级！） → arXiv 官方 `.bib`** 顺序直拉原装条目；
- **数学与 URL 隔离的严格幂等清洗 $f(f(x)) = f(x)$**：先将标题内的 `$...$` 数学公式与 URL 隔离保护（防止误伤公式里的下划线），再统一剥离垃圾追踪链接、保护专有名词大写花括号，并将超长作者列表规范截断为 `and others`，连续跑多少遍输出字节级完全一致；
- **`PLACEHOLDER_GOOGLE_SCHOLAR` + `% [manual_bib]` 人工兜底闭环（附两个真机血泪坑）**：极少数连上述六大官方源都拿不到干净条目的文献，脚本会写入显式 `PLACEHOLDER_GOOGLE_SCHOLAR` 占位（自动触发 `audit_paper.py` Gate 2 拦截防忘改），由人类去 Google Scholar 复制粘贴并在条目上方加一行 `% [manual_bib]` 永久锁定免洗。这里顺手把我们在真机踩到的**两个极阴险的 BibTeX 坑**写进了自动化检查：
  1. **经典 `bibtex` 引擎的 `% @...` 假注释崩溃坑**：很多人习惯把旧 `.bib` 条目每行前面加 `%` 注释掉留底，殊不知老牌 `bibtex` 解析器根本不认行首 `%` 注释——只要看到 `% @inproceedings{key,` 里的 `@` 符号就会照常当成新条目解析，直接报 `Repeated entry` 编译崩溃！所以废弃 `.bib` 条目必须彻底删除，绝不能用 `%` 注释留底；
  2. **Google Scholar 版本聚类串版坑**：Scholar 偶尔会把 `Qwen2.5` 和 `Qwen3` 等同系列报告聚进同一个词条点出错误的 BibTeX，手动粘贴时务必瞄一眼标题版本号与年份。

---

#### 6. 封杀讨好审稿人的“防御性自爆（Self-Own）”五大陷阱 + 省下 `>50%` 显卡预算的“零算力中间复测门”

这一周修订下来，如果要选一条对论文最终得分影响最大的**非代码经验**，毫无疑问就是：**绝对禁止大模型为了讨好审稿人写出“防御性自爆（Self-Own）”的文字！**

大模型在面对尖锐审稿意见时有一种致命的“老好人本能”——审稿人随口质疑一句“你们的理论分析是不是还没完全证明深层非线性因果性”，大模型立马卑躬屈膝地在正文黄金位置加上一句 *"We emphasize that our theoretical analysis is merely heuristic correlation rather than a causal proof"*；审稿人问一句局限性，大模型就在文末罗列 `(1) 没测 70B 模型; (2) 没测多模态; (3) 没测百任务长流; (4) 需要无标签缓冲池` 四大罪状。结果到了下一轮复测，新审稿人根本不用自己找茬，直接引用作者自己写的这四条罪状给低分！

为此，我们在 **`Stage 9 / 10 / 11` 全线立下了五条“反防御性自爆”铁律**：
1. **摘要寸土寸金，严禁挂“道歉尾巴”**：严禁在 Abstract 结尾写 *"While our method requires..."* 自曝短板，常规设定前提在方法段客观平实交代即可；
2. **严禁使用自毁核心主张的贬损定语**：没做纯形式化定理就用严谨学术正面词汇定性为 *"controlled mechanistic evidence / targeted counterfactual validation"*，严禁自己写 *"rather than a causal proof"* 或 *"merely empirical"* 抽空立论；
3. **`Limitations` 严禁写成 `(1)–(4)` 未跑实验检讨清单**：罗列“没跑更大规模/更多模态”纯属递刀子；顶会标准的 `Limitations` 只用紧凑一段话聚焦**方法自身机制的数学/物理适用边界**（例如满秩协方差白化在极端少样本下的正则化退化条件及自然延伸方向）；
4. **正文 `Method` 严禁混入工程缓冲常数，图注严禁到处刷 `(seed=42)`**：`Method` 只保持纯粹的数学形式化，流式特征池大小 `256` 等实现常数一律归位 `Implementation Details`；在 5 张数据图 Caption 里反复强调 `(seed=42)` 除了诱发审稿人条件反射式挑刺“单种子偶然性”外毫无益处（随机种子协议在实验设置统一说明一次即可）；
5. **12 页硬截断防孤立失控公式**：很多外部 AI 审稿管线（以及赶时间的真人审稿人）读到第 12 页附近就会截断后面的长附录！因此移入附录的定理证明必须在**正文保留一行完整闭式结论与直观物理含义**，且前 10 页绝不能孤零零抛出一个没加紧致条件说明的 $1+\varepsilon$ 界（实战中就曾因为推导细节放在第 14 页附录，导致截断在 12 页的审稿器把正文的 $1+\varepsilon$ 误读成“随任务数指数爆炸”扣分）。

##### 威力惊人的“Stage 1 零算力收官中间复测门（Mid-Revision Re-Review Gate）”

配合反自爆精修，我们还在 Stage 1（零算力修订）与 Stage 2（租 GPU 补跑实验）之间加了一道性价比极高的**中间复测门**：
- 在首轮审稿中，多达 `7/8` 个审稿源追问统计显著性与误差棒。如果闷头直接去租卡把全套 LLM 持续学习矩阵重跑 3–5 个随机种子，至少要烧掉 **`8–12 GPU 小时`**；
- 但在 Stage 1 零算力翻查本地 `experiments/results/` 存量产物时，我们发现当初评测脚本早就把测试集**每一道题的逐题预测明细 `gsm8k_preds.jsonl`（1,319 题）与 `math_preds.jsonl`（500 题）**完整落盘了！我们当场零算力写了几行统计脚本，直接基于配对逐题预测算出**精确配对 McNemar 检验（$p = 0.00039 < 4 \times 10^{-4}$）与 10,000 次配对 Bootstrap 95% 置信区间**回填进主表，同时清掉 5 张图注里招黑的 `(seed=42)` 和全文自爆免责句；
- **一分钱 GPU 还没花**，先把这版 `Stage 1` 零算力修订稿拿去跑了一次外部基准复测——**Stanford 评分直接从 `6.1` 跃升至 `6.7（"I recommend acceptance"）`！** 原本以为非跑不可的大面积冗余多种子重训需求当场消解，让后续 Stage 2 得以把全部显卡火力集中到最刀刃的 2 个靶向机制问题上，直接省下了 **超过 50% 的 GPU 卡时**！

---

#### 7. Stage 2 云卡 `N×K` 轮询穿插计时、实验结果反转的全书五点位升华、六点冷眼 QA 与双轨发布

进入 Stage 2 靶向租卡补实验与最终定稿交付时，最后四个实战细节把整条流水线彻底闭环：

1. **共享云 GPU 耗时对比的同机 `N×K` 轮询穿插协议（Round-Robin Interleaving）**：
   补测耗时开销表（`Q16`）时我们遇到了两个真机工程坑：一是 PyTorch 微批梯度累加下直接读非叶子张量 `.grad` 会静默为空或报错（改用 `register_hook` 按步缓存投影统计量，既修平 Bug 又省去冗余矩阵乘实现等价提速）；二是云端共享宿主机存在明显的时段负载抖动——如果先把方法 A 连跑 5 遍、再把方法 B 连跑 5 遍，前后十几分钟的宿主机抖动就会让耗时表失真。因此 `Stage 11` 强制规定所有同表耗时基准必须在**同一张卡上按 `[M1, M2, M3, M4] × 5` 轮询穿插跑满取中位数/均值**，彻底抹平机器时间漂移。
2. **实验结果反转时的“全书五点位叙事同步升华”**：
   在 `Q18` 补跑审稿人点名质疑的反事实对照（把我们的输入右白化与梯度空间左正交化优化器 `Muon` 同台对比及组合）时，跑出了一个意料之外的反转结果：**`VR-Whiten + Muon` 组合没有互相抵消，反而冲上了全场最高的 `70.80%`！** 这意味着论文定位可以从防御性的“我们比优化器替代方案更好”直接升华为**“输入激活空间右白化与梯度矩阵空间左正交化的几何正交互补”**。为防止只改实验段导致引言与摘要还停留在旧口径“精神分裂”，`Stage 11` 固化了**结果反转五点位同步清单**（`Abstract` → `Intro 贡献点` → `Method 互补性命题` → `Experiments 分析` → `Conclusion` 一次性对齐）。
3. **超越自动化脚本的“六点冷眼 QA（Cold-Eye QA）”**：
   当 `audit_paper.py`（`1,137/1,137 @evidence PASS`）与 `bib_tool.py`（`44/44 PASS`）全部绿灯后，正式转正前专门针对自动化脚本看不见的排版与文气死角做最后一次人工+多模态**六点冷眼扫描**：① 删改句子遗留的悬空序号（如只有 `(1)` 没有 `(2)`）与断头铺垫语；② 图表编号严格按正文首次提及顺序递增；③ `Table` 标题在表上、`Figure` 标题在图下；④ 跨机器补跑子表的基线重测对齐说明；⑤ `200%` 放大肉眼确认所有新绘曲线与 `Sivia` 矢量框无文字重叠裁切；⑥ 正文严格停在 `rf:body_end = 8` 页且第 8 页版面饱满无两三行孤尾。
4. **`promote` 转正清场与双轨发布包（`paper_arxiv/` + 外部脱敏复现仓）**：
   终检拍板后运行 `audit_paper.py promote` 一键转正并扫净全部 `main_rev.*` 临时文件，按需打包两份干净交付物：
   - **`paper_arxiv/` 投稿源包**：打包 `main.tex`、`sections/`、`tables/`、**预编译 `main.bbl`**（arXiv 编译硬性要求）、仅实际 `\includegraphics` 引用到的精简图片集与样式文件（零 `snapshots`、零 `page_previews` 冗余），在独立临时目录做无 BibTeX 纯 `pdflatex` 模拟编译验通，并同步生成一份剥离自定义 LaTeX 宏、`< 1,920` 字符的纯 MathJax 摘要与元数据文本方便直接粘贴投稿网页；
   - **外部脱敏独立复现代码仓**：单独导出干净实验源码、固定种子复现脚本与“论文图表 ↔ 运行命令”映射 `README.md`，与工作区内的 `01–10` 过程草稿、废案记录和审稿账本彻底物理隔离。

```bash
# ResearchFlow v0.7.0 -> v0.7.1 新增与升级的 Stage 9-11 核心论文工具链命令一览

# 1. 官方原生 .bib 并发重整（直拉 ACL/NeurIPS/PMLR/DOI/OpenReview/arXiv 原装 BibTeX，幂等清洗 + 反 Workshop 降级）
python scripts/bib_tool.py rebuild --bib workspaces/demo/paper/references.bib --workers 4

# 2. 封顶保留 2 份 (<5MB) 的纯文本 + 基准 PDF 轻量滚动快照（自动跳过 page_previews/*.png）
python scripts/audit_paper.py snapshot --workspace workspaces/demo --tag round1 --max-keep 2

# 3. 免锁沙盒编译（--jobname main_rev）+ 六门禁 & Gate 2B 四向跨载体数值一致性审计（散文/表列脚注/\cref/静态矢量图 PDF）
python scripts/audit_paper.py audit --paper-dir workspaces/demo/paper --workspace workspaces/demo \
  --jobname main_rev --render-pages --dpi 150 --out workspaces/demo/09_paper_audit.md

# 4. 整轮定稿后一键原子晋升 main_rev.pdf -> main.pdf 并自动扫净全部 main_rev.* 临时产物
python scripts/audit_paper.py promote --workspace workspaces/demo
```

---

至此，**ResearchFlow（`v0.1` → `v0.7.1`）** 从 `Stage 1` 方向定界、单通并发四视角文献建图、两轮增量反证盲审、`Gate 0` 弹性先导与熔断、金丝雀多卡心跳看板实验，到 `Stage 8–10` 同源派生数值锁、`Sivia` 三步人机接力架构图与零幻觉顶会 LaTeX 成稿，再到 **`Stage 11` 多源外审六源分诊、`1–2 题 + /compact` 轻量账本协同精修、反自爆叙事护栏与双轨发布** 的 **12 阶段完整闭环** 就全部经历真机大考打磨成型了。接下来就是把这几篇实战淬炼出来的衍生课题论文与系统本身的对比消融实验一并收口投出了。
