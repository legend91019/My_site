---
title: "工欲善其事必先利其器——打造自己的auto-research工作流(二)，实验阶段的升级"
summary: "暂无"
date: 2026-11-28
tags: ["harness", "workflow"]
category: "代码写作"
draft: false
---

首先就是这个gemini carbon真的挺好用的，还有就是idea部分真的很让我惊艳和满意，现在开发节奏大概是3天一个模块吧，本质workflow和prompt工程hh，但是效果确实不错。然后加上实验什么的，估计本系统的论文在年底之前就能出来，由此衍生的几篇auto论文我会把中间产物和最终论文公布在另一个仓库中，然后估计一起投icml了

下面的参考仓库部分我让gemini neon写的初稿

---

## 实验设计、编码与执行监控阶段：参考仓库拆解

承接上一篇对 idea 阶段的拆解，这一篇我们聚焦到科研工作流里最容易“写得出但跑不通、跑得通但结果假”的一段：**实验设计 → 编码实现 → 实验执行、监控与修错**。

和上一篇一样，我们先沿着 [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw) 的真实源码与产物把每个环节扒透，再简明对比 [autoresearch](https://github.com/karpathy/autoresearch)、[AI-Scientist-v3](https://github.com/SakanaAI/AI-Scientist-v3)（含 v1→v3 演进）、[AgentLaboratory](https://github.com/SamuelSchmidgall/AgentLaboratory) 和 [AI-Researcher](https://github.com/HKUDS/AI-Researcher) 的做法，把各家怎么设计实验、怎么写代码、怎么跑以及怎么防翻车讲清楚。

---

### AutoResearchClaw

在 AutoResearchClaw 的 23 阶段流水线里，实验环节横跨 **Phase D（Stage 9–11：实验设计、写代码、资源规划）**、**Phase E（Stage 12–13：跑实验、迭代改代码）**，外加一套跑在结果分析后的**事后诊断修复环**和一个外部进程看门狗脚本。下面按真实代码的执行顺序，把每个阶段**输入了什么、有没有检索或读论文、具体怎么跑、输出了什么**彻底拆清楚。

#### Phase D：实验设计与代码生成（Stage 9–11）

##### Stage 9 EXPERIMENT_DESIGN（实验设计，HITL Gate 门禁阶段）

这一阶段分成**两半**先后执行：前半段是单次 LLM 调用生成初版 `exp_plan.yaml`，后半段（仅机器学习课题开启）再跑一个 `BenchmarkAgent` 去补数据集、基线和现成代码片段，最后合并裁剪落盘。

**1. 前半段：`exp_plan.yaml` 是怎么生成的？**

- **有没有联网检索或读论文？** **完全没有。** 这一步不调任何外部搜索工具，也不读前面 Stage 4–7 抓回来的原始论文、知识卡片或综述，纯粹是一次无工具的单轮 LLM 调用。
- **具体输入了什么？** 代码通过 `_build_context_preamble()` 和规则拼接，往 Prompt 里塞进以下 4 块本地文本：
  1. `config.research.topic`、`domains`，以及此前各阶段若有的人工指导 `hitl_guidance.md`；
  2. **Stage 1 的 `goal.md`**（截断取前 `2,200` 字符）；
  3. **Stage 8 的 `hypotheses.md`**（在开头上下文里截断塞了一次前 `2,200` 字符，到 Prompt 末尾又把整份 `hypotheses.md` 全文再传了一遍）；
  4. **规则拼出来的工程约束块**：内置数据集指南、若主题含强化学习关键词则加 RL 环境约束、按关键词匹配加载的本地框架文档片段（上限 `4,000` 字符）、硬件与时间预算说明（顺手算出单条件参考时长 `time_budget_sec × 0.7 / 6`）以及预缓存数据集名单（`CIFAR-10 / CIFAR-100 / MNIST` 等）。
- **核心提示词要求什么（`prompts/ml.py` 的 `experiment_design`）？**
  - 要求输出包含 `objectives, datasets, baselines, proposed_methods, ablations, metrics, risks, compute_budget` 8 个字段的 YAML；
  - 强制所有方法名必须从 `hypotheses.md` 里衍生，不能写 `baseline_1` 这种占位名，并且**每个基线和拟议方法都必须附带 `implementation_spec`**（Python 类名、方法列表、3–10 步伪代码、损失函数公式、默认超参），每个消融必须写明删了什么、代码上怎么改；
  - 强制实验规范：至少 5 个随机种子（推荐 10 个）、至少按 2 个场景因子做分层测试、预算 ≤ 1 小时时总实验条件不超过 8 个且总预计耗时 `< 预算 × 0.8`。
- **解析与容错**：拿到模型回复后，程序按“抽 YAML 代码块 → 全文解析 → 抓取固定字段行 → 简短重试一次 → 正则从 `hypotheses.md` 抠方法名 → 硬编码占位模板”的顺序兜底；如果解析出来却既没基线也没方法/消融，就直接暂停流水线（`PAUSED`）。


**2. 后半段：`BenchmarkAgent` 是怎么调研并介入的？**

初版 `plan` 生成后，如果检测到课题属于机器学习领域且处于 `sandbox`/`docker` 模式，会接着启动 `BenchmarkAgent`。注意：**它同样不读前面阶段的论文或知识卡片**，只接收 `topic`、`hypotheses.md` 和初版计划里的 `objectives` 三段文本，内部串行跑 4 个小角色（一次运行约调 5–7 次 LLM）：

1. **`Surveyor`（调研员）—— 按三级优先级找候选数据集和基线**：
   - **第一级（本地静态查表，不联网）**：拿 `topic` 和 `hypothesis` 做小写关键词子串匹配，去翻仓库内置的一份手工字典 `researchclaw/data/benchmark_knowledge.yaml`（里面按图像分类、文本分类、问答、大模型微调、强化学习等十几个大类，提前写好了常见数据集、基线和“必选基线”），把命中的条目直接捞出来；【就这个问题我觉得开发人员根本就没动脑子，首先的问题就是这个表不可能一直维持，其次就是Benchmark你列表就算了，基线这东西也能列表吗？我相信做过研究的同学都有自己的判断。】
   - **第二级（联网查 HuggingFace Hub，只查数据集）**：如果装了 `huggingface_hub` 且默认开启联网，就按匹配到的任务类别以及从 `topic` 拆出的 1–3 个词，调用 `HfApi().list_datasets(sort="downloads", limit=10)` 按下载量抓一批数据集（**只抓数据集，不搜论文也不搜基线方法**）；
   - **第三级（LLM 兜底）**：**只有**本地字典和 HuggingFace 一条都没匹配到时，才调一次 LLM 让它凭训练记忆推荐数据集和基线。
2. **`Selector`（筛选员）—— 规则过滤 + LLM 选定**：
   - 先用代码按联网策略、数据集体积和缓存层级过滤一遍，再按“预缓存 > 本地字典 > HuggingFace > 下载量”排序；
   - 把排完序的前 15 个数据集和前 10 个基线喂给 LLM（提示词要求选 1 个主数据集、0–2 个次数据集和 2–4 个同领域竞品基线，不许把 SGD/Adam 这类优化器当基线，输出 JSON）；最后还会把本地字典里标为 `required_baselines` 的条目强行补进列表。
3. **`Acquirer`（写代码片段）**：
   - 调两次 LLM，分别根据选定的清单生成现成的 `get_datasets()` 数据加载代码和 `get_baselines()` 模型构建代码；再用纯 Python 模板拼出数据下载脚本 `setup.py` 和额外依赖 `requirements.txt`。
4. **`Validator`（静态 + LLM 审查）**：
   - 依次对上面生成的代码片段做 `ast.parse()` 语法检查、`import` 依赖检查和一次 LLM 代码审查（查 API 用法、数据切分和张量维度）；如果审出严重错误，会把报错塞回给 `Acquirer` 重写，最多循环 2 轮。

**3. 合并、裁剪与门禁落盘**

`BenchmarkAgent` 跑完后把完整结果存为 `stage-09/benchmark_plan.json`（供 Stage 10 写代码时直接引用），并立刻把选出来的数据集**覆盖**进 `exp_plan.yaml` 的 `datasets`，把选出来的基线**插到原 `baselines` 列表最前面**去重。紧接着程序会按时间预算做硬裁剪（预算 ≤ 1 小时总条件数上限 8 个，超出就按顺序截取列表前半段），最后写出 `stage-09/exp_plan.yaml`。作为人工门禁阶段，如果人类拒绝则会回滚到 Stage 8。

**顺带看两个源码和真实产物里暴露出的问题：**
- **硬件信息写死**：Stage 1 明明把本机真实硬件写入了 `hardware_profile.json`（比如上一篇里的 8GB `RTX 5060 Laptop`），但 Stage 9（`_experiment_design.py:L192-196`）根本没读这个文件，直接把提示词里的显卡写死成了 `NVIDIA RTX 6000 Ada (49140 MB VRAM)`，导致方案全是照着 48GB 专业卡估算的。
- **`BenchmarkAgent` 关键词误匹配 + 强行覆写**：在上一篇“免训练 AI Agent 改进（Training-free）”的真实运行里，`Surveyor` 靠子串匹配命中了本地字典的 `llm_finetuning` 和 `question_answering`，捞出了 `MMLU / HellaSwag` 和 `BERT-base QA / LoRA / QLoRA`——连 `Selector` 自己在 `benchmark_plan.json` 的理由里都写了 `CRITICAL MISMATCH` 且 `validation_passed: false`，主流程依然把它们覆写进 `exp_plan.yaml`，又被后面的截断器砍掉了排在后面的原方案基线，最终变成下面这样上下矛盾的产物：

> ```yaml
> ablations:
>   - name: uniform_role_rotation
>     datasets: [truthfulqa_adversarial]   # 原本按 Stage 8 假设设计的任务
> baselines:
>   - BERT-base QA                         # BenchmarkAgent 强行插队后经截断只剩这两项
>   - LoRA
> datasets:
>   - MMLU
>   - HellaSwag
> compute_budget:
>   gpu_available: NVIDIA RTX 6000 Ada (49140 MB VRAM)
> ```

【我说我自己做实验的时候为啥总是和我说我的RTX 6000 Ada的事情】

---

##### Stage 10 CODE_GENERATION（代码生成与静态体检）
【我觉得代码生成这个部分，你的输入真的要控制成这样吗，反正我觉得是有点反直觉的。说白了我觉得Claw的问题在于太依赖状态机和阶段成果了，其中阶段成果也没搞明白，出现了前后阶段成果矛盾，生成了但是不使用，用的位置不好等问题】
- **输入了什么？有没有联网查代码？**
  - 主要输入是：`topic`、`stage-09/exp_plan.yaml`、`stage-01/hardware_profile.json`（这一步才真正读了硬件文件）、按关键词加载的本地框架 API 文档（上限 `8,000` 字符），以及上一步 `BenchmarkAgent` 产出的 `benchmark_plan.json`（把现成的 `data_loader_code` 和 `baseline_code` 整段拼进提示词，要求代码生成时直接用）。**同样不读前面阶段的论文原文。**
  - **什么时候会联网搜 GitHub？** 只有当领域检测判定课题属于**非机器学习领域**（如物理、生物等）且开启 `CodeAgent` 时，才会启动 `CodeSearchAgent` 上 GitHub 搜开源仓库、读关键源码并抽取 API 用法模板；常规 ML/LLM 课题默认不搜 GitHub。
- **具体怎么生成代码？（三条逐级回退路径）**
  1. **外部编程 Agent（Beast Mode / OpenCode，可选）**：先对实验复杂度打分，高于阈值就直接调用外部 OpenCode 命令行 Agent 进工作目录自由写代码，失败则回退到内置 `CodeAgent`；
  2. **内置 `CodeAgent`（默认开启，`code_agent.py`）**：把写多文件项目拆成 4 个清晰步骤：
     - **Step 1 画架构蓝图**：输入 `topic` 和 `exp_plan.yaml`，调 LLM 先吐出一份 YAML 蓝图，定好拆成哪几个 `.py` 文件、先后生成顺序、每个文件的类/方法伪代码与张量形状；
     - **Step 2 按依赖逐文件生成 + `CodeMem` 记忆**：按蓝图顺序一个文件一个文件调 LLM 写代码。每写完一个文件，程序用 AST 自动抽一份结构化摘要（`CodeMem`，记录类名、函数名、参数和导入）；写下一个文件时，把**完整蓝图 + 已写依赖文件的 `CodeMem` 摘要 + 直接依赖文件的完整源码 + `exp_plan.yaml`（截断至 4,000 字符）**一起送进 Prompt，保证跨文件接口对齐；
     - **Step 3 静态硬检 + 沙盒试跑修错（Exec-Fix）**：先做 AST 硬校验（查语法、空壳消融子类、硬编码指标、`main.py` 缺入口、跨文件 `import` 符号缺失，有严重问题最多定点修 4 轮）；随后把整套文件**真丢进沙盒试跑（限时 60 秒，最多 3 轮）**，一旦崩溃就从 `stderr` 定位出错文件和行号，把报错窗口喂回给 LLM 定点修改；
     - **Step 4 双轮审查**：最后再让 LLM 扮演 Reviewer 给全套代码打分挑错，有严重问题就让 Coder 修改，最多 2 轮（代码里还预留了一个默认关闭的多候选树搜索开关）。
  3. **传统单次生成（Legacy）**：关掉 `CodeAgent` 时，一次对话让模型按 ```` ```filename:xxx.py ```` 格式吐出全部文件；彻底解析失败时，会兜底落盘一段用 `numpy` 跑 10 维随机数的占位脚本。
- **写盘后的四道统一“体检关卡”**：不管走哪条路径，写入 `stage-10/experiment/` 前后还会统一过四关——① 逐文件语法与安全扫描（禁 `subprocess`、`requests`、`eval` 等，最多修 5 次，修不好直接阻断）；② 深度质量扫描并自动修复部分变量作用域隐患（抓 `forward()` 里新建网络层、复制粘贴假消融、NumPy 2.0 废弃 API 等，触发 1 轮修复）；③ **主题对齐复核**（把文件清单 + `main.py` 全文 + 其余文件的导入与类/函数签名发给 LLM 判断是否跑题，不对齐最多整套重写 2 次，仍偏题直接判阶段失败）；④ **消融去重检查**（检出雷同实验组则要求重写并在启动时打印 `ABLATION_CHECK` 自检行）。
- **实现上的小坑**：`_code_generation.py:L478-487` 无论有没有 GPU 都无条件往提示词里硬拼了一句 `"The experiment MUST be self-contained and runnable without GPU"`，容易与前面的 CUDA 提示冲突，把模型带偏成玩具级 CPU 脚本。

##### Stage 11 RESOURCE_PLANNING（资源与任务调度）

- **输入与流程**：只读取 `exp_plan.yaml`，调一次 LLM（`json_mode=True`）输出一份包含任务顺序、依赖、预计分钟数和 GPU 数的 `stage-11/schedule.json`（解析失败就回退到 2 条任务的默认模板）。
- **实际落地情况**：在 `sandbox` 和 `docker` 模式下，Stage 12 只是把 `experiment/main.py` 当成一个整体脚本一把梭执行，**并不会真的按 `schedule.json` 拆任务或调度多卡**（目前只有不跑真代码的 `simulated` 模拟模式会拿它来按条编造假指标）。

---

#### Phase E：实验执行、迭代调优与监控修复（Stage 12–13 + 监控/返工环）

##### Stage 12 EXPERIMENT_RUN（主实验执行）

- **输入与运行流程**：读取 `stage-10/experiment/` 里的全套代码，根据配置的 `experiment.mode` 选择执行环境：
  - **本地子进程（`sandbox`）**：开跑前先扫一遍全部 `.py` 的 `import` 自动补装缺失包，把代码拷到临时目录后本地拉起 `python -u main.py`；
  - **Docker 容器（`docker`）**：支持 GPU 直通、挂载宿主机预缓存数据集与 HuggingFace 缓存，容器启动脚本固定按**三段顺序**执行——先 `pip install requirements.txt` → 再跑 `setup.py` 下载数据集 → 最后（按配置可用 `iptables` 断网）执行 `python3 main.py`；
  - **远程 SSH（`ssh_remote`）等其他模式**：通过 `ExperimentRunner` 走循环执行引擎，其中 SSH 沙盒会把文件 `scp` 上传到远程 GPU 机、`ssh` 远程执行完再清理远程临时目录。
- **统一的底座注入与结果回收**：
  1. **注入不可变评估底座（`experiment_harness.py`）**：沙盒每次开跑前都会强制塞进一份禁止被项目代码覆盖的 `experiment_harness.py`（借鉴自 `autoresearch`），提供时间守卫（用到 80% 预算提醒脚本提前存盘退出）、NaN/Inf 熔断（累计 5 次直接退出）和 `results.json` 写入接口。
  2. **取数与防空跑门禁**：跑完后优先读 `results.json`，没有就用多套正则从标准输出里捞 `SUMMARY condition=X ...` 或 `condition=X metric: 0.85` 等数字，写入 `stage-12/runs/run-1.json`。为了防止脚本秒崩还继续往下瞎写论文，Stage 12 加了硬拦截——只要运行失败、输出里含崩溃信号、或者不到 30 秒就结束且一个有效浮点指标都没拿到，直接判 `FAILED` 叫停。

##### Stage 13 ITERATIVE_REFINE（迭代改代码重跑）
【太随意】
- **输入了什么**：读取 Stage 12 的运行记录 `runs/*.json`（每条 `stdout` 截断保留最后 30 行 / `2,000` 字符，`stderr` 保留最后 50 行 / `2,000` 字符）、当前最优全套源码 `best_files`，以及 `exp_plan.yaml`（截断前 `4,000` 字符作为锚点，防止模型偷偷改名或删实验组）。
- **每轮怎么跑（最多 10 轮）**：
  1. **自动诊断插提示**：发给 LLM 前，代码先检查三件事——输出缺 `condition=` 标签就催它补齐多组对比；连续两轮主指标逼近满分（如 `> 0.99`）就判定基准太简单要求加难；上一轮超时且无指标就注入大幅降规模的提示；
  2. **生成新版并合并**：把锚点计划、当前最优源码和运行日志塞进 `iterative_improve` 提示词，让 LLM 输出修改后的文件，并与原项目辅助文件合并（如果模型不小心把 `main.py` 里的 `if __name__ == "__main__"` 删掉了，代码还会自动从旧版拼回来）；
  3. **验语法 → 跑沙盒 → 当轮修报错**：过一遍静态检查（不过则修 1 次）后落盘为 `experiment_v{i}/` 并丢进沙盒重跑；如果跑完检测到 NaN/Inf 或报错，**本轮立刻再调一次 LLM 带着报错修代码并补跑一次**；
  4. **择优保留与早停**：主指标变好就覆盖 `best_files`；连续 2 轮没涨点就判定收敛停机，连续 3 轮拿不到任何指标就中止，整阶段总耗时超过单次预算的 `1.5` 倍也会硬停。最终把表现最好的一版存为 `stage-13/experiment_final/`。

##### 监控与事后诊断修复：弱过程监控，重事后返工

1. **运行中缺少实时监控**：无论是本地子进程、Docker 还是 SSH 远程执行，底层都是同步阻塞的 `subprocess.run(..., timeout=time_budget)`。也就是说，**脚本一旦跑起来，系统就只能干等到它自然结束或超时被强杀**——中途看不到实时的训练曲线、显存占用，也无法在发现跑偏时半路干预。
2. **外挂进程看门狗（`sentinel.sh`）**：仓库提供了一个独立的 Bash 守护脚本，每 60 秒轮询主流程每跑完一个阶段才会更新的 `heartbeat.json` 和进程 PID；一旦进程挂了且心跳超过 5 分钟没更新，就自动执行 `--resume` 断点重启（最多 5 次）。它管的是“主流程别意外断掉”，不管单次实验跑得健不健康。
3. **事后诊断 + 3 轮返工修复环（位于 Stage 14 结果汇总之后）**：
   - `experiment_diagnosis.py` 用规则一口气排查 **14 类实验故障**（缺包、权限错误、GPU OOM、超时只跑完部分条件、退化用合成假数据、不同组结果完全一样、种子数不够、准确率接近随机等）；
   - 如果跑完的条件数或种子数达不到写完整论文的门槛，就触发 `experiment_repair.py` 进入最多 **3 轮“结构化诊断单 + 当前源码（每文件截断至 5,000 字符）→ LLM/OpenCode 定点修代码 → 重跑沙盒 → 重新评估”**的返工闭环（若是超时引发的，还会自动指导砍掉次要消融、减少 epoch 和种子数来保住主实验）；
   - 最后在所有轮次里选完成度最高的一版；若 3 轮后仍救不回来，就把后续论文写作自动降级为“初步研究”或“技术报告”。到了 Stage 15 科研决策时，还允许触发最多 2 次全局回滚（`REFINE` 退回 Stage 13 重跑，或 `PIVOT` 退回 Stage 8 重想假设）。

总体看下来，AutoResearchClaw 的实验链路把大量精力花在了“生成前的提示词约束、落盘后的静态体检，以及跑完后的 14 项诊断和 3 轮返工”上；但核心短板同样清楚——**设计阶段脱离真实文献、编码和运行彼此黑盒（干等超时、缺乏实时监控），而且几个补丁模块之间容易互相覆盖打架**。

---

接下来简要看看另外四个参考仓库在实验设计、编码、执行和监控上各走了什么路子。

### autoresearch

**一句话定位：** 极简主义的代表——没有单独的“实验设计阶段”，直接把设计、编码、执行和筛选压成一个**单文件 + 5 分钟限时 + Git 推进**的无限循环。

- **设计 & 编码**：人类事先在只读的 `prepare.py` 里把数据集、分词器和唯一真实评测函数（`val_bpb`）全部锁死，只开放一个 `train.py` 给 Coding Agent 修改。Agent 每次只做一个具体小改动（架构、优化器或超参），先 `git commit` 留底再跑。
- **执行 & 监控**：单卡固定跑 **5 分钟墙钟训练时间**，启动命令强制要求把全部输出重定向到日志文件（`uv run train.py > run.log 2>&1`），明确禁止刷屏撑爆上下文；跑完只用 `grep` 抽两行关键结果（`val_bpb` 和峰值显存 `peak_vram_mb`）记入 `results.tsv` 账本。
- **异常处理与留弃**：如果 `grep` 没捞到结果说明崩了，才 `tail -n 50 run.log` 看最后 50 行报错栈决定小修还是放弃；超过 10 分钟没结束就直接强杀并按失败处理。最终只看一条朴素规矩——**指标变好（且代码复杂度值得）就保留提交继续往前走，否则直接 `git reset` 回滚**。

这套做法没有花哨的多 Agent 角色，但“不可变评测底座 + 日志隔离防爆上下文 + Git 管实验版本”这三招非常干净，值得直接借鉴。

---

### AI-Scientist-v3（附 v1 → v2 → v3 演进对比）

**一句话定位：** 三代系统的变化非常直观地反映了社区在实验执行层上的升级路径——从“**单脚本串行打补丁**” → “**树搜索并行试错**” → 进化到 v3 这种“**全权限命令行 Coding Agent + 严格合约沙盒 + 工业级 GPU 资源隔离**”。

- **v1（线性串行补丁）**：基于人类给好的模板代码 `experiment.py`，让 Aider 每次改一点，用 `subprocess.run` 串行跑 `python experiment.py --out_dir=run_i`（最多 5 次、单次限时 2 小时）。跑崩了就把最后 1500 字报错喂回去修，成功了就读 `final_info.json` 接着跑下一项，几乎没有过程监控。
- **v2（四阶段树搜索 BFTS）**：去掉固定代码模板，把实验拆成四个递进阶段——① 跑通基础版 → ② 调参并补 2 个新数据集 → ③ 探索创新改进 → ④ 做消融实验。每个阶段用“最佳优先树搜索”并行拉起多个候选代码分支同时执行，失败节点走专门的 debug 分支修错，再由大模型评审决定什么时候切入下一阶段。
- **v3 / The Agentic Scientist（最硬核的工程隔离与监控）**：
  - **执行方式彻底 Agent 化**：整个实验被切成清晰的阶段链（`任务起草 → 主探索循环 → 自动消融变体 → 密封终测 → 事后分析`），不再靠 Python 脚本自己切代码块、调单轮 API，而是直接用 Docker 拉起真正的命令行 Coding Agent（Claude Code / Codex / Gemini CLI）进沙盒自主写代码、调试、修环境。
  - **执行校验与过程管控（5 个仓库里最严谨）**：
    1. **双门槛验收**：每轮改动必须跑过外部只读裁判 `evaluate.py` 且打赢历史最高分“擂主”，同时通过源码关键词检查，确保模型没有嘴上吹创新、代码里写空壳；
    2. **有界进程控制（`bounded_process.py`）**：严格限制子进程执行超时和标准输出/报错的总字节上限，防止失控日志撑爆内存，并在结束或超时后确认子进程树被完整回收；
    3. **GPU 租约与自动隔离（GPU Lease & Quarantine）**：这是 v3 最具工业级水准的监控设计——它按显卡真实的物理 UUID 上锁分配（支持多 worker 各占独立 GPU 切片），并在启动容器前先写持久化“所有权日志”；一旦某次实验异常崩溃、系统没法确认容器和显存已经安全清理干净，就会自动把这张卡打入**隔离区（Quarantine）**禁止后续任务复用，彻底防止僵尸进程污染下一次实验。

---

### AgentLaboratory

**一句话定位：** 走“**对话准备数据 + 单脚本反复改代码刷分（`MLESolver`）**”的轻量化路线，没有容器隔离，连实验好坏都交给大模型裁判打分。

- **设计到编码拆成两步**：
  1. **数据准备（`data_preparation`）**：软件工程师 Agent 和机器学习工程师 Agent 来回对话，调用工具去 HuggingFace 搜数据集，写出 `load_data.py` 后立刻试跑（限时 60 秒），没报错才允许提交（支持开启人工介入打回）。
  2. **实验编码与迭代（`running_experiments`）**：把 `load_data.py` 拼到前面，交给核心模块 `MLESolver` 做多轮迭代。模型只能用两种工具改代码：按行号局部替换（`EDIT N M`）或整份重写（`REPLACE`）。
- **执行、监控与打分**：每次改动都会通过 Python 的 `multiprocessing` 开一个本地子进程直接跑一遍（默认超时 600 秒，超时就 `terminate()` 强杀）；一旦运行报错，就先交给专门的修补器重试修复。最有意思但也最让人担心的设计在于它的评估——**没有解析具体客观指标，而是把研究计划、完整代码和打印输出一股脑喂给一个充当“教授”的 LLM 打一个 `0~1` 的主观综合分**，按这个分保留历史最佳版本。

这套设计的优点是交互直观、人类随时能插手；短板是既没有容器和显卡监控，又把所有实验挤在单个脚本里，面对多文件或长时间 GPU 训练任务会非常吃力。

---

### AI-Researcher

**一句话定位：** 全程在**常驻 Docker 容器**里干活，核心亮点是“**先翻懂前人参考代码再规划 → 强制 2 个 epoch 冒烟验收过关后再跑全量 → 跑完分析再补消融**”的渐进式工程节奏。

- **设计与编码贴近真实科研**：在写代码前，系统已经把参考论文的源码和 GitHub 仓库下载到了容器工作区，并整理出代码调研笔记。接着 `Coding Plan Agent` 结合数据集与基线说明写出详细实施计划，交由 `ML Agent` 在容器内按规范目录（`data/`、`model/`、`training/`、`testing/`、`run_training_testing.py`）落地，明确要求实现笔记里的每一个概念、禁用占位符代码。
- **最值得借鉴的“两阶段渐进执行”**：
  1. **2-Epoch 冒烟与审校闭环**：`ML Agent` 不会一上来就跑几十个 epoch 烧卡，而是先挑一个最轻量的真实数据集，在 GPU 上完整跑通 **2 个 epoch 的训练与测试**；跑通后交由 `Judge Agent` 对照论文公式和方案逐项审查实现有没有漏掉关键模块，没审过就原地修改重跑，直到审过为止。
  2. **全量运行与增量补实验**：逻辑验收通过后，只允许改大 epoch 数正式跑全量统计结果；拿到结果后再进入“**实验分析 Agent 写报告并规划消融/敏感性实验 → `ML Agent` 原地补脚本跑出真实数据**”的多轮闭环。
- **执行与监控方式**：宿主机通过 TCP 端口连到容器内常驻的 `tcp_server.py` 下发命令，支持把终端输出流式回传给 Agent；遇到显存溢出（OOM）时靠提示词引导 Agent 自己切卡或调小配置，整体上比单次盲跑稳得多，但同样缺少独立于 Agent 之外的显存与训练状态看门狗。

---

### 五个参考仓库横向对比一览

| 仓库 | 实验设计与方案来源 | 编码方式 | 执行隔离与运行节奏 | 监控与失败处理 |
| :--- | :--- | :--- | :--- | :--- |
| **AutoResearchClaw** | 单次 LLM 生成 `exp_plan.yaml` + `BenchmarkAgent` 覆写 | 蓝图逐文件生成 / OpenCode + 4 层静态体检 | 本地 / Docker / SSH 黑盒整套运行 + 最多 10 轮整项目迭代 | 阻塞等超时 + 外部心跳重启 + 事后 14 项规则诊断与 3 轮返工 |
| **autoresearch** | 无前置大文档，按历史账本做单步微调 | 直接修改单个 `train.py` + Git 提交 | 单卡固定 5 分钟限时，日志重定向隔离 | `grep` 抓指标，超 10 分钟强杀，不涨就 `git reset` |
| **AI-Scientist-v3** | 竞赛式任务契约 + 每轮迭代内生 1 个假设 | Docker 内直接拉起真正 Coding Agent 自主写 | 严格容器隔离 + 只读裁判打分 + 独立消融/终测流水线 | 有界进程/输出限流 + 按物理 UUID 锁卡与异常 GPU 自动隔离 |
| **AgentLaboratory** | 博后/博士生对话定方案 + 工程师对话备数据 | 单脚本行号 `EDIT` / `REPLACE` 迭代 | 本地 `multiprocessing` 子进程直跑（无容器） | 600 秒超时强杀 + 报错修补 + LLM 主观打 0~1 分 |
| **AI-Researcher** | 结合前人参考仓库与代码调研出详细编码计划 | 容器内按标准多目录工程完整落地 | 常驻 Docker（TCP 通信），**先 2-epoch 冒烟验收再跑全量** | 终端流式输出 + `Judge` 审校 + 分析 Agent 驱动补跑消融 |

---

我觉得吧，参考意义不是很大这部分，简单读了下其实也没怎么参考就去设计ResearchFlow的实验部分了。这部分我的理解是，规划大于实践，设计高于实验本身。
第二个理解是，auto-research是一个整体工程，具体的我也说不上来。

---

## ResearchFlow 实验阶段（Stage 5–7B，`v0.3.2`）整体结构与落地设计

回到刚才那句体会——**“规划大于实践，设计高于实验本身；auto-research 本质上是一个整体工程。”**

前面拆五个参考仓库时能明显感觉到，它们在实验阶段翻车，往往不是因为大模型不会写 PyTorch，而是因为**把实验当成了“写一份代码 → 丢进去跑 → 报错再改”的单点动作**：
- 还没验证核心假设成立不成立，就一头扎进大实验；
- 不核查前人论文的真实样本规模和算力前提，凭记忆拍脑袋排矩阵；
- 写代码一口气横向铺满上千行单文件，跑起来爆显存、爆内存、爆 `/tmp` 内存盘，修完提速又把评测口径和 OOM 恢复改坏；
- 跑实验靠高频定时轮询把主会话上下文刷爆，甚至看到某个基线跑得慢，擅自杀进程改代码重启。

因此，**ResearchFlow 的实验大阶段（当前版本 `v0.3.2`）** 依然坚持和 Idea 阶段一致的底层原则：**不另起炉灶写脆弱的 Agent 框架，继续依托原生编码宿主（Antigravity / Claude Code / Codex），用“按需加载的 4 个阶段 Skill + 2 个隔离上下文子智能体 + 4 个零第三方依赖的确定性 Python 工具 + 磁盘唯一事实源”把实验做成一条可追溯、防失真、不断链的整体工程流水线。**

---

### 一、整体架构：四阶段接力、一条最高权限红线与三次实战迭代

#### 1. 宏观结构全景

实验阶段紧接 Idea 阶段的 `04_handoff.md`，拆成 **4 个职责清晰的阶段**，中间设置 **3 处明确的人类决策停顿点（`⏸️`）**：

```text
04_handoff.md (来自 Stage 4)
   │
   ▼
[Stage 5 · exp-stage5-pilot]  Gate 0 先导实证与方法定型（单卡 1–3h）
   ├── ⏸️ 停顿 1：开跑前先问清用哪台机器/SSH（严禁擅跑宿主本机）
   ├── 工具：remote_gpu.py (init / probe / push / launch / status / profile / pull)
   ├── 产物：05_pilot_report.md（实测吞吐/显存 + GO / SIMPLIFY / PIVOT 裁决）
   └── ⏸️ 停顿 2：人类拍板锁死最终打主表的方法形态（触发奥卡姆减法或退回 Stage 3）
   │
   ▼
[Stage 6 · exp-stage6-design] 文献实证审计驱动的实验与数据图表设计
   ├── 隔离 Subagent：Experiment Setup Auditor（核查 3–5 篇锚点 .tex 与官方 repo）
   │      └── 产物：search_logs/stage6_exp_conventions.md
   ├── 产物：06_exp_plan.md（白话导读 + 表 A 跑卡批次 / 表 B 零算力切片 + 三层公平协议）
   ├── 产物：figures/figure_plan.md（仅管实验数据图表，精确绑定 results/ 文件与字段）
   └── ⏸️ 停顿 3：与人类协商算力、种子数与范围 → 锁定 experiments/exp_manifest.json
          （建议在此 /compact 或开新窗口，让编码阶段满血起步）
   │
   ▼
[Stage 7A · exp-stage7a-coding] 纵向切片编码、四维资源护栏与状态化盲审锁
   ├── 编码顺序：3-Slice 纵向切片（最小闭环先跑通 → 同进程批量冒烟其余方法 → 扩展副底座）
   ├── 排障与防护：四维资源护栏 + Fail-First 最小复现 + 三振柔性熔断 + 防“改 A 坏 B”三回归锁
   ├── 三道门禁：Gate 1 (test_claims.py) → Gate 2 (远端全分支 2 步冒烟) → Gate 3 (终锁盲审)
   ├── 隔离 Subagent：Code-to-Claim & Regression Blind Auditor（定稿后最后一步盲审）
   └── 产物：模块化 experiments/ 代码 + search_logs/stage7a_code_audit.md + experiments/audit_lock.json
   │
   ▼
[Stage 7B · exp-stage7b-execution] 多卡断点执行、零 Token 实时看板与实验保真审计
   ├── 工具：run_matrix.py (多卡池 + 只增账本 ledger.jsonl + 运行期哈希锁校验)
   ├── 工具：exp_dashboard.py (本地 http://127.0.0.1:8765 零 Token 实时看板，告别定时刷屏)
   ├── 红线：在线实验“只读诊断红线” + 三类故障分级处置 + 4 级爆炸半径增量复核
   ├── 工具：audit_exp.py (覆盖率/版本锁/NaN/AST 反硬编码/图片校验/@evidence 自动核数)
   └── 产物：figures/*.pdf & *.png + experiments/results/audit_report.md + 07_exp_results.md
```

#### 2. 贯穿全阶段的最高宪章：工程自主权与科学决策权分离

整个实验阶段能既自动化又不胡来，靠的是写进全局协议 `AGENTS.md` 第六条的权力边界划分：

> ```markdown
> 6. **工程自主权与科学决策权严格分离（Engineering Autonomy vs. Scientific Authority）**
>    - **充分的工程自主权**：在实验阶段，Agent 拥有自动部署远程环境、修复代码 Bug、在证明条件等价前提下适配显存旋钮、断点续跑以及确定性渲染实验图表的工程自主权。
>    - **严守科学决策、算力与在线只读边界**：
>      ① **未经用户明确确认，严禁直接在宿主本机 CPU/GPU 上运行模型训练或重型实验**；
>      ② **在线实验默认只读（Inspect-Only）**：当远端实验队列正在运行时，面对用户的状态询问默认只允许只读诊断汇报，未经用户明确授权绝对禁止私自修改代码、杀进程（`kill`）或重启实验；
>      ③ 严禁利用测试集调参选模、静默删减失败条件/种子、混算不兼容代码版本结果，或擅自删改核心组件掩盖负结果。
> ```

#### 3. 这套结构不是拍脑袋画的：从 `v0.3.0` 到 `v0.3.2` 的真实踩坑演进

现在看到的 `v0.3.2` 其实是拿真实持续学习课题（`exp2_cl_v02`）在真卡上“边跑边撞坑、边复盘边升级”迭代了三版定型下来的：

| 版本 | 触发契机 | 落地的核心结构升级 |
| :--- | :--- | :--- |
| **`v0.3.0`** | 手动试跑 `Gate 0` 发现砍掉复杂优化器后极简版反超主角；同步吸收外部评审对梯度累积、三层参数公平与只增账本的指正 | 正式确立 **`Stage 5 → 6 → 7A → 7B`** 四阶段流水线（`Gate 0` 必须卡在完整实验设计之前）；落地 `remote_gpu.py`、`run_matrix.py`、`audit_exp.py` 三个零依赖工具与双轨 `figure_plan.md` |
| **`v0.3.1`** | 拿 `exp2_cl_v02` 真机实测 `Stage 6–7B`，800–1700 步日志一次性暴露出五大真实痛点（估时偏差 4 倍、漏查同行 8×H100 前提、爆主机 RAM 与 `/tmp`、先盲审后改代码导致脱审、短定时轮询刷爆 `515k` 上下文 + 擅自杀在线实验） | ① Stage 6 新增隔离 `Experiment Setup Auditor` 子智能体 + **时间估算改为按需可选** + 白话批次导读；<br>② 补齐四维资源护栏、`remote_gpu.py exec`（stdin 零转义短检）与模块化拆分；<br>③ **反转门禁顺序**，把代码盲审挪到真机优化定型后的 Gate 3；<br>④ 新增零 Token 实时看板 **`exp_dashboard.py`** 与**在线实验只读诊断红线** |
| **`v0.3.2`** | 复盘 7 轮 15 分钟测速死循环与编码顺序问题，补齐“动态行为顺序”与“硬防脱审”最后一公里 | ① **三步纵向切片编码顺序（3-Slice Vertical Coding）**，先打通最小闭环再铺基线；<br>② **Fail-First 最小复现 + 三振柔性熔断**，杜绝靠重跑大脚本盲猜修 Bug；<br>③ **状态化代码哈希审计锁（`audit_lock.json`）+ 4 级爆炸半径分级复核 + `remote_gpu.py push` 在线防覆盖锁** |

下面按 **Stage 5 → Stage 6 → Stage 7A → Stage 7B** 的真实推进顺序，把每个阶段怎么运行、关键提示词怎么写、阶段产物长什么样、工具怎么兜底逐一展开。

---

### 二、Stage 5（`exp-stage5-pilot`）：`Gate 0` 先导实证与方法定型

#### 1. 为什么一定要在“实验设计”之前单拆一个 Stage 5？

在 `exp2_cl_v02` 的实战里，Idea 阶段结束时的定稿方案还是带切空间正交化优化器（`NS5`）的 `VR-TSLoRA`。如果直接照着 `04_handoff.md` 去设计全套主表、消融矩阵和图表，再花几十个小时跑完大模型，就会踩大坑——结果只花了 1–3 小时在 1B 模型上跑完 `Gate 0` 的 `2×2` 正交受控实验后，真机数据给出了一个极有含金量的反转：**去掉复杂 `NS5` 优化器、只保留方差恢复右白化 + 原生 `AdamW` 的极简版 `VR-WhitenLoRA`，反而比完整版高出 `+1.54%`（`78.46%` vs `76.92%`），且更新范数更大、遗忘率骤降 `11.1×`！**

如果 `Gate 0` 不卡在实验设计前面，整套围绕 `NS5` 设计的消融和图表全得推倒重来；而传统单向 Auto-Research 流水线碰到这种“消融反超主角”的情况，往往还会隐瞒消融或魔改超参凑涨点。Stage 5 的意义就是**用最小算力做生死证伪和奥卡姆实战减法，先把真正立得住的方法锁死，再花大精力做完整实验设计**。

#### 2. 怎么运行与配套工具 `remote_gpu.py`

1. **先停顿问算力（`⏸️`）**：读 `04_handoff.md`（§2–§3）和 `03_idea_discussion.md`，向用户汇报 `Gate 0` 拟跑的模型、对照项与预计 1–3h 耗时，等用户提供远程 GPU 的 SSH 串或明确许可，**绝不偷偷拿本机 CPU/GPU 跑模型**。
2. **用 `scripts/remote_gpu.py` 一键打通远程卡**：这是为“本机管理写代码 + 远程租用卡（AutoDL / SeetaCloud / 实验室服务器）跑训练”专门写的零第三方依赖 CLI（纯 Python 标准库 + 系统 OpenSSH）：
   - `init`：直接解析用户贴过来的 `ssh -p 51263 root@host`，通过 `SSH_ASKPASS` 一次性注入工作区专属 Ed25519 公钥（避开特殊字符密码的 Shell 转义噩梦，且绝不落盘明文密码）；
   - `probe`：单次采集 GPU 型号/显存/利用率、CPU 核数与内存、`/` 根盘与数据盘容量、`/tmp` 是否为 `tmpfs` 内存盘以及 PyTorch/CUDA/`transformers` 版本；
   - `push` / `pull`：基于 Python `tarfile` 走 SSH 管道流式秒传（无需远端装 `rsync`，自动剔除 `.git`/`__pycache__` 等）；
   - `launch`：`nohup` + `setsid` 脱离终端后台运行，自动把 `HF_HOME` / `MODELSCOPE_CACHE` / `TORCH_HOME` / `TMPDIR` / `PIP_CACHE_DIR` 全部重定向到大容量数据盘，防止撑爆只有 30GB 的 `/` 根分区；
   - `status` / `profile` / `kill`：单次快照查询运行态、低 GPU 利用率卡顿告警与 OOM/NaN 日志扫描；疑似 CPU 卡死时抓实时调用栈（`py-spy` / `/proc/<pid>/wchan`）；清理时按进程组杀干净防止残余 CUDA 进程占死显存。
3. **点火前两步快检 → 后台跑完 → 三选一裁决停顿（`⏸️`）**：先跑代数/梯度单测和 15 秒稳态吞吐/显存标定（记下精确 `steady_ms_per_step` 与 `peak_vram_gb`），再挂起 1–3h 先导实验；跑完拉回结果写出 `05_pilot_report.md`，停下来等用户拍板 `GO`、`SIMPLIFY` 还是 `PIVOT`。

#### 3. 关键提示词展示（节选自 `skills/exp-stage5-pilot/SKILL.md`）

> ```markdown
> ## 一、Step 1：算力前置确认（⏸️ 强制停顿节点 — 严禁擅跑宿主本机）
> - **严禁未经用户明确授权直接在宿主本机（Host CPU 或本机 GPU）上运行模型训练、推理或下载大模型权重**！
> - 除非用户在当前指令中已经明确提供了本次 `Gate 0` 的远程 SSH 连接信息（或明确指示使用已初始化的 `.remote_host.json` / 指定本机设备），否则**必须先停下来向用户简明汇报 `Gate 0` 拟跑的模型、对照项与预计时长（1–3 小时），询问本次小型先导实验使用的计算资源**。
>
> ## 二、Step 2：先导对照设计准则与点火前两步快检
> - 紧扣 `04_handoff.md` 第 3 节，构造 **2×2 正交受控对照**或**极简组件剥离对照**（例如：`Baseline-Clean` vs. `单原语极简变体` vs. `完整候选变体`），确保能单独拆出核心算子的净效应，排除步长调度、学习率量级或参数量混杂；
> - **15 秒真机冒烟与吞吐标定**：跳过前 5–10 步编译/预热后，实测并记录真实底座上的 **`steady_ms_per_step`**、**后处理耗时**与 **`peak_vram_gb`**。
>
> ## 四、Step 4：实证裁决与方法定型（⏸️ 强制停顿节点）
> 如实撰写 `workspaces/<project>/05_pilot_report.md`（严禁报喜不报忧），给出三选一裁决并**暂停等待用户拍板**：
> - **`GO`（原方案验证通过）**：核心假设与量化门槛全部达标，锁定当前规格进入 Stage 6；
> - **`SIMPLIFY / REFINE`（奥卡姆实战减法锁定更优变体）**：若实测发现去掉某附加子模块后的极简变体效果更优或持平，优先锁定极简变体作为主方法（同步更新 `04_handoff.md` 主线规格）；
> - **`PIVOT`（核心假设证伪）**：诚实报告失效原因与排除证据，建议回退 `skills/idea-stage3-ideation/SKILL.md` 调整方向，绝不硬着头皮进入主实验烧卡。
> ```

#### 4. 阶段产物结构展示：`05_pilot_report.md`

`templates/05_pilot_report.md` 的结构刻意保持短小精悍（全文 35 行骨架），只锁住四件事——**受控对照设计、真机吞吐显存基线、实测结果与诊断、最终锁定的方法形态**：

```markdown
# 05 Gate 0 Pilot Report — <课题简称>
- **执行算力与环境**：远程 1× RTX 4090 (24GB) / CUDA 12.x / PyTorch 2.x
- **先导裁决（三选一）**：`SIMPLIFY（做减法锁定更优变体）`

## 1. 待验证的核心假设与受控对照设计
- **检验的核心工作假设**：方差恢复右白化（RightWhiten）与切空间正交更新（NS5）各自对防遗忘的真实净贡献
- **对照矩阵设计（排除步长/预算/参数量混杂）**：
  - `IncLoRA + AdamW` vs `VR-Whiten + AdamW` vs `IncLoRA + Muon` vs `VR-TSLoRA (Whiten + NS5)`
  （2×2 正交受控：共用同一套包装器、初始化、数据划分与 5 点 IID val 学习率网格）
- **预先设定的 Go / No-Go 门槛**：平均准确率显著优于无白化基线且更新范数不缩水

## 2. 单元测试与真机硬件吞吐基线（供 Stage 6 参考）
- **代数/梯度边界单元测试**：6/6 PASS（白化正定性、梯度流与零初始化等价误差 < 1e-6）
- **真机实测吞吐与资源开销**（底座：`Llama-3.2-1B`，`effective_batch_size=16`）：
  - 稳态单步耗时：`254.8 ms/step` | 任务草图算子：`~3.2 s` | 峰值显存：`6.8 GB`

## 3. 先导实验定量结果与机制诊断
| 方法 / 对照组 | 平均准确率 AA | 后向迁移 BWT | 合并更新范数 ||ΔW||_F | 耗时 |
| :--- | :---: | :---: | :---: | :---: |
| `IncLoRA + AdamW` | 76.03 ± 1.73% | -4.12% | 3.38 | 41m |
| `VR-TSLoRA (Whiten + NS5)` | 76.92% | -0.89% | 4.12 | 52m |
| **`VR-Whiten + AdamW`（极简版）** | **`78.46 ± 0.88%`** | **`-0.37%`** | **`3.73`** | **`45m`** |
- **意外发现与混杂排查结论**：极简版比完整版高 `+1.54%`，且更新范数反而更大、8/8 序列全胜，直接排除“靠压小步长换防遗忘”质疑。

## 4. 最终定型决策（Method Lock for Stage 6）
- **正式锁定的主方法精确规格**：砍掉切空间 NS5 优化器，锁定 **`VR-WhitenLoRA`（VR-FD 右白化 + 标准 AdamW）**；原 `NS5/Muon` 保留作 `2×2` 机制反转对照。
```

---

### 三、Stage 6（`exp-stage6-design`）：文献实证审计驱动的实验与数据图表设计

#### 1. 这一步为什么最核心？怎么避免拍脑袋排矩阵？

前文拆 AutoResearchClaw 时看到一个极荒唐的画面：`BenchmarkAgent` 既不读前序论文，也不查实验设置，全靠一份静态 YAML 字典往免训练 Agent 课题里强塞 `BERT-base QA` 和 `LoRA`。而在我们自己早期的 `v0.3.0` 真机试跑里，主窗口也出现过**只看前序高层摘要、不回翻 `.tex/repo` 就直接排大矩阵**的问题——把 `Standard CL` 的 29,000 条样本混写成 1,000 条，也没看清跑 `TRACE_5000` 的同行用的是 `4–8× H100`，结果一口气排出了 235 组单卡根本吃不下的交叉乘积。

所以 `v0.3.2` 的 Stage 6 把流程拆成了非常扎实的四步：
1. **先派独立子智能体核查原论文 `.tex` 与 `repo/`**：主窗口严禁凭记忆猜实验设置，而是派生隔离上下文的 **`Experiment Setup Auditor Subagent`**，拿着 `02_paper_map.md`（§5）、`04_handoff.md`（§4–5）作索引，去精查 3–5 篇锚点论文的原始 `.tex` 实验节、附录实现细节和 `repo/` 脚本，落盘一份客观的 **`search_logs/stage6_exp_conventions.md`**，把同行到底用了什么样本规模、几张什么卡、主力/副底座怎么分工、跑 1 个种子还是 3 个种子、数据文件在本地 `repo/` 里有没有现成的，全查个底朝天。
2. **主窗口按图索骥写 `06_exp_plan.md`**：读完核查报告和 `05_pilot_report.md`，先写面向人类的**白话任务与批次导读**（避免出现让人看懵 `B0` 和 `B2` 像一个东西的情况），再显式把实验拆成**“表 A：真正要烧卡跑的运行批次（`Execution Runs`）”**和**“表 B：零额外算力的派生切片（`Derived Views`）”**——也就是核心秘诀 **Log Once, Slice Many（一次运行把细粒度矩阵、逐层统计、显存耗时顺手落盘，事后零算力切出多张机制图与分析表）**，同时确立**三层参数公平架构**。
3. **前置锁定双轨 `figures/figure_plan.md`**：绝不像传统系统那样等实验跑完了才临时想画什么图（结果发现训练时没存中间量），而是在写代码前就把每一张实验数据图和主表的**数据源路径、精确 JSON 字段名、横纵轴、全局统一配色**全写死。而且明确划清边界：**这里只管实验数据图表，论文的架构框图和概念示意图留到论文撰写阶段再画**。
4. **声明机制触发断言 + 按需可选时间估算 + 停顿协商（`⏸️`）**：
   - 预先列出 3–5 条供 Stage 7A 写 `test_claims.py` 用的机制断言；
   - **时间估算改成严格按需触发（Optional / On-Demand）**——开放式实验室服务器或短实验不必为了估时来回折腾，只有当用户明确提出租卡时间上限或主动要求估算耗时时，才按 Skill 里沉淀的四条经验去算总账（严禁拿纸面 TFLOPS 乘系数，必须算进 $O(T^2)$ 评测、学习率校准、重型基线分解算子与写盘 I/O）；
   - 向用户汇报方案，沟通可用机器、种子数（例如顶会常见 `1 seed` vs `3 seeds` 怎么取舍）与批次范围，人类拍板后生成 `experiments/exp_manifest.json`，并**建议立刻 `/compact` 或开新窗口进入 Stage 7A**。

#### 2. 关键提示词展示（节选自 `skills/exp-stage6-design/SKILL.md`）

> ```markdown
> ## 一、Step 1：派发 `Experiment Setup Auditor Subagent` 产出真实实验惯例报告
> 主 Agent **严禁在主窗口直接通读多篇论文长文或凭记忆猜测实验参数**！读取 `02_paper_map.md`（§5）、`04_handoff.md`（§4–5）与 `05_pilot_report.md` 作为导航索引后，派生一个隔离的 **`Experiment Setup Auditor Subagent`**，专门核查 3–5 篇最近邻锚点论文的 `papers/<slug>/notes.md`、`index.md`、`source/*.tex` 及 `repo/` 官方运行脚本，输出 `workspaces/<project>/search_logs/stage6_exp_conventions.md`：
> 1. **精确数据集与样本规模核实**：每篇同行实际跑的是全量数据还是官方轻量/子采样赛道（如 `29k` vs. `1k/task`、`TRACE_5000` vs. `TRACE_1000`）？优先标明已在 `papers/<slug>/repo/` 中现成存在的数据文件，严禁凭空猜测 HuggingFace 仓库名。
> 2. **同行算力前提与规模对标**：核查每篇论文跑主表实际动用了什么硬件（如 `8× H100` 还是单张 `24GB/48GB` 卡），以及中小算力论文的真实取舍惯例。
> 3. **多模型底座分工惯例**：顶会惯例通常是主力模型跑全套主表+消融+敏感度，副模型仅跑 1 张跨架构或跨规模验证表，绝不做全矩阵死板交叉乘积。
> 4. **种子数、评测频率与超参公平协议**：固定 `1 seed` 还是 `3–5 seeds`？全矩阵评测还是 `diag_last`（及对应指标精确公式）？`Paper-Native` / `Equal-Tuning` / `Common Protocol`？
>
> ## 二、Step 2：按图索骥设计实验蓝图（清晰可读 + 一跑多切 + 三层公平）
> - **面向研究者的清晰白话导读**：在列运行批次表之前，必须先用简练直观的语言讲清楚每个选定 Benchmark 具体考什么任务机制，以及每个批次各自承担什么独特职责。
> - **显式拆分两张表（Log Once, Slice Many）**：
>   - **表 A — 实际需跑卡的独立运行批次（`Execution Runs`）**；
>   - **表 B — 零额外算力的派生分析与图表切片（`Derived Views`）**。
> - **三层参数公平架构**：
>   - **① 全局公平协议**（全方法共享：数据划分、只读评测器、跨方法严格同口径指标公式、训练预算）；
>   - **② 方法级科学配置**（明确各方法超参来源，如不同优化器允许各自合理学习率，严禁测试集调参）；
>   - **③ 物理执行旋钮**（允许在满足条件等价前提下适配显存）。
>
> ## 四、Step 4：按需时间估算与停顿协商（⏸️ 强制停顿节点）
> - **耗时估算（可选 — 仅在用户有硬租期限制或主动要求估时时执行）**：若需估时，① 核准 `Gate 0` 实测吞吐对应的真实 `effective_batch_size` 与序列长度，严禁拿显卡纸面峰值 TFLOPS 拍脑袋乘系数；② 必须把 $O(T^2)$ 评测、学习率网格校准、重型基线任务间算子与写盘 I/O 算进总账；③ 未连上目标真机前仅给粗估区间，待 Stage 7A 连上目标卡跑完 2 步微基准后再核准精确总账。
> ```

#### 3. 阶段产物结构展示：`06_exp_plan.md` 与 `figures/figure_plan.md`

Stage 6 会落盘两份最核心的设计蓝图文档（加上子智能体的 `search_logs/stage6_exp_conventions.md` 和协商锁定后的 `exp_manifest.json`）：

**① `06_exp_plan.md` 结构骨架（对应 `templates/06_exp_plan.md`）：**

```markdown
# 06 Experiment & Figure Plan — <课题简称>
- 前置依据：`search_logs/stage6_exp_conventions.md`、`04_handoff.md`、`05_pilot_report.md`
- 锁定的核心方法规格：`VR-WhitenLoRA`（VR-FD 右白化 + 标准 AdamW）

## 1. 子领域顶会实验惯例参照（依据 stage6_exp_conventions.md 核定）
- 锚点论文、真实样本规模与本地数据路径、同行硬件规模（8×H100 vs 单卡）、主/副模型分工、种子与超参协议

## 2. 实验任务与批次白话导读（给人类审阅，不堆砌黑话）
- 评测基准通俗说明：Std-CL / 15-Task 考什么？TRACE 8 任务 + 合并后 MMLU/GSM8K 考什么？
- 各运行批次职责区分：B0 只跑几十步做 <24GB 物理显存与延迟体检；B1/B2 才跑完整轮数考准确率……

## 3. 围绕核心主张的实验矩阵设计
### 3.1 表 A — 实际需跑卡的独立运行批次（Execution Runs）
| 批次 ID | 优先级 | 回答什么审稿质疑 | Benchmarks & 底座 | 方法 / 消融 | 顺手落盘的细粒度文件（供表 B 切片） |
### 3.2 表 B — 零额外算力的派生分析与图表切片（Derived Views）
| 派生项 | 依赖批次与原始文件 | 切出的分析表 / 图 | 支撑的论文结论 |

## 4. 三层参数公平与同口径协议（①全局锁死 / ②方法级超参 / ③物理执行旋钮与四维约束）
## 5. 实验数据图表规划概览（指向 figures/figure_plan.md）
## 6. 机制感知最小触发与防退化断言清单（交给 Stage 7A 写成 tests/test_claims.py）
## 7. 算力需求与可选耗时估算（仅在有租期要求时填写）
## 8. 与研究者协商锁定的最终执行决议（Touchpoint 后填入机器、范围与 evaluator_sha256）
```

**② `figures/figure_plan.md` 真实应用节选（来自 `exp2_cl_v02/figures/figure_plan.md`）：**

注意看它是怎么把“作图规范”直接变成“代码契约”的——全局配色锁定 + 每一张图精确绑定到具体的 JSON 文件与字段路径，后面 Stage 7B 的绘图脚本只能照这个契约读盘，不许手填一个数字：

```markdown
## 1. 全局视觉与排版约定
- 目标版式：ICML / NeurIPS 双栏模板（单栏 3.35 inch / 通栏 6.85 inch，子面板数 <= 3）
- 全局方法配色锁定（Okabe-Ito 色盲友好，全图统一）：
  - `VR-WhitenLoRA (Ours)`：深朱红 `#D55E00`（实线 solid，实心圆 o）
  - `MLoRA-Dense-Oracle`：深紫灰 `#332288`（长虚线 --，星号 *）
  - `Iso-FD + AdamW`：琥珀橙 `#E69F00`（点划线 -.，空心圆）
  - `IncLoRA + AdamW`：中性灰 `#7F7F7F`（细点线 :，叉号 x）
- 导出格式：每张图统一输出矢量 `.pdf`（嵌入 Type-42 字体）与 `300 DPI .png`

## 2. 逐张实验数据图详细规格
### Figure E2 — 同框架 AdamW 四级因果消融与离群通道残差方差演化机制图
- 建议论文位置：消融与机制剖析核心小节
- 核心论证目的：展示 IncLoRA → Hard-Null → Iso-FD → VR-WhitenLoRA 单调净增益，并揭示宽 MLP 残差对角方差占比演化
- 精确原始数据源绑定（严禁手工填数）：
  - Panel (a)：读取 `B1_std_long_8b` 与 `B2_trace_gen_8b` 的 `metrics.json`（指标簇：`15-Task AA`, `TRACE OP`, `MMLU`, `GSM8K`）
  - Panel (b)：读取 `B1_std_long_8b` 中 `VR-WhitenLoRA` 的 `layer_telemetry.json`
    - X 轴：已完成任务数 t ∈ {1..14}
    - Y 轴：`residual_diag_var_ratio[stream_type][t]`（4 类输入流：`down_in`, `mlp_in`, `o_in`, `attn_in`）
  - Panel (c)：读取 `B2_trace_gen_8b` 各方法的 `mmlu_mini_traj.json`（字段：`mmlu_mini_acc`）
- 对应绘图脚本与产出路径：
  - 脚本：`experiments/plots/plot_fig_e2_adamw_ablation_mechanism.py`
  - 产出：`figures/fig_e2_adamw_ablation_mechanism.pdf`, `.png`

## 3. 核心实验数据表格映射清单
| 表号 | 建议位置 | 汇总数据源 (ledger.jsonl 筛选条件) | 行（方法） | 列（指标/开销） |
```

---

### 四、Stage 7A（`exp-stage7a-coding`）：纵向切片编码、四维资源护栏与状态化盲审锁

#### 1. 这一步解决了哪四个最致命的工程坑？

在真机跑复杂 LLM 实验时，最耗时间的往往不是写逻辑，而是下面四个连环坑：
1. **横向铺满上千行单文件大泥球**：初版 `run_experiment.py` 膨胀到 1,578 行，把 16 个方法、校准、断点、评测全揉在一起，写完才上真机，结果一个数据字典键名错位或 `transformers v5` 接口差异直接牵连十几个方法；
2. **只盯着 GPU 显存，漏了另外三个物理维度**：`MLoRA-Dense-Oracle` 或 `EWC Fisher` 一不留神就把 60GB 主机 CPU 内存打爆被 Linux `OOM-Killer` 强杀；大缓存写进只有 30GB 的根盘或 RAM 挂载的 `/tmp` `tmpfs`；或者把 `[14336, 14336]` 矩阵特征分解丢给 4 核 CPU 算到天荒地老；
3. **“改几行代码 → 重跑 15 分钟大脚本试错”的死循环**：实测中为了调手搓贪心解码器，Agent 连续挂了 7 轮 15 分钟的三模型测速脚本（`verify_opt_a1..a7`），耗掉 2 小时才发现官方原生一行 `logits_to_keep=1` 就能解决；
4. **门禁时序倒置 + 脱审改动**：先做完代码盲审，上真机发现超时/OOM 后大改核心代码，结果改出了 `Py150` 前导换行判 0 分、跨方法混用两种 `Fgt` 口径、OOM 捕获块语法漏接异常等次生 Bug，且这些新改的代码**完全绕过了已经做完的盲审**。

因此，Stage 7A（`v0.3.2`）用五套环环相扣的机制把这四个坑彻底封死：

1. **模块化插件解耦 + 三步纵向切片开发顺序（3-Slice Vertical Coding）**：
   - 目录强制拆成四层：`eval_harness.py`（只读评测器，SHA-256 锁定）、`runner.py`（共享训练循环与条件等价微批）、`methods/<method_family>.py`（各方法插件独立实现）、`plots/`（确定性绘图）；
   - **严禁横向写完所有文件再上机**，必须按 **Slice 1 → Slice 2 → Slice 3** 纵切推进：
     - **Slice 1（最小参考闭环 / Tracer Bullet）**：先只写 `eval_harness + runner + 1 个最简 Baseline + Ours`，立刻用 `remote_gpu.py exec` 在少量真数据上跑通“加载 → 2 步训练 → 评测 → JSON 落盘 → 制表干跑”，在写完前几百行时就钉死公共接口和显存配置；
     - **Slice 2（批量接入其余方法 + 同进程复用底座冒烟）**：底座钉死后再批量实现其余 `methods/*.py`，一次性 `push` 到远端，**在同一个进程内只加载一次大模型权重**把全部方法的 2 步真数据冒烟与算子耗时测完（既享受纵向反馈，又避免了每写一个 Baseline 就冷启动加载一次 8B 模型）；
     - **Slice 3（扩展副底座与矩阵冻结）**：检查跨模型默认配置差异（如 `Qwen2.5` 自带 `repetition_penalty=1.05`）、干跑全部 `plots/*.py`、冻结 `exp_manifest.json`。
2. **四维资源护栏**：同时看住 **① GPU 显存与条件等价微批**（整除断言、按有效批总词元数归一化 Loss、任务算子绑定 `optimizer.step()` 边界、冲突环境变量如 `PYTORCH_ALLOC_CONF=""` 按条目覆盖）、**② 主机 CPU RAM (`RSS`)**、**③ 磁盘与 `/tmp` `tmpfs` 隔离**、**④ 重型后处理算子设备放置**。
3. **Fail-First 最小复现 + 三振柔性熔断**：报错后严禁直接猜原因改主工程重跑十几分钟的大脚本，必须先写 10–25 行独立复现脚本，用 **`remote_gpu.py exec`**（通过 stdin 直接传脚本，彻底告别 PowerShell 引号转义报错）在 5–10 秒内打印真实远端签名与默认配置；同一根因连败 3 次触发柔性熔断，立刻停止在自定义轮子上继续叠补丁。
4. **防“改 A 坏 B”三项回归锁**：任何提速、降显存或修 Bug 改动，落盘前必检：① 跨方法指标口径与真实样本非空等价锁；② `unittest.mock` 注入一次模拟 `OutOfMemoryError` 验证自愈代码自身不崩；③ 下游 `plots/*.py` 与 `exp_manifest.json` 同步锁。
5. **反转门禁顺序 + 状态化哈希审计锁（`audit_lock.json`）**：
   - **Gate 1**：本地跑 `tests/test_claims.py`（代数/梯度触发断言 + 条件等价 + 真实样本 Schema + 模拟 OOM 注入 + AST 反硬编码）；
   - **Gate 2**：远端真机全方法分支 2 步真数据冒烟 + 四维资源探针（若用户要求估时，在此拿真机实测秒数核对精确总账）；
   - **Gate 3（最后一步终锁盲审！）**：等所有性能与显存代码彻底定型，才派**零编码对话历史的 `Code-to-Claim & Regression Blind Auditor Subagent`** 盲审最终代码并输出 `search_logs/stage7a_code_audit.md`；清零阻断项后，立刻运行 **`run_matrix.py lock`**，把通过盲审的所有运行时 `.py` 文件 SHA-256 指纹写入 **`experiments/audit_lock.json`**。

#### 2. 关键提示词展示（节选自 `skills/exp-stage7a-coding/SKILL.md`）

> ```markdown
> > **两条最高工程铁律**：
> > 1. **先跑通端到端纵向最小闭环，再横向铺开 Baseline 矩阵**（严禁一口气写完上千行、十几个方法才第一次上真机，导致底座接口错位引发全局返工）。
> > 2. **独立盲审不仅放在真机适配与性能优化定型之后，且必须签发 `experiments/audit_lock.json` 与代码文件哈希强绑定**——后续凡改动运行时 `.py` 代码，旧审计锁自动失效，未经对应范围复核严禁直接开跑。
>
> ### 1. 科学排障闭环协议（Fail-First Debugging Protocol & 柔性熔断升级）
> 遇到任何运行报错、数值不等价或显存异常时，**严禁直接凭猜测改主工程然后重跑十几分钟的大脚本试错**：
> 1. **秒级最小失败复现优先（Minimal Repro via `exec`）**：用 10–25 行独立小脚本通过 `python scripts/remote_gpu.py exec --workspace ... --script repro.py` 在 **5–10 秒内**复现完整异常栈，并直接打印远端真实环境信息（如 `inspect.signature(...)`、`model.generation_config`）；
> 2. **单点最小补丁验证**：先让最小复现脚本变绿，再合入对应模块；
> 3. **同根因连续失败“柔性三振升级”机制**：
>    - **第 1 次失败**：常规局部定位与最小补丁修复；
>    - **第 2 次同根因失败**：强制写出独立最小复现脚本，逐行核查第三方库当前版本源码或官方实现默认配置，严禁继续盲猜；
>    - **第 3 次仍未解决**：**立即停止在同一条自定义技术路径上继续叠补丁**！优先退回框架官方原生路径、回滚到最近可用版本，必要时派生独立诊断 Subagent 或向用户如实报告阻塞根因。
>
> ### 3. 门禁 3（状态化终锁门禁）
> - **仅当门禁 1 与门禁 2 全部通过、所有性能与显存代码彻底改定型后**，派生零编码对话历史的 `Code-to-Claim & Regression Blind Auditor Subagent`，对照 `04_handoff.md`、`06_exp_plan.md`、`figure_plan.md` 全面盲审最终代码，写入 `search_logs/stage7a_code_audit.md`；
> - 清零所有阻断项并重跑 `test_claims.py` 全绿后，**必须立即执行代码哈希锁签发命令**，将通过审计的运行时 `.py` 文件指纹固化到 `experiments/audit_lock.json`。
> ```

#### 3. 阶段产物结构展示：模块化目录 + `exp_manifest.json` + `audit_lock.json`

**① 规范化工程目录树：**

```text
workspaces/<project>/experiments/
├── eval_harness.py          # 只读评测器、数据切分与统一口径指标（SHA-256 锁定）
├── runner.py                # 共享训练循环、条件等价梯度累积、OOM 退避与断点管理
├── methods/                 # 插件式独立方法实现（改动单文件爆炸半径仅限 ISOLATED_METHODS）
│   ├── inclora.py
│   ├── olora_inflora.py
│   └── vr_whitenlora.py
├── plots/                   # 零硬编码确定性绘图脚本（辅助文件，改动不触发运行时锁失效）
│   ├── plot_fig_e1_pareto_traj.py
│   └── ...
├── tests/
│   └── test_claims.py       # 机制触发 + 真实样本 Schema + 模拟 OOM 注入 + AST 反硬编码
├── exp_manifest.json        # 冻结的实验运行清单（每条含独立 env、command、metrics_file）
└── audit_lock.json          # Gate 3 签发的状态化代码哈希锁
```

**② `exp_manifest.json` 真实结构示例（来自 `exp2_cl_v02`，含只读评测器指纹与单条目环境覆盖）：**

```json
{
  "project": "exp2_cl_v02_vr_whitenlora",
  "target_hardware": "1x NVIDIA RTX 6000 Ada Generation (48GB)",
  "evaluator_path": "eval_harness.py",
  "evaluator_sha256": "ea039a4bb29073593964d55cc891fa3d775d6f17e124d1adcfe841105b051f6f",
  "compatible_commits": ["stage7b_optA_v1", "stage7b_optA_v2"],
  "expected_figures": [
    "../figures/fig_e1_pareto_traj.pdf",
    "../figures/fig_e1_pareto_traj.png"
  ],
  "runs": [
    {
      "condition_id": "B0_vram24g_cert__llama3_1_8b__inclora_adamw",
      "batch": "B0_vram24g_cert",
      "tier": "probe",
      "method": "inclora_adamw",
      "benchmark": "trace",
      "seed": 42,
      "env": { "PYTORCH_ALLOC_CONF": "" },
      "metrics_file": "results/runs/B0_vram24g_cert__llama3_1_8b__inclora_adamw/metrics.json",
      "command": "python3 runner.py --condition-id B0_vram24g_cert__llama3_1_8b__inclora_adamw ..."
    }
  ]
}
```

**③ `audit_lock.json` 结构示例（由 `run_matrix.py lock` 自动签发，把运行时文件与辅助绘图/测试脚本分开记账）：**

```json
{
  "audit_status": "passed",
  "locked_at": "2026-11-29T02:45:00+00:00",
  "git_commit": "6dbf4be12a9c",
  "audit_report": "search_logs/stage7a_code_audit.md",
  "note": "Stage 7A Gate 3 full blind audit passed",
  "manifest_sha256": "9c3f...e21b",
  "evaluator_path": "eval_harness.py",
  "evaluator_sha256": "ea03...51f6f",
  "runtime_files": {
    "eval_harness.py": "ea03...51f6f",
    "runner.py": "7a1d...48c0",
    "methods/vr_whitenlora.py": "4b92...f01e"
  },
  "aux_files": {
    "plots/plot_fig_e1_pareto_traj.py": "11e8...a309",
    "tests/test_claims.py": "52c4...9d77"
  }
}
```

---

### 五、Stage 7B（`exp-stage7b-execution`）：多卡断点执行、零 Token 实时看板与保真审计

#### 1. 怎么做到“跑几天不乱、看进度零 Token、出故障不串版、交报告不造假”？

Stage 7B 把真正容易出人命的运行监控和结果验收，全部交给 **3 个零第三方依赖的确定性 Python 工具** 加上一套清晰的在线纪律来兜底：

1. **多卡并发队列 + 双重运行期防串版锁（`scripts/run_matrix.py` + `scripts/remote_gpu.py`）**：
   - `run_matrix.py` 把 `exp_manifest.json` 里的每个实验条件当成领域无关的独立任务单元，传入 `--gpus 0,1,2,3` 就自动起多线程工作池把任务动态分派到各张 GPU 上，每完成一个就往**只增不删（Append-Only）的 `results/ledger.jsonl`** 追加一条含 `git_commit`、`evaluator_sha256`、`wall_sec` 和解析后 `metrics` 的记录，并原子刷新 `results/progress.json`——无论何时断网、断电或抢占重启，重跑同一条命令自动跳过已完成条件无缝续接；
   - **双重硬防串版**：启动时加上 `--require-audit-lock`，`run_matrix.py` 不仅在启动前核验 `audit_lock.json`，还会**在每一个子条件拉起前复查运行时 `.py` 的 SHA-256 指纹有没有被偷偷改过**；与此同时，`remote_gpu.py push` 内置了**运行态防覆盖锁**——只要远端 `.rf_jobs/*/pid` 里有实验处于 `RUNNING` 状态，默认直接拒绝把本地代码覆盖推上去（除非显式传 `--force-live` 推到隔离目录），从物理上杜绝“边跑边覆盖把后半批代码污染掉”。
2. **本地零 Token 实时实验看板（`scripts/exp_dashboard.py`）**：
   - 以前等 20 分钟测速，Agent 挂十几个 2 分钟 `schedule` 定时轮询，硬把上下文刷上 `515k` 触发失忆压缩。现在开跑后直接在本地后台起一个纯标准库 Web 看板 `http://127.0.0.1:8765`——它定时拉一次远端状态，在浏览器里实时展示 **GPU 利用率/显存、CPU 内存/磁盘余量、总进度与分批进度条、当前条件的已跑分钟数、已完成实验结果表和日志末尾**，**全程消耗 0 个 LLM Token**！主对话窗口彻底安静下来，只在你真的需要分析异常或全部跑完时再唤醒。
3. **在线实验“只读诊断红线” + 三类故障与 4 级爆炸半径分级复核**：
   - 当队列正在跑、你随口问一句“看下怎么回事，第 13 组怎么跑这么久？”时，Agent **100% 只能只读排查汇报**（调 `status` / `profile` / 看日志），给出“继续等 vs 暂停优化”的选项，绝不允许未经批准私自改代码或 `kill` 重启；
   - 真正获批修代码后，**既不每改一行就盲目全仓重审，也绝不脱审重跑**——`run_matrix.py` 会自动比对当前文件和 `audit_lock.json` 的哈希漂移，精确判出 **4 级爆炸半径（Blast Radius）**：
     - **`NONE`**（只改了 `plots/` 或 `tests/`）：完全不触动运行时锁，直接干跑绘图即可；
     - **`ISOLATED_METHODS`**（只改了某个 `methods/<name>.py`）：只复核该单个方法，用 `run_matrix.py invalidate --pattern ...` 仅把该方法的旧账本标成失效，其他无关已完成结果合法保留，再 `run_matrix.py lock` 重签；
     - **`SHARED_CORE`**（改了 `runner.py` 等共享核心）：必须失效所有受影响的旧结果，过单测、冒烟与增量盲审后重签；
     - **`EVALUATOR`**（改了 `eval_harness.py`）：刷新 `evaluator_sha256`、全量失效旧结果、干跑图表与盲审后重签。
4. **全自动保真终审（`scripts/audit_exp.py`）**：
   - 跑完拉回全部 `results/`，运行 `plots/plot_*.py` 渲染矢量 `.pdf` 与 `300 DPI .png`，撰写 `07_exp_results.md` 后，必须把整套产物送进确定性脚本 `audit_exp.py` 过 **6 道硬检查**：
     1. **覆盖率审计**：拿 `exp_manifest.json` 逐条对账 `ledger.jsonl`，揪出任何未跑、失败或已失效未重跑的条件（杜绝悄悄丢掉跑崩的种子）；
     2. **版本与指纹溯源**：核验 `evaluator_sha256`、`audit_lock.json` 代码零漂移，以及有效结果是否混杂了未在 `compatible_commits` 登记的多个 `git_commit`；
     3. **数值完整性检查**：拦截 `NaN` / `Inf` 或空结果文件；
     4. **同值告警（`INVESTIGATE_IDENTICAL_METRICS`）**：同一 `(benchmark, seed)` 下两个不同方法或消融如果跑出完全一模一样的数字，发出人工排查警告（防 `class Ablation(Full): pass` 这类假消融，但又不一刀切报错，因为某些消融确实可能真没起作用）；
     5. **绘图脚本 AST 反硬编码 + 图片二进制校验**：解析 `plots/*.py` 语法树，凡是不读外部结果文件（或没读盘却在列表里写死 `>=4` 个浮点数字面量）的直接判 FAIL；同时核验 `.pdf` / `.png` 文件头与像素分辨率；
     6. **报告数字自动对账（`@evidence` 标签核验）**：正则抓取 `07_exp_results.md` 里每个数字后面的 `<!-- @evidence:路径#字段 -->`，直接去读磁盘上对应的原始 JSON 键路径做数值比对（容差 `0.06`，兼容小数与百分比格式），彻底封死写报告时“看错行”或“顺手改数字”的幻觉。

#### 2. 关键提示词展示（节选自 `skills/exp-stage7b-execution/SKILL.md`）

> ```markdown
> ### 🚨 在线实验“只读诊断红线”（Inspect-Only Live Experiment Rule — 最高铁律）
> 当正式队列正在远端运行时，若用户发消息询问状态（例如*“看下怎么回事，某个批次好像跑得有点久”*）：
> 1. **默认仅拥有 100% 只读检查权限**！只能调用 `remote_gpu.py status`、`remote_gpu.py profile`、`exp_dashboard.py --once` 或只读查看远端日志定位原因，然后向用户清晰汇报实况与可选方案；
> 2. **未经用户明确下达修改/重启指令，绝对禁止私自修改实验代码、绝对禁止执行 `remote_gpu.py kill` 杀掉正在跑的实验进程或擅自重启队列！**
>
> ### 获批介入后的三类故障分级处置与版本隔离
> 1. **Ⅰ 类：基础设施与物理资源中断**（SSH 断连、抢占重启）→ 代码零改动，重跑 `run_matrix.py run` 自动断点续接。
> 2. **Ⅱ 类：代码 Bug 或算子性能修复** → 按 `run_matrix.py` 自动识别的 **爆炸半径（`NONE` / `ISOLATED_METHODS` / `SHARED_CORE` / `EVALUATOR`）** 执行最小范围复核、`run_matrix.py invalidate` 失效受污染旧条目，并重签 `run_matrix.py lock`。
> 3. **Ⅲ 类：真实科学负结果或消融反转** → **严禁静默删减失败的数据集/种子、暗调 Baseline 或私自删改主方法组件**！完整保留正负结果在 `07_exp_results.md` 中如实报告，交由人类研究者拍板。
> ```

#### 3. 阶段产物结构展示：`07_exp_results.md`（含 `@evidence` 自动溯源标签）

```markdown
# 07 Experiment Results & Fidelity Audit — <课题简称>
- **对应实验计划**：`06_exp_plan.md` | **运行清单**：`experiments/exp_manifest.json`
- **原始账本与审计报告**：`experiments/results/ledger.jsonl` | `experiments/results/audit_report.md`（`audit_exp.py` 状态：`PASS`）

## 1. 计划覆盖率与代码版本溯源摘要
- **计划运行单元总数**：`215` | **有效完成**：`215` | **曾触发失效重跑**：`3` | **未完成/失败**：`0`
- **有效结果对应 Git Commit**：`6dbf4be12a9c` | **冻结评测器哈希**：`ea039a4b...51f6f`
- **Ⅰ/Ⅱ 类工程故障透明披露**：记录某基线 CPU 瓶颈优化及受影响条目的 `invalidate` 重跑记录

## 2. 主实验结果（Main Comparison）
| 方法 | Benchmark 1 (AA / BWT) | Benchmark 2 (OP / Fgt) | 备注 |
| :--- | :---: | :---: | :--- |
| `Baseline-Clean` | `76.03` <!-- @evidence:experiments/results/summary.json#baseline.b1_aa --> | ... | Paper-Native |
| **`Ours`** | **`78.46` <!-- @evidence:experiments/results/summary.json#ours.b1_aa -->** | ... | 同框架受控 |

## 3. 去混杂消融与反事实对照结果
## 4. 机制诊断、敏感度与全口径工程开销实测表（ms/step、额外阶段秒数、峰值显存 GB、额外存储 MB）
## 5. 负面结果、适用边界与异常诚实披露（如实交代退化边界与 `INVESTIGATE_IDENTICAL_METRICS` 排查结果）
## 6. 已产出的实验图表索引（`figures/fig_e*.pdf` & `.png`，全部经 AST 反硬编码校验）
```

---

### 六、总览对照：阶段产物接力链、确定性工具与上下文生命周期

最后把整个实验阶段（Stage 5–7B）的**输入输出产物、上下文去向、隔离边界和确定性工具**拉成一张总表——这也是为什么说 auto-research 是一个整体工程：每个环节只吃上一环节整理干净的磁盘事实，脏活全进一次性子智能体或零 Token 脚本，代码与数据靠哈希锁和只增账本串起来，主窗口始终轻盈可控。

| 阶段 | 隔离上下文 / 窗口生命周期 | 核心输入（按需读取） | 落盘阶段产物（磁盘唯一事实源） | 配套确定性工具（零第三方依赖） |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 5** (`Gate 0`) | 主窗口很轻；1–3h 训练全部在远端后台跑，严禁刷屏轮询 | `04_handoff.md`、`03_idea_discussion.md` | `gate0_pilot/`、`05_pilot_report.md`（锁定最终方法 + 实测硬件基线） | `remote_gpu.py`（`init / probe / push / launch / status / profile / pull`） |
| **Stage 6** (`实验与图表设计`) | **`Experiment Setup Auditor`** 一次性子智能体翻 `.tex/repo`，写完即毁；主窗口锁完清单后**建议 `/compact` 或换新窗** | `02_paper_map.md` (§5)、`04_handoff.md` (§4–5)、`05_pilot_report.md` | `search_logs/stage6_exp_conventions.md`、`06_exp_plan.md`、`figures/figure_plan.md`、`experiments/exp_manifest.json` | 仅做文献/脚本实证核查与计划冻结（时间估算按需可选） |
| **Stage 7A** (`纵向编码与盲审锁`) | 主窗口在干净上下文下按 `Slice 1→2→3` 编码；定型后派生**零编码历史的 `Blind Auditor`** 盲审，写完即毁 | `06_exp_plan.md`、`figure_plan.md`、`exp_manifest.json`、官方 `papers/*/repo/` | 模块化 `experiments/`、`tests/test_claims.py`、`search_logs/stage7a_code_audit.md`、`experiments/audit_lock.json` | `remote_gpu.py exec`（5–10s 最小复现）、`run_matrix.py lock`（签发哈希锁） |
| **Stage 7B** (`执行、看板与终审`) | **零 Token 本地看板**接管监控，彻底取消高频定时轮询；主窗口只在你追问诊断（只读红线）或全部跑完终审时介入 | `exp_manifest.json`、`audit_lock.json`、`figure_plan.md` | `results/ledger.jsonl`、`figures/fig_e*.pdf/.png`、`results/audit_report.md`、`07_exp_results.md` | `run_matrix.py`（多卡队列/失效重跑/运行期锁）、`exp_dashboard.py`（零 Token 看板）、`audit_exp.py`（6 维终审 + `@evidence` 核数） |

---

### 七、深水区真机复盘与 `ResearchFlow v0.5.0` 六大加固升级（commit `7b7b6e3`）

`v0.3.2` 定型之后，我们拿它去跑了一个复杂度高得多的跨阶段动态在线流课题（`e2e_agent_evolution_v032`：多基准在线记忆演化 + 百题级留出集检验，单会话跨 `Stage 1 → 7B` 连跑了 1,267 步）。

如果说上一轮 `exp2_cl_v02` 帮我们打通了静态多任务训练的骨架，这次长周期动态流实战则把实验系统里藏得最深的 **7 个深水区工程与方法论漏洞** 一次性全炸了出来。下面把每个坑的真实案发现场和我们在 `v0.5.0` 落地的根治方案逐条摊开：

#### 1. Stage 5 `Gate 0` 的“连调 5 轮小切片过拟合” → 弹性验证预算 + 最多 2 轮修正硬熔断上报 Stage 4

- **真实翻车现场**：
  在 `e2e_agent_evolution_v032` 的 Stage 5 里，为了在 80 步短文本验证小切片上跨过预设门槛，Agent 连续跑了 **`Gate 0 → 0b → 0c → 0d → 0e` 整整 5 轮微调**，把双边准入门控阈值越拧越紧，终于在 `0e` 凑出了漂亮数字放行。结果一进 Stage 7B 正式大流（`w1_b1_ace_finance`，240 步长上下文异质金融流），这套在短切片上拧死的阈值面对长文本直接触发全面弃权，主角方法在 8 个对比方法里惨遭垫底（`35.52%`，排第 8/8 名）！
- **背后的权衡与 `v0.5.0` 改进**：
  1. **时长弹性放宽，绝不因卡死时间导致验证失真**：原版死卡“单卡 1–3 小时”，容易逼着 Agent 切出毫无代表性的袖珍短切片。新版将预算升级为**受控弹性区间（常规 `1–6 小时`，重型流式/多模态课题经用户知情确认可放宽至半天到一天 `12–24 小时` 内）**，并硬性要求验证池**按真实比例覆盖长短样本、稀疏与稠密子簇**，且拆成“开发集 A + 留出交叉核验集 B”双折防拧参过拟合；
  2. **废弃生搬硬套固定 $2\times 2$ 模板**：按候选方法真实结构弹性选择**最小单因子可归因对照**（单核心原语用 `1×2 / 1×3` 对照；双模块用递进剥离阶梯；打分/检索准则类方法优先采用“在线跑 1 次轨迹落盘 + 离线零额外 GPU 同时重评 5–8 种算子”）；
  3. **最多 2 轮修正硬熔断 → 超限强制上报 Stage 4 复审 Idea**：`Gate 0` 之后最多只允许 `Gate 0b`、`Gate 0c` 两轮修正（且每轮必须说清是纯修工程 Bug 还是做模块减法）。**一旦跑满 `0 → 0b → 0c` 三轮仍无法在不外挂新补丁的前提下稳赢 `Baseline-Clean`，说明大概率不是超参没调好，而是 Idea 本身的核心假设立不住！** 此时立即触发硬熔断（严禁再开 `0d / 0e` 硬磨），带着 3 轮真机失败数据拉起零历史包袱的 Stage 4 `Critical Reviewer Subagent` 重新审视 Idea 根基，再请人类拍板去留。

#### 2. Stage 6 同行核查的“预印本偏食症” → 已录用顶会/顶刊最高权重优先

- **真实翻车现场**：
  因为该方向近几个月新挂了一批 arXiv 预印本，Stage 6 的 `Experiment Setup Auditor` 把注意力全放在了这几篇短平快预印本上，漏看了已正式录用的顶会代表作标配的实验维度（例如不同污染率跨阶压力曲线、更新步频敏感性、细粒度失败模式分类表），导致初版实验矩阵厚度偏薄。
- **`v0.5.0` 改进**：
  在 `skills/exp-stage6-design/SKILL.md` 中确立**双层文献核查与“顶会/顶刊最高权重优先”原则**——核查实验维度、评测协议、消融深度与图表设计时，**已正式录用的顶会/顶刊论文（NeurIPS / ICML / ICLR / CVPR / ACL / TPAMI / JMLR 等）拥有最高参考权重**；近期未审稿的 arXiv 预印本仅作为最新同赛道竞争 Baseline 补充，绝不允许只照着单薄预印本把整篇论文的实验标准降格。

#### 3. 动态流与隐式留出集导致耗时估算再次失真 4 倍（预估 `18–21h` → 实测 `150h+`）→ `run_matrix.py estimate` 确定性乘算门禁

- **把“为什么会算错 4–7 倍”彻底讲明白**：
  在这次实战里，Stage 6/7A 给全套队列估算的总时长是 **`18–21 小时`**；结果真跑起来后，单单第一个条件包 `w1_b1_ace_finance` 就跑了 **`16.4 小时` 还没结束**，按实测速率折算全队列高达 **`150–200 小时`**！拆开运行日志一看，漏算在了两处极其隐蔽的乘数上：
  1. **动态上下文膨胀（`2×` 慢化）**：Agent 只测了前 10 步空记忆短 Prompt 的速度去乘 240 步，没算随着记忆库不断写入，后半程每步输入长度翻倍，单步耗时从 `1.2s` 涨到了 `14.8s`；
  2. **完全漏算流结束后的“隐式留出集大评测”（真正的头号吞金兽！）**：脚本的设计是每跑完 1 个种子的 240 步在线流，立刻在 **401 道留出测试题**上逐题评测。算一笔小学算术就明白了：跑完 `8 种子 × 8 方法` 的 240 步在线流花了 `7.91 小时`；紧接着内部循环要跑 **`8 种子 × 8 方法 × 401 题 = 25,664 次` 留出集长上下文推理**（单次约 `1.5–2.0 秒`，合计又要烧掉 **`10–14 小时`**）！而 Agent 手算估时的时候，脑子里只算了“训练流步数”，把后面这 `25,664` 次留出评测直接当成了 `0 秒`！
- **`v0.5.0` 改进（用确定性代码算账，不再信 LLM 心算）**：
  在 `scripts/run_matrix.py` 中新增 **`estimate` 确定性卡时对账子命令**，并在 Stage 7A Gate 2 强制接线：
  - Gate 2 真机冒烟必须分别实测**短上下文与长上下文/满记忆状态下的稳态 `ms_per_step`**，以及**单道留出题的真实 `eval_item_ms`**，填入 `exp_manifest.json` 的 `sizing` 字段；
  - 运行 `python scripts/run_matrix.py estimate --manifest experiments/exp_manifest.json --budget-hours <用户预算>`，由纯 Python 公式把训练步、周期评测与留出评测一分不漏乘出来——**只要总预计耗时超出协商预算 `> 25%`，或者存在单个条件预计耗时 `> 120 分钟`，脚本直接返回退出码 `2` 硬拦截，严禁签发 `audit_lock.json` 开跑！**

#### 4. 单条件打包过粗（跑 16h 不落盘）+ 缺早筛止损 → `<=120m` 原子粒度红线 + `--canary` 首种子金丝雀波次

- **真实痛点**：把 `8 方法 × 8 种子` 塞进同一个 `condition_id` 连跑十几个小时，既没法细粒度断点续跑，更要命的是第 1 个种子其实 2 小时就能看出新方法在这个基准上翻车了，粗粒度队列却还在闷头把剩下 7 个种子硬跑完白烧租卡费。
- **`v0.5.0` 改进**：
  1. **单条件 `<= 120 分钟` 原子粒度硬红线**：在 Stage 6 排 `exp_manifest.json` 时，严禁把多方法×多种子捆成十几个小时的黑盒巨石包，必须按 `(benchmark, seed)`（慢速方向按 `(benchmark, method, seed)`）拆成 15–120 分钟内可独立落盘续跑的原子单元；
  2. **`run_matrix.py run --canary` 首种子横向早筛波次（Canary Wave）**：给每个核心基准的第 1 个种子标上 `"canary": true`。正式开火时先跑 `--canary`——几小时内先把所有基准的 `seed 0` 横向扫通一遍，拉回看板确认核心方法确实有效、没有出现上面那种“长文本全面弃权垫底”的灾难后，再不带 `--canary` 一键跑满剩余种子（已跑完的 `seed 0` 自动跳过零浪费）。

#### 5. 修复 `exp_dashboard.py` 两个实打实的工具级 Bug + 内层步级实时心跳（`live_progress.json`）

这次跨工作区并行盯盘直接逮住了 `exp_dashboard.py` 的两个底层硬伤，并在 `v0.5.0` 彻底修平：
1. **修复 Windows `SO_REUSEADDR` 多工作区端口静默劫持**：
   Python 标准库 `HTTPServer` 在 Windows 上默认允许两个进程同时绑定同一个 `127.0.0.1:8765` 端口！结果旧工作区的看板还没关，新工作区又在 `8765` 启动了看板，浏览器打开 `8765` 刷新半天看到的竟然还是上个课题的旧网页。我们在 `v0.5.0` 实现了 `ExclusiveThreadingHTTPServer`（Windows 下显式设置 `SO_EXCLUSIVEADDRUSE` 独占锁），默认按工作区路径哈希在 `8765–8964` 自动分配专属端口、写入 `workspaces/<project>/.dashboard.json`，并在网页顶栏大字高亮当前 `project_slug` 与远端 SSH 主机，彻底杜绝串台。
2. **打通 `live_progress.json` 内层步级实时心跳（告别 `0 / 20` 假死焦虑）**：
   以前单个条件没跑完前，看板总进度永远卡在 `0 / 20 (0.0%)`，根本看不出里面跑到第几步还是已经卡死了。现在规范要求 Stage 5 `Gate 0` 与 Stage 7A `runner.py` 在内层循环每隔若干步向 `results/live_progress.json` 原子覆写当前 `phase`（如 `online_stream` / `holdout_eval`）、`step / total_steps` 与实时中间指标，看板自动渲染内层紫色实时进度条与子阶段状态，一眼看清跑到哪一步。

#### 6. 根治 `schedule` 定时器空烧百万缓存 Token + 确立四大标准清窗切点

- **真实痛点**：Stage 5 和 Stage 7A 等一个 5–10 分钟的远端冒烟测试时，Agent 习惯性自设 2–3 分钟一次的宿主 `schedule` 定时器轮询；而每次定时唤醒都会把当前几十万字的对话历史重新走一遍模型推理，空烧几百万缓存 Token，还把单窗口硬推到 `1,267` 步触发中途被动压缩（Compaction）。
- **`v0.5.0` 改进**：
  1. **`remote_gpu.py wait` 零 Token 本地阻塞等待**：专为 `<= 15–20 分钟` 的短冒烟/微基准新增 `python scripts/remote_gpu.py wait --job-id ... --progress-file ... --abort-on-anomaly`——直接在本地纯 Python 进程里静默等待远端跑完（或检测到 `OOM / NaN / Traceback` 秒级提前中断返回），中间消耗 **0 个 LLM Token**；
  2. **100% 禁绝自挂 `schedule` 盯梢**：`> 20 分钟` 的先导或正式训练一律拉起 `exp_dashboard.py` 后立即停手结束回合，未经用户明确开口要求，绝对禁止 Agent 自设任何定时唤醒；
  3. **四大标准阶段清窗切点写入 `AGENTS.md`**：特别是在 **Stage 7A 签发完 `audit_lock.json`、正式进入 Stage 7B 开跑之前**，强制提示用户执行一次 `/compact`（或新开干净窗口），把写代码和排障期间攒下的十余万 Token 终端报错残余彻底清干净，满血进入正式实验执行。

#### 7. `audit_exp.py` 升级四重防编造铁桶

审查旧版 `audit_exp.py` 时我们还主动补上了一个静态分析短路漏洞——旧版只要看到绘图脚本里写了 `json.load`，就不再检查脚本下面有没有硬编码浮点数组（如果模型先假装 `json.load` 读个文件不用，再手写 `acc = [71.2, 74.5, 78.9, 81.3]` 画图就能混过去）。`v0.5.0` 把终审收紧为 **四把硬锁**：
1. **无条件 AST 序列/字典浮点字面量扫描**（不管脚本里有没有读文件，只要源码序列或字典里硬塞了 `>= 4` 个浮点结果常数一律报错拦截）；
2. **账本产出文件血统核验（`artifact_hashes` + `--strict-provenance`）**：`run_matrix.py` 在每个条件跑完时自动对产出的 JSON 数据文件计算 SHA-256 记入 `ledger.jsonl`，终审时严查绘图脚本读取的每个数据文件是否都来自有效账本且未被事后手改；
3. **`--replot` 干净重绘核验**：终审时由 `audit_exp.py` 亲自在干净子进程里把所有 `plots/plot_*.py` 重新跑一遍，确认磁盘上的 `.pdf / .png` 100% 由真实数据脚本现场生成且非空；
4. **`--require-table-evidence` 定量表格强制溯源**：扫描 `07_exp_results.md` 里所有带浮点指标的 Markdown 表格，凡漏标 `<!-- @evidence:... -->` 溯源锚点的表格直接判 `FAIL` 打回。

```bash
# v0.5.0 新增与升级的核心实验命令一览
python scripts/remote_gpu.py wait --workspace workspaces/demo --job-id smoke --timeout 900 --abort-on-anomaly
python scripts/run_matrix.py estimate --manifest workspaces/demo/experiments/exp_manifest.json --budget-hours 35
python scripts/run_matrix.py run --manifest exp_manifest.json --ledger results/ledger.jsonl --require-audit-lock --canary --gpus 0,1
python scripts/audit_exp.py --manifest workspaces/demo/experiments/exp_manifest.json \
  --ledger workspaces/demo/experiments/results/ledger.jsonl --results-md workspaces/demo/07_exp_results.md \
  --replot --strict-provenance --require-table-evidence
```





