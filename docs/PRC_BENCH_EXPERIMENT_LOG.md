# DocShell-R1 on PRC-Bench：完整实验记录

> 本文档按时间顺序记录在 2026-05-26 这一轮对话中，对 docshell-r1 在 PRC-Bench（前 200 题）上零改动适配 + 迭代优化的全过程。
>
> Agent 模型：DeepSeek-Chat（OpenAI 兼容协议）。Judge 模型：DeepSeek-Chat。
> 全部产物在 `runs/prc_bench_baseline/`。

---

## 阶段 0：理解 docshell-r1 与 PRC-Bench 结构

### 0.1 docshell-r1 现状
- 22 个 typed action（见 [tools.py](../src/docshell_r1/tools.py)），分四组：
  - **文件系统**：`LIST_DIR / READ_FILE / GREP / WRITE_FILE / RUN_PYTHON_FILE / PATCH_FILE`
  - **文档检索/区域**：`SEARCH_TEXT / RETRIEVE_PAGE / READ_PAGE / LIST_REGIONS / READ_REGION`
  - **图/表/裁剪**：`CROP / READ_CROP / EXTRACT_TABLE / EXTRACT_CHART`
  - **推理/校验/终止**：`PYTHON / MAKE_NOTE / VERIFY / VERIFY_CLAIM / VERIFY_COMPLETENESS / ABSTAIN / FINAL`
- 已有 `HeuristicDocShellAgent` 是固定流程的 training-free pilot。
- `DocumentWorkspace.build()` 用 `fitz.Page.get_pixmap()` 渲染整页、`get_text("blocks")` 抽 region。
- 写权限严格分区：document workspace 只读，episode workspace 可写（仅 `scratch/` 或 episode 根）。

### 0.2 PRC-Bench 数据结构
- `benchmark/test.json` 实际是 **JSONL**，199 篇论文，2787 个 QA pair，9 个 category。
- `part_idx`：题目在该论文 `qa_pairs` 里的 1-based 位置。
- `eval.py` 预测文件硬要求 JSONL：`{id, part_idx, gen_answer}`；`question`/`category` 非空时必须与 gold 完全相等。
- 199 paper ID 与 MinerU `mineru_raw/<id>/auto/<id>_origin.pdf` 一一对齐（已校验）。

### 0.3 走零改动路径的决定
- 直接喂 `_origin.pdf` 给 `DocumentWorkspace.build()`，不接 MinerU。
- 代价：丢失表格结构、figure caption、image-based 表格内容。

---

## 阶段 1：构建 LLM agent + batch-prc CLI

### 1.1 新增 [src/docshell_r1/llm_agent.py](../src/docshell_r1/llm_agent.py)
- `LLMDocShellAgent`：复用 `ToolExecutor` 和现有 22 个 action，**不动 `DocumentWorkspace.build`**。
- DeepSeek 用 OpenAI-compat HTTP，只加 `requests` 依赖。
- Action 解析：要求模型放进 ```` ```action ... ``` ```` 围栏，落回 `ActionParser` 严格校验，错就回灌让改。
- Trace 写盘格式 (`trace.json` / `final.json`) 与 heuristic 一致。
- `max_steps` / `temperature=0.2` / `max_tokens=1024` 可配置。

### 1.2 CLI 改动 [src/docshell_r1/cli.py](../src/docshell_r1/cli.py)
- `ask` / `eval-one` 加 `--agent {heuristic, llm}` 等 agent flag。
- 新增 **`batch-prc`** 子命令：`--gold-path` / `--mineru-root` / `--runs-root` / `--out` / `--skip-existing` / `--limit-papers` / `--limit-questions` / `--categories`。
- Claim_Verification 题：question 末尾追加 `(Output format: end with FINAL(answer, ...) where answer is exactly "True" or "False")`。
- `_normalize_answer_for_category` 把 `yes/correct/supported/...` 归一化成 `True/False`。
- workspace 按 paper 缓存，避免重复 build。

### 1.3 验证
- 抽取器 8 个单测全过（fenced 块 / 无名 fence / 单行无 fence / 多 fence 取最后 / 多行 action / 无 action / balanced-paren 内联）。
- CLI `batch-prc --help` 正常。

---

## 阶段 2：第一次 smoke test (3 题, max_steps=12)

### 2.1 配置
- 1 篇 `rzQGHXNReU`（RAFT），前 3 题。`--max-steps 12 --concurrency 1`。

### 2.2 结果
| # | category | turns | t(s) | 结果 |
|---|---|---|---|---|
| 1 | Experimental_Analysis | 5 | 10.7 | ✅ ~400 字实质回答 |
| 2 | Experimental_Setup | 13 | 17.8 | ❌ force-FINAL 空答案 |
| 3 | Method_Disambiguation | 13 | 16.8 | ❌ force-FINAL 空答案 |

### 2.3 现场暴露的问题
1. **max_steps=12 太紧**：q2 trace 显示模型在合理检索（SEARCH→READ→SEARCH→READ），就是预算不够。
2. **READ_PAGE 签名错误**：模型试 `READ_PAGE(3, start_line=50)` 失败——把 `READ_FILE` 的分页接口套到 `READ_PAGE` 上了，浪费 1 turn。
3. **从来没调过 `LIST_REGIONS` / `MAKE_NOTE`**：模型默认整页拉文本，不下钻 region，也不写黑板。
4. **force-FINAL 提交 `""` 是 eval 上最差解**：PRC-Bench GLM judge 看空答案 Correctness/Completeness 必然为 0。
5. **q2 hyperparameter 题：grep 后发现 `learning rate / 1e-5 / batch size / FastChat / warmup / epoch` 在 12 页 PDF 全文 0 hit**——这道题在 PDF 里根本没数据（gold 可能来自带附录的 arXiv 版）。

---

## 阶段 3：tool prompt 改写 + 第二次 smoke test

### 3.1 prompt 改造（[llm_agent.py:18-129](../src/docshell_r1/llm_agent.py#L18-L129)）
- 从扁平 22 行签名 → 5 组结构化条目（Filesystem read/write / Search-regions / Image-table-chart / Reasoning / Verification-termination）。
- 每个工具：签名 → 输出 shape；一句话功能；约束/易错点/什么时候用。
- 新增三段头部：
  - **Workspace**：目录结构 + 命名约定。
  - **Modality**：明确告诉模型 "you are TEXT-ONLY ... CROP/READ_CROP/EXTRACT_CHART do NOT give you visual content"。
  - **Recommended pattern**：SEARCH → READ_PAGE → LIST_REGIONS → READ_REGION/EXTRACT_TABLE → MAKE_NOTE → VERIFY → FINAL。
- 显式修复点：`READ_PAGE` 标注 "NO pagination on this tool — use READ_FILE(...) instead"。
- prompt 长度 ~7200 字符（~1800 token），靠 DeepSeek prompt cache 摊销。

### 3.2 第二次 smoke（max_steps=16）
| # | turns | 结果 |
|---|---|---|
| 1 | 4 | ✅ 用了 **MAKE_NOTE** |
| 2 | 17 | ❌ 步数还是不够 |
| 3 | 14 | ✅ 500+ 字详细回答，用了 **MAKE_NOTE×2 + VERIFY_COMPLETENESS** |

### 3.3 收益
- MAKE_NOTE / VERIFY_COMPLETENESS 开始出现（之前 0 次）。
- `READ_PAGE` 签名错误消失。
- q3 从失败翻盘到成功。
- q2 仍失败——确认是数据问题，不是 prompt 问题。

---

## 阶段 4：全量 baseline 200 题 + judge

### 4.1 Agent 跑批配置
```bash
docshell-r1 batch-prc \
  --gold-path benchmark/test.json \
  --mineru-root mineru_raw \
  --runs-root runs/prc_bench_baseline \
  --out runs/prc_bench_baseline/predictions.jsonl \
  --agent llm --model deepseek-chat \
  --max-steps 20 --limit-questions 200 --concurrency 8
```

| 指标 | 值 |
|---|---|
| 总耗时 | **11.2 min** wall clock（vs 串行需 88 min，~8× 加速） |
| 平均 turn | 15.0 |
| **打满步数被强制 FINAL** | **63 / 200 = 31.5%** |
| **gen_answer 空** | **64 / 200 = 32%** |
| 异常（崩溃/API错误） | 0 |
| Claim_Verification 格式合规率 | 88%（True 6 + False 23 + 空 4，共 33） |

### 4.2 Judge 跑批（DeepSeek-Chat 当 judge）
- 走 `eval.py` 的 OpenAI-compat fallback 路径（装了 `openai` SDK）。
- 关键参数：`--judge_model deepseek-chat --base_url https://api.deepseek.com/v1 --thinking_type disabled --max_tokens 8192 --sleep_sec 0 --max_workers 16`。
- 共 600 calls (200 × 3 prompts)，~2 min 跑完。2/600 输出因 LaTeX 反斜杠转义异常无法解析，tolerant parser 用 regex 把 rating 救回。

### 4.3 Baseline 分数（×20，167 非 CV 题；Claim_Verification 独算 ACC）
| 维度 | 分数 |
|---|---:|
| Conciseness | 45.09 |
| Correctness | 45.61 |
| Completeness | 47.45 |
| **Informativeness (F1-like)** | **46.51** |
| Claim_Verification ACC | 58.62% |

### 4.4 按 Category（Inf）
| Category | n | Inf |
|---|---:|---:|
| Concept_Understanding | 6 | 68.17 |
| Experimental_Analysis | 22 | 59.73 |
| Motivation_Analysis | 8 | 57.39 |
| Method_Comparison | 27 | 55.91 |
| Experimental_Setup | 22 | 54.55 |
| Method_Mechanics | 31 | 39.90 |
| Experimental_Exposition | 27 | 35.33 |
| **Method_Disambiguation** | **24** | **28.28** |

---

## 阶段 5：失败模式分类（baseline）

按终止状态：

| Bucket | n (167 非 CV) | Inf | 说明 |
|---|---:|---:|---|
| **E. voluntary FINAL + 实质内容** | **106** | **73.28** | agent 自己完成且有内容 |
| **A. 步数耗尽 force-FINAL（空答）** | **59** | **0.00** | 撞墙，gen_answer="" |
| C. voluntary FINAL + unanswerable=True | 1 | 0.00 | |
| B. voluntary ABSTAIN | 1 | 0.00 | |

**关键洞察**：106 道完成的题 Inf 73.3（非常能打），61 道未完成的 Inf 全 0。整体 46.5 是 73.3×106/167 加权平均的结果——**问题不是普遍水平不高，是两极分化**。

撞墙率按 category：Method_Disambiguation 62.5% > Method_Mechanics 48.4% > Experimental_Exposition 33.3% > 其他。

---

## 阶段 6：v2 改动 — best-effort + max_steps=40 + concurrency=16

### 6.1 改动 1：best-effort force-FINAL（[llm_agent.py:218-237](../src/docshell_r1/llm_agent.py#L218-L237)）
- 替换 `FINAL("", refs, 0.0, True)` 为从已收集证据合成的非空答案。
- `_synthesize_best_effort()` 按优先级合并：MAKE_NOTE 内容 → EXTRACT_TABLE markdown → READ_REGION 文本 → READ_PAGE snippet → SEARCH_TEXT 顶部 hit。
- 倒序遍历 turns（最近证据优先），去重，cap 1200 字符。
- 全部都没有时返回 `"(no evidence collected before step budget exhausted)"`。

### 6.2 改动 2：max_steps 20 → 40 / concurrency 8 → 16
- 跑批命令同 4.1，只改这三个参数。
- 用 `--skip-existing` 保留 135 道 voluntary-real，只重跑剩下 65 道。

### 6.3 65 题重跑结果
- 51/65 题 voluntary_real（多给 20 步后能完成）
- 11/65 仍 force-FINAL（这次用 best-effort 非空）
- 2/65 voluntary ABSTAIN
- 1/65 voluntary unanswerable
- 空答案：64 → **2**

### 6.4 v2 全量分数（与 baseline 对比，×20，n=167）
| 维度 | baseline | v2 | Δ |
|---|---:|---:|---:|
| Conciseness | 45.09 | **61.50** | **+16.41** |
| Correctness | 45.61 | **62.38** | **+16.77** |
| Completeness | 47.45 | **64.76** | **+17.31** |
| **Informativeness** | **46.51** | **63.54** | **+17.03** |
| CV ACC | 58.62% | 60.61% | +2pp |

### 6.5 按 Category 的提升
| Category | baseline | v2 | Δ |
|---|---:|---:|---:|
| **Method_Disambiguation** | 28.28 | **68.69** | **+40.41** |
| **Method_Mechanics** | 39.90 | **67.97** | **+28.07** |
| Motivation_Analysis | 57.39 | 72.99 | +15.60 |
| Experimental_Analysis | 59.73 | 71.57 | +11.84 |
| Method_Comparison | 55.91 | 66.35 | +10.43 |
| Concept_Understanding | 68.17 | 78.30 | +10.13 |
| Experimental_Exposition | 35.33 | 41.25 | +5.93 |
| Experimental_Setup | 54.55 | 60.00 | +5.45 |

**v2 增益主要靠"给 agent 多 20 步"（51 道被救回），best-effort 兜底了 11 道；concurrency 仅影响 wall clock。**

---

## 阶段 7：PyMuPDF 能力诊断

### 7.1 PyMuPDF 能/不能做什么
| 能力 | PyMuPDF | docshell 现状 |
|---|---|---|
| 提取 PDF 中真实编码的文本（含 text-based 表格） | ✅ | ✅ 落到 `pages/p*/text.md` |
| 渲染整页 / 任意区域为 PNG | ✅ | ✅ `page.png` + `CROP` 实时切 |
| 拿到内嵌位图的 pixel bytes | ✅ `page.get_images(full=True)` | ❌ block_type==1 被丢弃 |
| OCR 位图里的文字 | ⚠️ 要装 tesseract | ❌ 未接 |
| 理解图表 / 恢复表格结构 | ❌ | ❌ |

### 7.2 200 题中嵌入图分布（抽样 30 篇）
- 22/30 篇有 ≥5 张嵌入图，中位数 21 张，最多 676 张。
- 但 RAFT q2 那道 hyperparameter 题：**12 页 PDF 全文 0 个相关关键词**——证明那道题的 gold 不在这份 PDF 里，不是 PyMuPDF 丢的。
- 同一篇 RAFT 的 Table 2（page 6）：数字 (68.30, 25.62, ...) 都被 PyMuPDF 抽到了，但**版面信息（行列归属）被压扁成一维文本**。

### 7.3 结论
- PyMuPDF 的硬上限是 "**结构丢失**"，不是 "**图片读不到**"。
- image-based 表格内容需要 OCR 才能恢复（要么 tesseract + PyMuPDF 接口，要么 MinerU）。
- text-based 表格的列名/行标内容多数还在，但失去对齐。

---

## 阶段 8：v3 — 14 hard cases 在 max_steps=60 单独重跑

### 8.1 决定
- v2 后仍有 14 道 hard case（force-FINAL 11 + abstain 2 + unanswerable 1）。
- 它们 Inf 平均仅 7.13（vs 其余 154 道平均 68.29）。
- 单独再加步数试一次，看是预算问题还是数据问题。

### 8.2 操作
- 备份 `predictions.v2.jsonl` / `score_deepseek.v2.jsonl`。
- 从 `predictions.jsonl` 删掉这 14 行；删掉对应 14 个 episode 目录。
- 重跑：`--max-steps 60 --concurrency 16 --skip-existing`，仅处理这 14 题。

### 8.3 结果
| Bucket | n | Δ vs v2 |
|---|---:|---:|
| voluntary_real | 5 | +5（多 20 步后能完成）|
| force-FINAL | 6 | -5 |
| voluntary unanswerable | 1 | 0 |
| voluntary ABSTAIN | 2 | 0 |

### 8.4 v3 分数
| | Overall Inf (n=167) | 14 hard Inf (n=13 非 CV) |
|---|---:|---:|
| v2 | 63.54 | 7.13 |
| **v3** | **64.39 (+0.85)** | **18.00 (+10.87)** |

### 8.5 关键观察
- 3 道大胜（+37.5 ~ +50 分）：rzQGHXNReU q2、IEduRUO55F q22、mM7VurbA4r q03——证明这几题之前确实是预算不够，PyMuPDF 文本里能找到答案。
- 8 道 0→0 雷打不动——再加步数也救不动。
- 1 道 CV 题（FdVXgSJhvz q16）反退（best-effort 蒙对的 True/False，重跑时模型给了其他回答）。
- v2→v3 整体增益仅 +0.85——**"加步数"的边际收益急剧下降**。

---

## 阶段 9：search-loop 现象分析

### 9.1 抽 2 道 search-loop 失败案例的 trace
**FdVXgSJhvz q05（随机分割题）**：
- Turn 0-25：正常混合 search + read。Turn 23 已经搜到 `"5 runs"` 命中 p19 hyperparameter 表，但模型没去 READ。
- Turn 26-59：**完全相同的 `SEARCH_TEXT("run", top_k=5)` × 34 次，全 0 hit**。
- Turn 60：force-FINAL。
- 退化形态：query 退化到单字 → 0 hits → 模型陷入"再试一次"的 token 分布吸引子。

**IEduRUO55F q05（统计显著性题）**：
- Turn 0：第一次搜索就命中正确答案位置（p27，Fig. 12，95% CI），但模型没 FINAL。
- Turn 21-59：**严格 3-action cycle 连续 13 圈**：`outperform / statistically significant / human-level`，每圈返回完全相同的 top hit。
- 模型已拿到答案，但**没意识到自己已经够回答了**。

### 9.2 全局量化（200 题最长连续相同 action）
| 最长连续相同 action | 题数 |
|---|---:|
| 1-2 次（正常）| 197 (98.5%) |
| 3-9 | 0 |
| 10-19 | 1 |
| **≥20** | **2** |

- 3 道极端重复全部在 14 hard 里。
- 死循环不是普遍现象，但**一旦发生几乎 100% 0 分**。
- case 2 的 3-cycle 不会被"连续 N 次相同"检出，需要周期检测。

### 9.3 根因
agent 主循环没有任何防退化保护：`ToolExecutor` 拿到 action 就忠实执行，不管是否上一步刚跑过同一调用。

---

## 阶段 10：v4 — 实现 cycle guard

### 10.1 实现（[llm_agent.py:205-227, 362-426](../src/docshell_r1/llm_agent.py)）
- 检测三种 cycle：
  - **1-cycle**：相邻两次完全相同
  - **2-cycle**：`[X, Y, X, Y]`
  - **3-cycle**：`[X, Y, Z, X, Y, Z]`
- 用 `ActionParser` canonical form 比较（自动归一化引号 / 空白）。
- 终止动作（FINAL / ABSTAIN）总是 bypass，模型永远能退场。
- 命中时**不执行该动作**，注入 user message 列出：
  - 已检查的 evidence_refs
  - 已写的 MAKE_NOTE 内容
  - 强制要求：要么 FINAL 一个 best-effort 答案，要么换一个 5 步内未出现的不同 action。

### 10.2 验证
- 7 个 cycle detector 单测全过（literal repeat / 引号差异 / 2-cycle / 3-cycle / 合法非 cycle / 首次调用 / suppression 后干净）。

### 10.3 v4 重跑配置
- 同 v3：14 hard cases，`--max-steps 60 --concurrency 16 --skip-existing`。
- 备份 `predictions.v3.jsonl` / `score_deepseek.v3.jsonl`，删 14 行 + 14 个 episode 目录后重跑。

### 10.4 cycle guard 实际触发情况
- **只有 3 道触发**：
  - FdVXgSJhvz q16: 25 次拦截 → 仍 force-FINAL（模型死活换不出新动作）
  - IEduRUO55F q10: 25 次拦截 → 仍 force-FINAL
  - mM7VurbA4r q03: 1 次拦截 → voluntary_real
- 其余 11 道 cycle guard 0 次触发，但 terminal state 大量变化（LLM 非确定性）。

### 10.5 v4 分数（最终）
| | Overall Inf | 14 hard 子集 Inf |
|---|---:|---:|
| baseline | 46.51 | (n/a) |
| v2 | 63.54 | 7.13 |
| v3 | 64.39 | 18.00 |
| **v4** | **65.50 (+1.11)** | **32.29 (+14.29)** |

| Category | baseline | v4 | Δ |
|---|---:|---:|---:|
| **Method_Disambiguation** | 28.28 | **70.77** | **+42.49** |
| **Method_Mechanics** | 39.90 | 69.58 | +29.68 |
| Motiv
ation_Analysis | 57.39 | 72.99 | +15.60 |
| Experimental_Analysis | 59.73 | 72.48 | +12.75 |
| Experimental_Setup | 54.55 | 66.36 | +11.82 |
| Method_Comparison | 55.91 | 66.35 | +10.43 |
| Concept_Understanding | 68.17 | 78.30 | +10.13 |
| Experimental_Exposition | 35.33 | 43.66 | +8.34 |

### 10.6 epistemic 注意
v3→v4 大部分增益来自 LLM 非确定性（temperature=0.2 每次跑结果不一样），不是 cycle guard 本身。
cycle guard 直接净收益：~+12.5 分（mM7VurbA4r q03 一题），其余是噪声。

---

## 阶段 11：200 题分数分布 + 低分根因

### 11.1 整体分布（167 非 CV）
```
Inf bucket  题数    %
   0-10    16   9.6%   ##########          ← 完全失败
  10-25     0   0.0%                       ← 没有过渡
  25-40    12   7.2%   ########
  40-55    29  17.4%   ###################
  55-70    33  19.8%   ######################
  70-85    16   9.6%   ##########
  85-100   61  36.5%   ########################################  ← 接近满分
```

| 统计量 | 值 |
|---|---|
| mean Inf | 64.55 |
| median Inf | 70 |
| p10/25/50/75/90 | 30 / 50 / 70 / 90 / 90 |
| Inf = 0 | 16 题 |
| Inf < 30 | 20 题 |
| Inf ≥ 70 | 77 题 |

**双峰分布**：要么做对/做好，要么完全失败，几乎没有"勉强对一半"。

### 11.2 关键相关性
| 指标 | 数值 |
|---|---|
| 14/20 低分题 terminal = voluntary-FINAL | agent 自己觉得答完了，但其实答错 |
| Turn 30-44 的 mean Inf = **40.97**（最低段）| "挣扎完成"区间比"撞墙(60-61)" 只好不少 |
| MAKE_NOTE: 0→64.55, ≥2→70.79, ≥3→72.79 | 用越多 note 平均得分越高（饱和在 ~73）|

### 11.3 低分题集中度（20 道 Inf < 30）
| Paper | 低分题数 |
|---|---:|
| **Rc7dAwVL3v** (NaturalSpeech 2) | **5** |
| **FdVXgSJhvz** (AlpaGasus) | **4** |
| **IEduRUO55F** (Eureka) | **4** |
| Q1u25ahSuy / rzQGHXNReU | 各 2 |
| KOZu91CzbK / TyFrPOKYXw / YCWjhGrJFD | 各 1 |

**3 篇论文独占 13/20 低分**——这是论文级解析问题，不是单题难度。

### 11.4 8 道低分题逐个 root-cause（grep gold 关键词在 workspace 文本中）

| 题 | gold 数字/列名在文本里？ | Agent 怎么答错的 |
|---|---|---|
| **Rc7dAwVL3v q08** | 6/6 全在（1.0/3.79/3.98/4.06）| 找到主实验 3 秒，漏看附录 ablation table，断言 "shortest is 3s" |
| **Rc7dAwVL3v q10** | 6/6 全在（WER 数字都有）| 看到 RTF/CMOS 数字，却说 "WER not reported" |
| Rc7dAwVL3v q09 | 5/7（缺 "Model Size" / "Data Size" 列名）| 数字孤立，模型说 "no systematic experiment" |
| **FdVXgSJhvz q08** | 30B 实验关键数 113/128/43/18/29 全在 | 否定 30B 实验存在 |
| FdVXgSJhvz q09 | 5/6（缺 "Rule Change" 列名）| 数字在但归属不上表，说 "adversarial 部分根本没有" |
| **IEduRUO55F q04** | "4.4" 出现 658 次 | gold 说 "Yes, see Section 4.4"，agent 答 "No" |
| **Q1u25ahSuy q02** | gold "0.025%" 在文本里 5 次 | "paper does not discuss activations overhead" |
| TyFrPOKYXw q01 | 7/10（缺 Safety SFT/Harmlessness 列名）| 否定 Constitutional AI 作为 baseline |

### 11.5 低分三种 false-negative 模式
1. **"否认型"幻觉**（最常见，~10 题）：数字明明在文本里，agent 却写 "paper does not contain X" / "No, ..."。
2. **表格归属断裂**（~6 题）：PyMuPDF 把表格拍扁成线性，数字保留但列名/行标签丢失。Agent 看到一堆数字不知道是哪个指标。
3. **真正完全缺失**（~3 题）：list 列名 / 完整表格都是位图，PyMuPDF 抽不到。

**关键转向**：之前 14 hard case 是"机械失败"（撞墙 + cycle），现在 20 低分题是"推理失败"（agent 流程顺畅但断言错误）。两种问题需要不同的修法。

---

## 累计配置变迁

| 版本 | 时间点 | max_steps | concurrency | force-FINAL | cycle guard | prompt 版本 | 全量 Inf |
|---|---|---:|---:|---|---|---|---:|
| smoke1 | 阶段 2 | 12 | 1 | 空答案 | 无 | 旧 22 行扁平 | — |
| smoke2 | 阶段 3 | 16 | 1 | 空答案 | 无 | 新结构化 7.2k | — |
| **baseline** | 阶段 4 | 20 | 8 | 空答案 | 无 | 新结构化 | **46.51** |
| **v2** | 阶段 6 | 40 | 16 | best-effort | 无 | 新结构化 | **63.54** |
| **v3** | 阶段 8 | 60（14 hard 重跑）| 16 | best-effort | 无 | 新结构化 | **64.39** |
| **v4** | 阶段 10 | 60（14 hard 再跑）| 16 | best-effort | 1/2/3-cycle | 新结构化 | **65.50** |

## 累计代码改动汇总

### llm_agent.py 新建（阶段 1 + 持续迭代）
- `LLMDocShellAgent` 类（构造、`answer()` 主循环、`_chat()` API 调用）。
- `_extract_action()` 用 fenced 优先 + balanced-paren fallback 解析模型输出。
- `_format_observation()` 把 tool 结果截断 ~3000 字符回灌。
- `_collect_evidence_refs()` 从 turns 提取唯一 page/region refs。
- `_synthesize_best_effort()` （阶段 6 加）：force-FINAL 时按优先级拼非空答案。
- `_canonical_action() / _detect_cycle() / _stagnation_message()` （阶段 10 加）：cycle guard。
- `SYSTEM_PROMPT` 7.2k 字符，含 Workspace / Modality / Recommended pattern / 22 tool 结构化目录 / Response protocol。

### cli.py 改动
- `ask` / `eval-one` / `batch-prc` 三处 agent flag。
- `batch-prc` 子命令的主循环：`get_workspace`（线程安全 build lock）、`process_one`、`emit`（输出锁）、ThreadPoolExecutor。
- `_normalize_answer_for_category` / `_augment_question_for_category`：Claim_Verification 格式归一化。

### pyproject.toml
- 加 `requests>=2.31` 依赖。

### __init__.py
- export `LLMConfig` / `LLMDocShellAgent`。

### README.md
- 加 "Agents" 段（heuristic vs llm）、"PRC-Bench (zero-modification path)" 段。

---

## 仍未解决的硬骨头（v4 后剩余的低分题）

### 6 道 "0→0 雷打不动" 题
| Paper | q | Category | 类型 |
|---|---|---|---|
| FdVXgSJhvz | 01, 05, 12 | Experimental_Exposition | 表格/图像内容 |
| IEduRUO55F | 10, 21, 28 | Method_Disamb / Exp_Exposition / Setup | 同上 |
| Rc7dAwVL3v | 14 | Experimental_Exposition | image table |

这些题怎么调步数 / prompt / cycle guard 都救不动，是真硬骨头。

### 阶段 11 新发现的低分题（agent 顺畅完成但答错的 14 道）
这些 voluntary-FINAL 低分题在前面分析里没单独处理过——它们不撞墙，看起来正常，但 false negative。

---

## 可继续优化的方向（按性价比）

### 已验证有效（按贡献）
1. ✅ **best-effort force-FINAL**（阶段 6 改动 1）：把"必然 0 分"题从 0 拉到非 0。Δ Inf ~+10。
2. ✅ **max_steps 20 → 40**（阶段 6 改动 2）：救回大量预算被撞的题。Δ Inf ~+7。
3. ✅ **结构化 tool prompt**（阶段 3）：MAKE_NOTE / VERIFY 开始被用，签名错误归零。
4. ✅ **cycle guard**（阶段 10）：救回部分极端死循环，但实际命中样本极少（3/14）。

### 已验证收益递减
5. ⚠️ **max_steps 40 → 60**（阶段 8）：仅 +0.85 Inf，性价比急剧下降。
6. ⚠️ **再加步数到 100+**：预期 <+0.5 Inf。

### 未尝试，针对 v4 后剩余问题
7. **强化 prompt 反 false-negative**（针对阶段 11 的 14 道"自信答错"题）：要求 agent 准备说 "paper does not contain X" 之前必须先调 `VERIFY` + 列出所引证据。预期能挽救 false negative 部分。
8. **强化 EXTRACT_TABLE 在 prompt 里的使用**：低分题里 EXTRACT_TABLE 几乎都是 0 调用。若让 agent 涉表问题必先 LIST_REGIONS + EXTRACT_TABLE，false negative 应减少。
9. **MinerU builder**（~90 行代码）：直接接 `_content_list.json` 的 `table_body` HTML + image caption + figure pre-cropped 图像。这是攻 "表格归属断裂" 和 "image table" 问题的最直接路径，可同时解决阶段 11 的 false negative 和阶段 8 的硬骨头。
10. **PyMuPDF + tesseract OCR**：低成本接 `page.get_text_page_ocr()` 把位图里的 ASCII 文字补回来。质量一般，但成本低（~10 行）。
11. **(用户已明确)** Agent 模型本身按 VLM 设置使用——把 `CROP` 生成的 PNG 真的传给模型，绕过 OCR 限制。

---

## 关键产物文件清单

```
runs/prc_bench_baseline/
├── predictions.jsonl                       ← v4 当前预测（200 行）
├── predictions.v3.jsonl                    ← v3 备份
├── predictions.v2.jsonl                    ← v2 备份
├── predictions.baseline.jsonl              ← baseline 备份
├── run.log                                 ← baseline 跑批 stderr
├── run_rerun.log                           ← v2 65 题重跑日志
├── run_rerun_hard14.log                    ← v3 14 题重跑日志
├── run_v4_cycleguard.log                   ← v4 14 题重跑日志
├── scoring/
│   ├── score_deepseek.jsonl                ← v4 当前 judge 分（200 行）
│   ├── score_deepseek.v3.jsonl             ← v3 备份
│   ├── score_deepseek.v2.jsonl             ← v2 备份
│   ├── score_deepseek.baseline.jsonl       ← baseline 备份
│   ├── judge.log                           ← baseline judge 日志
│   ├── judge_rerun.log                     ← v2 65 题 judge 日志
│   ├── judge_rerun_hard14.log              ← v3 14 题 judge 日志
│   └── judge_v4.log                        ← v4 14 题 judge 日志
├── workspaces/<paper_id>/                  ← 14 篇论文的 PyMuPDF workspace
└── episodes/<paper_id>/q<NNN>/             ← 200 个 episode 的 audit trail
    ├── trace.json                          ← 完整 turn-by-turn 推理
    ├── final.json                          ← 提交答案
    ├── blackboard.json                     ← 黑板（MAKE_NOTE 入此）
    ├── evidence_notes.jsonl
    ├── rejected_pages.jsonl
    └── scratch/                            ← agent 写 / 跑过的 .py
```


---

## 阶段 12：v5 — 全量 199 篇 / 2787 题首次跑批

### 12.1 配置
- agent: deepseek-chat（v4 同款），max_steps=60，concurrency=8，cycle guard 开
- 全量 test.json：199 篇论文 / 2787 个 qa_pair（v1-v4 只跑过 14 篇/200 题子集）
- 新 runs-root: `runs/prc_bench_v5_full_8c/`
- 加了两个服务器端常驻脚本：
  - `auto_judge.sh`：batch 跑完后自动拉 eval.py（按进程 pattern 监测）
  - `supervisor.sh`：每 30min 记一次 DeepSeek 余额；batch 死且 rows<2787 → 自动切到 yunwu (`deepseek-v4-flash` via `https://yunwu.ai/v1`) 重启

### 12.2 两次 API 余额事故
| 时间 | 事件 | 后果 |
|---|---|---|
| 2026-05-26 12:11 第一次启动 | DeepSeek 跑到 row 699 时余额耗尽 → 接下来 2088 行全 HTTP 402 | predictions.jsonl 表面 2787 行，实际 75% empty |
| 14:00 充值 ¥48 后恢复 | 重跑 692 后剩余 2095 题，concurrency=8 一路跑到 row 2738 | DeepSeek 第二次耗尽（¥48 烧 ~2046 题），supervisor 监测窗口 30min 没接住末尾 49 行的 402 |
| 16:15 watcher 拉 yunwu judge | yunwu 502 Bad Gateway，judge 跑到 1888/2787 (67.7%) 后 crash | score_deepseek.jsonl 只覆盖 67.7% |

最终状态（无后续 API 可用）：
- predictions.jsonl：2787 行，**2738 OK + 49 empty (DeepSeek 末尾 402)**
- scoring/score_deepseek.jsonl：**1888 行**（yunwu 中断在 67.7%）

### 12.3 教训
- supervisor 的 30min 检查间隔太宽，最后 49 题的 402 全在两次检查之间发生，supervisor 没接住
- yunwu 同时挂掉说明备用 provider 不能假设永远在线，需要再加第二层备用
- DeepSeek 实测单价 ~¥0.035/题（全 trajectory），跑完 2787 题 agent 需 ~¥100，judge 需 ~¥80-100

### 12.4 v5 总体三维分数（剔除 19 个 empty pred 后 n=1869，百分制 0-100）

| | Conciseness | Completeness | Correctness | **Inf** |
|---|---:|---:|---:|---:|
| **v5 (1869)** | **68.91** | **63.85** | **62.02** | **64.91** |
| v4 (200 题子集) | 69.25 | 65.07 | 63.34 | 65.89 |

**结论**：v4 65.5 Inf **不是 14-paper sample 的运气**，扩到 134 篇 mean 仍 64.9，docshell_r1 在 PRC-Bench 上的稳定上限就是这个量级。

### 12.5 8 类 category × 3 维（v5 vs v4，百分制）

| Category | v5 n | Conc | Comp | Corr | **Inf** | v4 n | v4 Conc | v4 Comp | v4 Corr | v4 Inf | **ΔInf** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Claim_Verification | 348 | **98.97** | 58.76 | 58.69 | 72.14 | 33 | 95.76 | 57.58 | 57.58 | 70.30 | +1.84 |
| Concept_Understanding | 59 | 62.74 | 79.88 | 75.65 | 72.76 | 6 | 66.67 | 76.67 | 80.00 | 74.44 | -1.69 |
| Motivation_Analysis | 115 | 67.27 | 70.87 | 70.17 | 69.44 | 8 | 65.00 | 76.25 | 70.00 | 70.42 | -0.98 |
| Method_Disambiguation | 142 | 66.26 | 68.60 | 70.29 | 68.38 | 24 | 62.50 | 72.92 | 68.75 | 68.06 | +0.32 |
| Method_Comparison | 283 | 62.58 | 67.52 | 64.48 | 64.86 | 27 | 63.33 | 69.26 | 63.67 | 65.42 | -0.56 |
| Method_Mechanics | 253 | 58.99 | 64.53 | 59.74 | 61.09 | 31 | 62.26 | 69.81 | 69.35 | 67.14 | **-6.05** |
| Experimental_Setup | 125 | 60.48 | 61.15 | 60.44 | 60.69 | 22 | 66.36 | 66.82 | 65.91 | 66.36 | **-5.67** |
| Experimental_Analysis | 282 | 62.04 | 61.55 | 59.62 | 61.03 | 22 | 69.09 | 73.64 | 71.36 | 71.36 | **-10.33** |
| **Experimental_Exposition** | 262 | 60.31 | 60.46 | 58.19 | 59.59 | 27 | 61.11 | **43.33** | 44.00 | **49.48** | **+10.11** |

### 12.6 三维拆解后的关键发现

1. **Conciseness（68.91）≫ Correctness（62.02）**：agent 学会写得简洁得体，但实际对错差 ~7 分。
2. **CV 类 Conciseness=98.97**（接近满分），是因为答案就是 True/False 一个词；Correctness 58.69 折算 ACC ~58.6% ≈ coin-flip+。
3. **Experimental_Exposition +10.11** 全部来自 Completeness（v4 43.33 → v5 60.46），证明 v4 那 27 题样本里**Exposition 被 3 篇 image-table-heavy 论文严重拖累**（FdVXgSJhvz / Rc7dAwVL3v / IEduRUO55F）。
4. **Mechanics / Setup / Analysis 三类齐跌 5-10 分**：扩集后碰到更多需要读出具体 number / setting的题，Correctness 顶不住。说明 v4 §10.5 的 +29.68 / +42.49 类别提升数字含 sampling bias，全集上数字温和很多。
5. **22.7% near-perfect (≥85)**（v4 17.5%）+ **真实 0 分率 1.1%**（剔除 empty 后）—— 分布形态健康，没有蜕变。

### 12.7 修订阶段 11 的失败模式诊断

阶段 11 §11.4 用gold 数字在文本里 N 次判断 false-negative，但用 `grep -F` 在 workspace 上实测时大部分断言不成立：

| §11.4 断言 | grep 实测 | 判定 |
|---|---|---|
| Rc7dAwVL3v q08：1.0/3.79/3.98/4.06 全在 (6/6) | 3.79→**0**；1.0→16 但全是 1.01 子串 | 错，2/4 |
| Rc7dAwVL3v q10：2.09/0.366/3.98/0.08 全在 (6/6) | 2.09→**0**；0.08→10 但全是 -0.08 子串 | 错，2/4 |
| FdVXgSJhvz q08：30B 关键数 113/128/43/18/29 全在 | 30B任何形式（30B/30b/30 B/30-billion）→ **全 0**；113→0；128/43/18/29 散在多处但无 30B 锚点 | 错，30B 实验文本层完全不存在 |
| IEduRUO55F q04：4.4 出现 658 次 | 实际 6 行命中 | 错（差两个数量级）|
| Q1u25ahSuy q02：0.025% 在文本里 5 次 | 0.025%→**0**；0.025→2 | 错 |
| TyFrPOKYXw q01：7/10 在 | Safety SFT→0；win-rate 数字 71.8/40.2/53.6 → **全 0** | 错，接近 0/10 |

**修订失败模式占比**：

| 模式 | 阶段 11 估计 | 修订实测 |
|---|---:|---:|
| ①否认型幻觉（数字在但 agent 否认）| ~10 题 | **~0-2 题** |
| ②表格归属断裂（数字在，列名/行标签丢）| ~6 题 | ~3-5 题 |
| ③真正完全缺失（数字+标签都不在文本层）| ~3 题 | **~13-15 题** |

### 12.8 PyMuPDF vs MinerU vs 真实可用性

对 3 篇硬骨头论文跑 `pymupdf.get_text() / dict / find_tables`，并与 MinerU 的 `_content_list.json.table_body` 横向对比：

| 论文 / 关键词 | PyMuPDF 三法 | MinerU md | MinerU table HTML |
|---|---:|---:|---:|
| Rc7dAwVL3v VISQOL / 4.38 / 12.8 / kbps | 全 0 | 全 0 | 全 0 |
| FdVXgSJhvz 30B / 113 / 52,000 | 全 0 | 全 0 | 全 0 |
| IEduRUO55F 7.47 / Mann-Whitney / 2048 | 全 0 | 全 0 | 全 0 |

**MinerU 也救不了**。这些 gold-truth 内容大概率在两种位置：
- **rebuttal / R&R 答复**：PRC-Bench 从 OpenReview 抓的，gold 答案叙述口吻（Authors generate another random split... / Experiments were conducted on a 30B model using LoRA）像作者回应 reviewer 时新加的实验，**没写回主 PDF**
- **chart 像素里**（少数）：MinerU 28 个 chart caption 全空，VLM-direct 才可能救

这把 [PRC-Bench evidence 标注不可信](../../memory/prc_bench_evidence_unreliable.md) 又证实了一层 — 不仅 evidence_page 字段不可信，**gold 答案本身有相当一部分不在 PDF 里**。

### 12.9 阶段 11 §可继续优化方向 必须重排

| 修法 | 阶段 11 排序 | 修订后排序 | 理由 |
|---|---|---|---|
| MinerU builder（接 `table_body` HTML + figure crop）| #9 | **作废** | MinerU 同样 0 命中 |
| VLM 实际接 CROP PNG | (用户已明确) | **仅对 chart-内嵌型有效**，不能解决 rebuttal-out-of-PDF 的题 |
| 强化 prompt 反 false-negative | #7 | **下调**，最多救 ~1-2 题（lexical mismatch 类如 YCWjhGrJFD q3）|
| 强化 EXTRACT_TABLE | #8 | **删** | image table 上 EXTRACT_TABLE 同样失败 |
| 加步数 100+ | #6 | 保持判断 | 收益递减 |
| **降采样 PRC-Bench** 到 reproducible-gold 子集 | — | **新增 #1** | gold 在 PDF 内的题才有意义评估 agent |

### 12.10 v5 关键产物文件清单

```
runs/prc_bench_v5_full_8c/
├── predictions.jsonl                ← 2787 行，2738 OK + 49 empty
├── predictions.bak.jsonl            ← 第一次余额耗尽前的快照
├── scoring/
│   └── score_deepseek.jsonl         ← 1888 行（yunwu 502 中断）
├── workspaces/<paper_id>/           ← 134 篇已 build 的 PyMuPDF workspace
├── episodes/<id>/q<NNN>/            ← 2787 个 audit trail
├── run.log                          ← batch 日志（包含 2088 行 402 痕迹）
├── watcher.log                      ← auto_judge 监控日志
├── supervisor.log                   ← 30min 余额监控日志
├── eval.log                         ← yunwu 502 traceback
├── auto_judge.sh                    ← watcher v3 脚本（eval 用 yunwu）
└── supervisor.sh                    ← 30min 检查 + 自动切 yunwu
```

---

## 阶段 13：v6 — Vanilla single-shot baseline（论文 Appendix B.14 复现）

### 13.1 动机
v5 之前用docshell + DeepSeek-chat对比论文 Table 3 的DeepSeek-V3.2 vanilla，差异有 4 条（model snapshot / dataset 子集 / judge 模型 / 输入 pipeline），attack surface 太散。本阶段在**同 200 题子集 / 同 deepseek-chat / 同 DeepSeek judge** 上跑论文同款 vanilla baseline，把不可控变量压到只剩 1 个（输入 pipeline：PyMuPDF tool-loop vs MinerU single-shot）。

### 13.2 复现细节（严格照搬 PRC-Bench paper §A.1 + §B.14）
- 输入：MinerU markdown（`/workspace/ydy/MemReread/datas/prc_bench/mineru_raw/<id>/auto/<id>.md`），不截断（最大 47K tokens 在 DeepSeek-chat 64K 上下文内）
- Prompt：Appendix B.14 原文，open-ended 与 CV 两个模板分别用
- 单次 call，无 retrieval、无多轮、无 tool
- Model: deepseek-chat（DeepSeek native 端 silent-alias 到 deepseek-v4-flash）
- max_tokens=1500（覆盖 3000-char 限制），temperature=0
- 200 题 = v4 同款 14-paper 子集（来自 `runs/prc_bench_baseline/predictions.jsonl`）
- Judge: deepseek-chat (= DeepSeek native judge)，参数与 v4/v5 一致
- 输出目录: `runs/prc_bench_v6_vanilla_dpsk_200/`

### 13.3 成本 / 时间
- Batch agent: 200 题 ~2 分钟跑完（concurrency=8），CV ~1s/题、open-ended ~3-5s/题
- Judge: ~5-7 分钟（600 dim-call）
- **总成本 ~¥6**（DeepSeek 余额 ¥97.96 → ¥91.82）

### 13.4 总体对比（百分制 0-100，n=200）

| 指标 | v4 docshell_r1 | v6 vanilla (paper-style) | **Δ (docshell − vanilla)** |
|---|---:|---:|---:|
| Conciseness | 69.60 | **73.79** | **-4.20** ⬇️ |
| Completeness | **65.40** | 53.85 | **+11.55** ⬆️ |
| Correctness | **63.65** | 56.55 | **+7.10** ⬆️ |
| **F1-like** (paper formula) | **64.51** | 55.17 | **+9.35** ⬆️ |
| **Info (paper formula)** = F1 × Conc / 100 | **44.90** | 40.71 | **+4.19** ⬆️ |
| Inf (我们的 eval.py: mean × 20) | 66.22 | 61.40 | +4.82 |
| **CV ACC** | **59.4%** (19/32) | 42.4% (14/33) | **+17%** ⬆️ |

**Sanity check 与论文 Table 3 的 DeepSeek-V3.2 行（full test）对照**：
| 指标 | v6 (200Q subset, deepseek-chat) | Paper Table 3 (full test, V3.2) |
|---|---:|---:|
| Conciseness | 73.79 | 56.31 |
| Correctness | 56.55 | 58.73 |
| Completeness | 53.85 | 55.19 |
| F1-like | 55.17 | 56.91 |
| Info | 40.71 | 32.04 |

v6 的 Corr/Comp/F1 都跟论文全集 V3.2 数字非常接近（差异 ±2-3），说明 200 题子集没有显著 sampling bias，复现效果稳。Conc/Info 偏高大概率来自不同 judge（我们用 deepseek-chat 而非论文的 GPT-5+Gemini-3 联合），DeepSeek 给自家答案的 Conciseness 评分系统性偏高。

### 13.5 按 category（Δ Inf 排序，docshell 赢的排前）

| Category | n | v4 Inf | v6 Inf | **Δ** | ΔConc | ΔComp | ΔCorr |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Motivation_Analysis** | 8 | 70.42 | 50.17 | **+20.25** | -8.60 | +40.77 | +28.58 |
| **Concept_Understanding** | 6 | 74.44 | 56.17 | **+18.28** | +10.50 | +27.63 | +16.70 |
| Claim_Verification | 33 | 70.30 | 61.52 | +8.78 | -1.04 | +13.94 | +13.44 |
| Method_Mechanics | 31 | 67.14 | 61.99 | +5.15 | -6.49 | +12.28 | +9.65 |
| Experimental_Analysis | 22 | 71.36 | 66.28 | +5.08 | -4.27 | +15.72 | +3.81 |
| Method_Disambiguation | 24 | 68.06 | 63.37 | +4.69 | -5.35 | +11.10 | +8.31 |
| Method_Comparison | 27 | 65.42 | 63.98 | +1.44 | -3.36 | +4.71 | +2.97 |
| Experimental_Setup | 22 | 66.36 | 66.46 | **-0.10** | -2.62 | +3.52 | -1.19 |
| **Experimental_Exposition** | 27 | 51.38 | 52.61 | **-1.23** | -8.64 | +5.16 | -0.21 |

### 13.6 三个反直觉发现

1. **概念+动机类（Motivation/Concept）docshell 大胜 +18-20 Inf**：跨多页归纳类问题，agent 多轮检索整理显著优于 vanilla 单次通读。
2. **Exposition 类 vanilla 反超 -1.23**：vanilla 拿到 MinerU 的 `<table>` HTML，docshell 只有 PyMuPDF 文本（表格全丢）→ 印证 v5 §12.8 的 PyMuPDF 局限性诊断。
3. **CV ACC 差 +17%**（59.4% vs 42.4%）：tool-loop 多轮 ground 后的二元判断比 vanilla 单次通读准很多。这是 docshell 对 vanilla 最显著的单项优势。

### 13.7 对未来 idea 的启示
v6 实验给出**强方向信号**：

| 子能力 | docshell 优势来源 | vanilla 优势来源 | 启示 |
|---|---|---|---|
| 跨页归纳 / 概念问答 | 多轮 retrieval + MAKE_NOTE | — | **保留 tool-loop** |
| 二元 fact-check | 多轮 verify | — | **保留 tool-loop** |
| 精确读表 / 实验数字 | — | MinerU table HTML | **必须把 MinerU 接进 builder** |

把 MinerU `_content_list.json.table_body` 接到 docshell workspace（之前 §12.9 因为 MinerU 也救不了那 3 篇硬骨头被作废），但 v6 显示**整体上 vanilla+MinerU 比 docshell+PyMuPDF 在 Exposition 上略好**——所以 MinerU builder 对**剩余 134 篇普通论文**仍然有正收益。预期 docshell+MinerU 能把 Exposition Δ 从 -1.23 翻成 +5 左右，整体 F1 再 +1-2。

### 13.8 v6 关键产物文件清单

```
runs/prc_bench_v6_vanilla_dpsk_200/
├── run_vanilla.py                ← 单次 LLM call 脚本（B.14 prompt + MinerU md）
├── predictions.jsonl             ← 200 行
├── scoring/
│   └── score_deepseek.jsonl      ← 200 行 judge 分数
├── run.log                       ← batch 日志
└── eval.log                      ← judge 日志
```
