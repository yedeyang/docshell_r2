# v19 MinerU-first Workspace Report

**Date**: 2026-06-24  
**Branch**: `mineru-workspace` (commit pending)  
**Goal**: 把 DocShell-R2 的 workspace 从 PyMuPDF 启发式重建为 MinerU 主导的结构化数据源，验证对 200 题 MMLongBench-Doc subset 的影响。

## TL;DR

| 指标 | v15 (PyMuPDF) | v19 (MinerU-first) | Δ |
|---|---|---|---|
| **Overall Acc** | 69.00% | **69.50%** | **+0.50** |
| Unanswerable | 92.9% | **100.0%** | **+7.1** |
| Float | 70.0% | 76.7% | +6.7 |
| List | 48.1% | 55.6% | **+7.4** |
| Int | 55.6% | 46.3% | **−9.3** |
| Str | 74.5% | 72.3% | −2.1 |

结论：**workspace 结构化质量大幅提升但全题型 acc 仅 +0.5pt**。MinerU 重排的 reading order 帮 unans/list/float 类，但在 Int 类（多为单元格计数题）反而伤了 9pt，**suggests prompt 重写对 LLM 的 calling pattern 影响过大**，需要回退一部分 prompt 改动。

---

## 1. Workspace 构建方式（v19）

**架构**：MinerU 主路径 + PyMuPDF 兜底。

### 1.1 改动文件

| 文件 | 状态 | 改动 |
|---|---|---|
| `src/docshell_r1/mineru_workspace.py` | **新增 304 行** | overlay 函数 `apply_mineru_overlay()`，把 MinerU `content_list.json` 翻译为 visual_index/table_facts 并重写 pages/text.md |
| `src/docshell_r1/cli.py` | 改 4 行 | import + 调用 overlay |
| `src/docshell_r1/llm_agent.py` | 改 2 处 | prompt 文案：MinerU 已从 "optional sidecar" 变 "PRIMARY structured source"；强制要求 TABLE_SEARCH/GREP mineru 优先 |
| `src/docshell_r1/vision_client.py` | 改 1 处 | 跳过 `temperature` 当 model 是 `opus-4-8`/`sonnet-4-8`（API 已 deprecate） |

### 1.2 数据准备

- 跑 MinerU `magic-pdf` 1.3.12 在 colqwen env，GPU 2/6/7 并行
- 输出到 `/workspace/ydy/MMLongBench-Doc/mineru_raw/<stem>/auto/`：`<stem>.md` + `<stem>_content_list.json` + `images/`
- 99 个 200 题用到的 doc，加上 5 个已有的 PRC-Bench 留下的，共 **104 doc / 4492 页** ≈ 2 小时（含模型加载 + 大文档慢点的尾部 obs-productdesc-en 65 页 OCR 跑了 60 分钟）

### 1.3 Workspace 质量验证

| 指标 | v15 | v19 |
|---|---|---|
| docs with `mineru/` sidecar | 5/135 (3.7%) | **99/99 (100%)** |
| visual_index `source=mineru` ratio | 0% | **41.4%** (4123/9970) |
| table_facts `source=mineru` ratio | 1.2% | **59.2%** (1161/1962) |
| pages with MinerU reading-order text.md | 0/4492 | **4492/4492 (100%)** |

NETFLIX_2015_10K 第一张 v15 vs v19 对比：
- **v15** `p0002_table001`：caption=`"Table of Contents"`，rows=0，facts=1 行（只是目录页误检为表）
- **v19** `p0015_table001_mineru`：5 行结构化股价数据，facts 每行带列名 `High: First quarter $; Low: 69.50; ...`

## 2. v19 评测结果（GPT-4o extract + eval_score）

### 2.1 整体

```
Overall Acc:  69.50%  (Question Number: 200)
Single-page:  66.36% (n=92)
Cross-page:   52.93% (n=67)
Unanswerable: 100.0% (n=42)  ← 满分！
```

### 2.2 按 answer_format（关键拆分）

| format | n | v15 | v19 | Δ |
|---|---|---|---|---|
| **None** (unans) | 42 | 92.9% | **100.0%** | **+7.1** |
| **Float** | 30 | 70.0% | **76.7%** | **+6.7** |
| **List** | 27 | 48.1% | **55.6%** | **+7.4** |
| **Str** | 47 | 74.5% | 72.3% | −2.1 |
| **Int** | 54 | 55.6% | **46.3%** | **−9.3** |

### 2.3 按 evidence_source（表证据是重点检验项）

| source | n | v15 | v19 | Δ |
|---|---|---|---|---|
| `[Table]` only | 25 | 64.0% | **68.0%** | +4.0 |
| `[Pure-text]` only | 27 | 66.7% | **74.1%** | **+7.4** |
| `[Chart]` only | 22 | 59.1% | 63.6% | +4.5 |
| `[Figure]` only | 33 | 63.6% | **54.5%** | **−9.1** |

### 2.4 按 doc_type

| doc type | n | v15 | v19 | Δ |
|---|---|---|---|---|
| Tutorial/Workshop | 26 | 61.5% | **76.9%** | **+15.4** |
| Administration/Industry | 17 | 70.6% | 76.5% | +5.9 |
| Research report | 56 | 73.2% | 75.0% | +1.8 |
| Financial report | 22 | 54.5% | 54.5% | ±0 |
| Academic paper | 36 | 69.4% | 63.9% | **−5.6** |
| Guidebook | 30 | 73.3% | 66.7% | **−6.7** |
| Brochure | 13 | 76.9% | 69.2% | **−7.7** |

## 3. 收益归因分析

### 3.1 拿分项（验证 MinerU 价值）

- **Unans +7.1pt → 100%**：MinerU 重排的 reading-order text.md 让 LLM 更可靠地判断"题问的页根本没出现"，避免 hallucination。
- **List +7.4pt + Float +6.7pt**：MinerU 表 HTML rows 让 list 题（如"列出公司全资子公司"）能直接读到完整列表；Float 题（如百分比、汇率）从 MinerU flattened_rows 里精确提取。
- **Pure-text +7.4pt**：MinerU reading-order 修了 PyMuPDF 多栏乱序问题，纯文本题命中率显著提升。
- **Tutorial/Workshop +15.4pt**：这类文档大量代码示例 + 步骤列表，MinerU 的 markdown 比 PyMuPDF 的 `page.get_text()` 干净非常多。

### 3.2 失血项（需要修）

#### 3.2.1 Int −9.3pt：MinerU 不擅长视觉计数

Int 题 54 道里大量是"图里有几个 X"，靠 LLM 看图数。v19 prompt 改成"先 TABLE_SEARCH/GREP MinerU 优先"，**模型不去 READ_VISUAL 就直接答了**。

**修复方案**（v20）：在 prompt 里把 Int+视觉计数题留给 vision path，只把 numeric/table 题导向 MinerU。

#### 3.2.2 Figure 类 −9.1pt：vision 路径被边缘化

Figure 题大量靠 LLM 看图。但 v19 system prompt 说"PRIMARY structured source is MinerU"，**模型变得更"先查 markdown"**，错过了关键图。

**修复方案**：把 Figure / Chart / 视觉计数题保留为 vision-first，只在题问里含数字/表 token 时切 MinerU 优先。

#### 3.2.3 Brochure/Guidebook/Academic −6 to −8pt：reading order 把信息打散了

这些文档常有 sidebar / callout box / 标注图，PyMuPDF 的"按坐标看一段"恰好保留了空间上下文，MinerU 按 reading order 重排后**callout 跟正文分开**了，反而让 LLM 找不到 "页 X 的图旁边写的那句话"。

**修复方案**：page text.md 同时保留 MinerU reading-order + PyMuPDF positional 两份。或者放弃 reading-order 重写，只用 MinerU 提供 tables/figures bbox 增强。

## 4. 下一步

1. **Prompt 改回更平衡**：reset v19 的 system prompt 中关于"PRIMARY"措辞，改为"MinerU is one parallel source for tables/numbers; use READ_VISUAL for figures/counting"
2. **Stage-A/B 选择性 MinerU**：question intent 包含 "table"/"%"/"$"/"list" 才推 MinerU；含"figure"/"chart"/"how many"等推 vision-first
3. **保留 PyMuPDF text.md**：mineru_workspace.py 应**新增** pages/p/text_mineru.md，**不覆盖** text.md。让 agent 在 prompt 里被告知有两份。

预期 v20 修了上面三点后 acc 应该到 73-75%。

## 5. 服务器状态

- v15 workspaces: `runs/mmlong_v15_workspace/workspaces/` (132 docs, 全留)
- v19 workspaces: `runs/mmlong_v19_workspace/workspaces/` (99 docs, 200 题专用)
- v15 200q preds: `runs/mmlong_opus48_200/predictions.jsonl` + `/tmp/docshell_r2_200_eval/scored.json`
- v19 200q preds: `runs/mmlong_opus48_v19/predictions.jsonl` + `/tmp/docshell_r2_v19_eval/scored.json`
- MinerU raw: `/workspace/ydy/MMLongBench-Doc/mineru_raw/` (104 docs)
- MinerU 模型: `/workspace/ydy/models/mineru_models/` (12G)
- magic-pdf config: `/root/magic-pdf.json`
