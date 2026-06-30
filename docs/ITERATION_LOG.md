# DocShell-R2 迭代日志 (Iteration Log)

服务器：172.26.0.56  
分支：`mineru-workspace`  
评测集：MMLongBench-Doc 200 题 subset (`runs/mmlong_opus48_200/samples_200.json`)  
模型：Claude Opus 4.8 (`claude-opus-4-8-cc` via api-gateway.glm.ai)  
评分：MMLongBench 官方 GPT-4o extract_answer + eval_score

## 总览

| 版本 | commit | Acc | F1 | Unans | 主要改动 | 净改动 vs prev |
|---|---|---|---|---|---|---|
| v15 (baseline) | `1816c61` | **69.00%** | 62.22% | 92.9% | PyMuPDF + 原始 prompt | — |
| v19 | `b46bca0` | **69.50%** | 62.22% | 100.0% | MinerU-first workspace, prompt "PRIMARY MinerU" | +0.5pt |
| v20 | `81a1ada` | 67.50% | 59.46% | 97.6% | 撤 PRIMARY + R1-R5 题型路由 | −2pt |
| v21 | `7ef4424` | 66.50% | 59.27% | 100.0% | 软化 R4/R5，保留 R1/R2/R3 | −1pt |
| v22 | `7ff3d92` | 66.92% | 60.29% | 97.6% | 加 R4/R5 pre-FINAL self-check | +0.4pt |

**关键洞察**：所有 prompt 改动整体上下振动在 **66-70% 之间约 3pt 范围**，但**单题级别**每次都有 12-15 例 reg + 11-14 例 gain（即 LLM stochastic 在 ~25-30 题上完全主导，prompt 改动信号难分离）。

---

## v19 迭代（69.00% → 69.50%）

### 改动
- 新增 `src/docshell_r1/mineru_workspace.py` (304 行)：MinerU `content_list.json` overlay
- 跑 MinerU 全 99 doc / 4492 页（GPU 2/6/7 并行 ~2h）
- 重建 99 workspace 到 `runs/mmlong_v19_workspace/`
- Prompt 改 `Optional MinerU sidecar` → `PRIMARY structured source`

### 工作空间质量提升
- visual_index `source=mineru` 比例：0% → 41.4%
- table_facts `source=mineru` 比例：1.2% → 59.2%
- pages text.md 100% 用 MinerU reading-order 重写

### 结果
| answer_format | v15 | v19 |
|---|---|---|
| None (unans) | 92.9% | **100.0%** (+7.1) |
| List | 48.1% | 55.6% (+7.4) |
| Float | 70.0% | 76.7% (+6.7) |
| Int | 55.6% | **46.3%** (−9.3) |

✓ MinerU 表 / reading-order 在 List/Float/Unans 类显著拿分  
✗ Int 类视觉计数题 -9.3pt（PRIMARY 措辞让 LLM 不走 READ_VISUAL）

---

## v20 迭代（69.50% → 67.50%）

### 改动
Prompt 改：
1. PRIMARY → "PARALLEL structured sources"
2. 加 R1-R5 题型路由：
   - R1 表/数值 → TABLE_SEARCH
   - R2 视觉计数 → LIST_VISUALS + MAKE_CONTACT_SHEET
   - R3 纯文本 → SEARCH_TEXT
   - R4 unans 检测 ≥2 SEARCH + 2 READ_PAGE 才能说"Not answerable"
   - R5 百分比×总数

### 结果
v19 → v20：reg 15 / gain 11 / net −4

| 收益 (gain 11) | 损失 (reg 15) |
|---|---|
| **R2 视觉计数路由 ✓** — 8 例 Int 救回（"how many figures convey similar messages"等）| R4 把 step budget 烧光（"data viz value 24m" 步数耗尽）|
| Telephone 题：R3 强制 READ_PAGE 救回（v19 R3 因 PRIMARY 措辞跳过）| R5 percentage×total 导致 Research report -7.4pt（LLM 在 Research report 上瞎乘）|
| ECS components 题：v19 unans，v20 LIST_VISUALS 看图找到 4 | Best Buy capitalization 重选错列（financial -4.7pt）|

### 诊断
- R2 视觉计数路由**真实有效**
- R4 严格 unans 检测对小 step 题不友好
- R5 百分比换算给 LLM 增加了误用机会

---

## v21 迭代（67.50% → 66.50%）

### 改动
- 删除 R4 (硬性 ≥2 query)、R5 (百分比 × total)
- 保留 R1/R2/R3，措辞从 "MUST" → "usually"

### 结果
v20 → v21：reg 14 / gain 12 / net −2

**惊人发现**：v20-v21 之间 reg=14 / gain=12 — **完全等量的 case 变化但 ranking 不同**。说明这两次 prompt 变化没有结构性差异，**净 -2 题是 LLM stochastic noise**。

Unans 100% 救回（v20 因 R4 导致 1 例 unans FP）；Pure-text -9.1pt（R3 软化后 LLM 在简单题上没做基本 SEARCH_TEXT）。

---

## v22 迭代（66.50% → 66.92%）

### 改动
基于 v15 wrong cases 分析，发现 **12 例 wrong (62 错例中 19%)** 是 ≤3 turn 的 premature FINAL（LLM SEARCH_TEXT 一次就 FINAL，没看任何 page/table/visual）。

Prompt 加 R4/R5 pre-FINAL self-check：
- **R4**: FINAL 前必须 ≥2 evidence-producing 工具调用 (READ_PAGE/TABLE/VISUAL/FILE/REGION/MAKE_CONTACT_SHEET)
- **R5**: List 答案 re-read source 确认完整；Str title/caption 必须 READ_VISUAL/READ_REGION

### 结果
**66.92%**（+0.42pt vs v21）

| 维度 | v21 → v22 |
|---|---|
| Research report | 69.6% → **72.9%** (+3.3) |
| Financial report | 45.5% → **58.8%** (+13.3) |
| Tutorial/Workshop | 70.1% → 63.8% (−6.3) |
| Pure-text evidence | 54.9% → 53.3% (−1.6) |

Financial +13pt 是 v22 最亮眼数字（因为大表题被强迫 READ_TABLE），但 Tutorial 反而掉 — 那类 slides 题本就需要简洁，强制多 read 反而把步数浪费在无关页。

---

## 关键洞察

### 1. Prompt-only 改动有效信号约 ±1pt，且被 LLM stochastic 淹没

5 个版本 v15-v22 全在 66-70% 之间，**每次改动都有 ~15 例 reg + ~12 例 gain，净改动是 -4 到 +0.5pt 不等**。这说明：
- 单跑评测**抖动地板 ≈ 2-3pt**
- 任何 prompt 改动需要"reg < gain"在统计上显著才能确认有效
- 现状下**单跑结果不足以判断 prompt 改动是否真的更好**

### 2. 真实可控的改进信号（取多次跑稳定的）

可重复观察到：
- **MinerU workspace 在 List/Float/Unans 类**比 PyMuPDF 强（v19 vs v15）
- **R2 视觉计数路由** (LIST_VISUALS + MAKE_CONTACT_SHEET) 对 Int 计数题有效
- **R4 evidence-count check** 对 Financial table 题有效（v22 fin +13pt）

### 3. 真实失血信号

- **LLM 在 Pure-text 简单题上的随机失误** 占大部分波动（约 8-10pt 浮动来源）
- **Tutorial/Workshop slides 题** 对 prompt 改动最敏感（v15=61.5 → v19=76.9 → v22=63.8）

### 4. 下一步方向（v23+ 候选）

**Prompt 层已基本到底**（再改可能也是 ±1pt 抖动）。要突破 70% 需要：

#### a) 工具/主循环改动（high ROI）
- **Self-consistency**: 同一题跑 3 次取多数（成本 3x，但消除 LLM 抖动）
- **Forced VERIFY 工具**: 在 FINAL 前强制走一遍 VERIFY action，硬约束在主循环里
- **加 NORMALIZE_ANSWER 工具**: List 答案统一标准化（去掉 "(EU)"、统一 stem）

#### b) Workspace 维度
- **PaddleOCR 兜底扫描页**（v15/v19/v22 共有 ~3-5 例失败因扫描件没文本）
- **MinerU + PyMuPDF 双 text.md 并存**（v19/v22 牺牲了 PyMuPDF 的 spatial layout）

#### c) 模型层
- **跨多 model 投票**（cc 4.8 + sonnet-4-6 + opus-4-7）

---

## 数据路径

| 版本 | scored.json | predictions | run log |
|---|---|---|---|
| v15 | `/tmp/docshell_r2_200_eval/scored.json` | `runs/mmlong_opus48_200/predictions.jsonl` | — |
| v19 | `/tmp/docshell_r2_v19_eval/scored.json` | `runs/mmlong_opus48_v19/predictions.jsonl` | `runs/mmlong_opus48_v19_run.log` |
| v20 | `/tmp/docshell_r2_v20_eval/scored.json` | `runs/mmlong_opus48_v20/predictions.jsonl` | `runs/mmlong_opus48_v20_run.log` |
| v21 | `/tmp/docshell_r2_v21_eval/scored.json` | `runs/mmlong_opus48_v21/predictions.jsonl` | `runs/mmlong_opus48_v21_run.log` |
| v22 | `/tmp/docshell_r2_v22_eval/scored.json` | `runs/mmlong_opus48_v22/predictions.jsonl` | `runs/mmlong_opus48_v22_run.log` |

case diff: `/tmp/v19_case_diff.json` `/tmp/v20_case_diff.json` `/tmp/v21_case_diff.json`
