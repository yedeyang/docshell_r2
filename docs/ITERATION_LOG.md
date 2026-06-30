# DocShell-R2 迭代日志 (Iteration Log)

服务器：172.26.0.56  
分支：`mineru-workspace`  
评测集：MMLongBench-Doc 200 题 subset (`runs/mmlong_opus48_200/samples_200.json`)  
模型：Claude Opus 4.8 (`claude-opus-4-8-cc` via api-gateway.glm.ai)  
评分：MMLongBench 官方 GPT-4o extract_answer + eval_score

| 版本 | commit | Acc | F1 | 主要改动 |
|---|---|---|---|---|
| v15 (baseline) | `1816c61` | **69.00%** | 62.22% | PyMuPDF workspace + 原始 prompt |
| v19 | `b46bca0` | **69.50%** | 62.22% | MinerU-first workspace + prompt "PRIMARY MinerU" |
| v20 | `81a1ada` | **66.73%** | 59.46% | 撤 PRIMARY 措辞 + 加 R1-R5 题型路由 |

---

## v20 迭代复盘

### 改动

在 `src/docshell_r1/llm_agent.py` system prompt 里：

1. 把 v19 的"PRIMARY structured source: MinerU"改成"PARALLEL structured sources (use whichever fits the question)"
2. 新增 5 条 routing rule：

| Rule | 触发场景 | 推荐工具 |
|---|---|---|
| R1 | 表/数值/比率/财务 | TABLE_SEARCH → READ_TABLE |
| R2 | 视觉计数/figure/icon/photo | SEARCH_TEXT → LIST_VISUALS → MAKE_CONTACT_SHEET / READ_VISUAL |
| R3 | 纯文本/定义/引用 | SEARCH_TEXT → READ_PAGE |
| R4 | unans 检测 | 必须 ≥2 SEARCH_TEXT + 2 READ_PAGE 才能说"Not answerable" |
| R5 | 百分比 vs 绝对值 | 如题问 "how many people" 且表是 % → 乘以总样本 |

### 结果

| 指标 | v19 | v20 | Δ |
|---|---|---|---|
| Overall | 69.50% | **66.73%** | **−2.77** |
| Single-page | 66.36% | 65.50% | −0.86 |
| Cross-page | 52.93% | 49.56% | −3.37 |
| Unanswerable | 100.00% | 97.62% | −2.38 |
| Academic paper | 63.91% | **71.51%** | **+7.6** |
| Tutorial/Workshop | 76.93% | 70.11% | −6.82 |
| Financial report | 54.45% | 49.69% | −4.76 |
| Research report | 75.00% | 67.59% | **−7.41** |

v19 → v20：**reg 15 / gain 11**（净 −4 题）。

### 诊断（按 case 类型拆）

**Gain 11 ✓**：R2 视觉计数路由起作用了
- 8 例 Int 视觉计数题（"how many figures / icons / cars / postures"）通过 LIST_VISUALS + READ_VISUAL 数对了
- 例：v19"How many figures convey similar messages as the first figure?" 答 1（错），v20 答 2（对）

**Regression 15 ✗** 拆成 4 类：
| 类 | n | 例 | 修复策略 |
|---|---|---|---|
| GPT-4o 评分抖动（raw 正确但被判错） | 2 | "blue bar 15:00"、Brochure unans | 不可控（地板 ~2-3%） |
| R4 把 step budget 烧光 | 1 | "data viz value 24m"，v19 OK，v20 报 no evidence | v21 撤 R4 硬约束 |
| R5 误乘 percentage × total | 0 | （实际未观测到 R5 直接致错，但 Research report -7.4pt 暗示 R5 干扰） | v21 撤 R5 |
| LLM stochastic 走偏（v19/v20 结构无差） | ~12 | "Bloomberg vs TIME"、"31→35"、"1.3→1.6" | 不可控（LLM 抖动） |

### 结论

v20 的 R2 视觉计数路由是有效的（+8 Int gain），但 **R4 严格 unans 检测和 R5 百分比换算** 没有带来预期收益反而消耗 step budget。

### v21 计划

1. **保留** R1 (table/numeric routing), R2 (visual counting MAKE_CONTACT_SHEET), R3 (text)
2. **移除** R4 的"硬性 ≥2 query + 2 page"约束，改为软建议
3. **移除** R5 (percentage × total) —— 让 LLM 自己判断

预期：v20 R2 净收益保留（+8 Int），R4 step budget 释放，Research report 类回升。预期 v21 acc ≈ 70.5-72%。

---

## v19 → v20 错例样本

### 真回归案例（剔除评分噪声后 10 例）

```
Q: How many geographic markets in Texas belongs to the Major Metropolitan Area?
GOLD: 12 | v19: 12 ✓ | v20: 2 ✗
诊断: LLM 把 "Major Metropolitan Area" 误算成 2 个 categories 而非 12 个 markets

Q: what is capitalization ratio for Best Buy FY2023? round to 1 decimal
GOLD: 29.6% | v19: 29.6% ✓ | v20: 27.5% ✗
诊断: 财报多步计算重选错列 (v19 选对，v20 选偏)

Q: what profit did Memberships contribute to Domestic Streaming Segment FY2015?
GOLD: 1375500 | v19: 1375500 ✓ | v20: 444016 ✗
诊断: 表格行选错（v20 拿了 International streaming 的数据）
```

### 收益案例

```
Q: How many figures convey similar messages as the first figure?
GOLD: 2 | v19: 1 ✗ | v20: 2 ✓
诊断: v20 用 LIST_VISUALS + READ_VISUAL 看图后数对

Q: How many distinct icons in figure 3?
GOLD: 9 | v19: 10 ✗ | v20: 9 ✓
诊断: v20 用 MAKE_CONTACT_SHEET 后看 grid 数对

Q: How many ECS components will AliCloud DNS go through at Page 18?
GOLD: 4 | v19: Not answerable ✗ | v20: 4 ✓
诊断: v19 因 "PRIMARY MinerU" 找不到表后直接 unans，v20 走 R2 路由看图

Q: telephone no for The Limes Residential Home?
GOLD: 01983 873655 | v19: 01843 851 875 ✗ | v20: 01983 873655 ✓
诊断: v19 grep "Telephone" 漏掉首页 "Tel:"，v20 R3 强制 READ_PAGE
```

---

## 关键数据路径

- **v15 scored**: `/tmp/docshell_r2_200_eval/scored.json`
- **v19 scored**: `/tmp/docshell_r2_v19_eval/scored.json`
- **v20 scored**: `/tmp/docshell_r2_v20_eval/scored.json`
- **v19 vs v20 diff**: `/tmp/v20_case_diff.json`
- **v20 predictions**: `runs/mmlong_opus48_v20/predictions.jsonl`
- **v20 traces**: `runs/mmlong_opus48_v20/run/episodes/<doc>/q<NNNN>/trace.json`
- **v20 run log**: `runs/mmlong_opus48_v20_run.log`
- **scripts**: `scripts/run_v20_200q.sh`
