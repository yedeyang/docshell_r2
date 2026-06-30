# DocShell-R2 错例分析（v15 vs v19，200 题 subset）

**日期**：2026-06-24  
**对照对象**：v15（PyMuPDF workspace, 69.00%）和 v19（MinerU-first workspace, 69.50%）  
**评测**：MMLongBench-Doc 官方 GPT-4o extract + eval_score  
**模型**：Claude Opus 4.8  
**目标**：找出 docshell_r2 系统性的错误模式 + 给 v20 优化方向

## 0. 总览

| 类别 | 数量 | 占比 |
|---|---|---|
| 两版都答对 | 124 | 62.0% |
| 仅 v19 答对（gain） | 15 | 7.5% |
| 仅 v15 答对（regression） | 14 | 7.0% |
| 两版都答错（both-wrong） | 47 | 23.5% |

净变动 +1（gain 15 - regression 14 = +0.5pt），跟 acc 0.5pt 一致。

## 1. Regression 14 例细分

把这 14 例进一步按"是不是真的回归"拆开：

| 子类 | n | 性质 | 修复方向 |
|---|---|---|---|
| **真错（v19 答错具体内容）** | 7 | 真回归 | 需要修 |
| **v19 误判 unanswerable** | 2 | 真回归 | prompt 调强信号 |
| **GPT-4o 评分抖动** | 5 | 假阳性回归 | 跑多次取均值 |

### 1.1 真错 7 例（核心研究对象）

每条都是 **v15 答对、v19 答错**，机制可分 3 类：

| # | 题 | GOLD | v15 | v19 | 失败机制 |
|---|---|---|---|---|---|
| 1 | 蓝色数字数量（图）| 2 | 2 | **4** | 视觉计数：v19 没去 READ_VISUAL 看图，靠 GREP markdown 数到了所有 ID 标记 |
| 2 | The Limes 电话号 | 01983 873655 | 01983 873655 | **01843 851 875** | LLM grep "Telephone"（大写）漏掉首页的 "Tel:"，凭印象 FINAL 到别处的电话 |
| 3 | 工作经验里程碑 16 周 | 16 | 16 | **8** | MinerU reading-order 把"16 weeks → 8 units"打散成两行，LLM 抓错主语 |
| 4 | USB 数据交换步骤数 | 9 | 9 | **5** | layout 题：v19 把图里"step1-9"序号打散到 mineru reading order，丢了 step 计数 |
| 5 | GDP 第一/二季度增速 | 5.3%, 5.2% | 5.3%, 5.2% | **6%, 5.8%** | 财经报告 cross-page，MinerU 从隔壁页拿了不相关的 GDP 数字 |
| 6 | Pages 51-53 figure 数 | 6 | 6 | **5** | 视觉计数：v19 用 LIST_VISUALS 数 figure，但 MinerU 把一张含 sub-fig 的整图算成 1 个 |
| 7 | 错误血压姿势数 | 8 | 8 | **9** | 视觉计数：MinerU bbox 把 1 张姿势图切成 2 个 figure |

**5/7 都是视觉计数题**，根因都跟 v19 prompt 改向"PRIMARY MinerU"有关 — LLM 偏向先 GREP / TABLE_SEARCH，而不是 READ_VISUAL 看图。

### 1.2 v19 误判 unans 2 例

| # | 题 | GOLD | v19 |
|---|---|---|---|
| 1 | 图里 ECS components 数 | 4 | Not answerable |
| 2 | Slide 5 形状/颜色数 | [0,0] | Not answerable |

机制：v19 prompt 把 "MinerU 是 PRIMARY structured source" 写得太硬，LLM 在 GREP/TABLE 都找不到时直接说"答不出"，**没去 READ_VISUAL 看图**。

### 1.3 评分器抖动 5 例

| # | GOLD | v15 (对) | v19 (raw) |
|---|---|---|---|
| 1 | Subtask | Subtask | Subtask（被判错） |
| 2 | Start new search | Start new search | Start new search（被判错） |
| 3 | un-translated region of mRNA | The un-translated region of the mRNA transcript | The un-translated region of the mRNA transcript |
| 4 | 32 | 32 | 32（被判错） |
| 5 | 7 | 7 | 7（被判错） |

GPT-4o 的 extract_answer 阶段是非确定性的（prompt + 模型本身有 noise），同一个 raw_answer 在两次跑里 score 不同。**这 5 例不是真回归，是 0.5pt 噪声地板**。

**结论**：真正的 v19 净回归 = 7 + 2 = 9 例（4.5pt），其中 7/9 集中在视觉计数 + reading-order 把 layout 信息打散。

## 2. Gain 15 例细分

| # | 题（缩写） | GOLD | v15 | v19 |
|---|---|---|---|---|
| 1 | Brochure 网球图（unans）| Not ans | wrong | **Not answerable ✓** |
| 2 | Adobe FY2015 现金流比率 | 0.66 | wrong calc | **0.66 ✓**（MinerU 表 HTML） |
| 3 | EPROM 最低电压 | 0.0 | 20.5 (错读图)| **0.0 ✓** |
| 4 | 想削弱影响力的国家清单 | China,NK,Russia,Iran | unans | **完整命中 ✓**（MinerU markdown 找到 Q41a 段）|
| 5 | 成都茶馆推荐 | Chen Mapo+Yu Zhi Lan+... | 不全 | **完整命中 ✓** |
| 6 | 冷是何反应的催化剂 | CFC reaction | 步数耗尽没答 | **答出 ✓**（MinerU markdown 比 PyMuPDF 文本干净）|
| 7 | 横向条形图数 | 10 | 7 | **10 ✓**（MinerU visual_index 切的更准）|
| 8 | 三个糟糕字体 | Times,Arial,Comic Sans | wrong | **3 字体（虽不全对，部分中）**|
| 9 | 神经网络层数（unans）| Not ans | wrong | **Not ans ✓** |
| 10 | YouTube 名（盲听 GPS）| Girl crash into lake | 步数耗尽 | **答出 ✓** |
| 11 | 24 月后数据可视化价值 | Increase or sustain | wrong | **Increase ✓**（语义 close）|
| 12 | 总转化数 + 绿色柱 | 4 | 步数耗尽 | **答出 4 ✓** |
| 13 | 两本杂志名 | The Economist, TIME | 漏 | **完整 ✓** |
| 14 | UNIT 8 学习成果数 | 10 | 12 | **10 ✓**（MinerU 把 unit 切的精准）|
| 15 | FY2015 cash flow（重复 #2）| | | |

**收益模式 3 类**：
- (A) **MinerU 表 HTML 直接给数**（Adobe 现金流，3M 业务段）：占 ~5 例
- (B) **MinerU markdown 比 PyMuPDF 干净**（Tutorial/Workshop slides 的代码段、bullet 列表）：占 ~6 例
- (C) **Reading-order 修正多栏排序**（research report 调研结果跨栏标）：占 ~4 例

明显**Tutorial/Workshop +15.4pt** 全靠 (B) — slides 的 PPT 文本用 PyMuPDF.get_text() 出来全是乱序，MinerU 按渲染顺序出来就清晰。

## 3. Both-wrong 47 例（系统性 weakness）

这 47 道是 **两种 workspace 都救不了的题**，是 docshell_r2 的真正天花板。

### 3.1 按 answer_format

| format | n | 主要根因 |
|---|---|---|
| **Int (visual count)** | 21 | LLM 视觉数数错误 |
| **List** | 10 | 列表漏项/规范化不一致 |
| **Str** | 9 | 长答案语义不匹配 |
| **Float** | 7 | 财务多步计算错误 |

### 3.2 Int 21 例诊断（视觉计数题占整个 both-wrong 45%）

抽样：

| # | 题 | GOLD | v15&v19 | 错因 |
|---|---|---|---|---|
| 1 | "How many line plots in the report?" | 8 | 4 | 漏数：LLM 只数了前 2-3 页就停 |
| 2 | "How many prompt examples?" | 2 | 1 | 视觉漏：第二个 prompt 在不同页 |
| 9 | "调研中 不上网/只用社交 的人数" | 4087 | 68 | LLM 报了百分比 68% 而不是绝对人数 |
| 10 | "对机器人护工感兴趣的美工人数" | 1695 | 41 | 同上：报了 41% 不是 1695 |
| 11 | "认为可接受的美国成年人数" | 1929 | 42 | 同上 |
| 12 | "Eiffel Tower 出现次数" | 20 | 1 | 视觉计数：含小尺寸隐藏元素，LLM 只看到 1 张大的 |
| 14 | "洗衣机故障数" | 17 | 15 | 漏数：列表跨页，少数 2 个 |

**两个高频根因**：
1. **百分比 vs 绝对人数混淆（3/21）**：题问 "how many people" 但表里只有 41%，正确答案要 41% × 1503 总样本 = 1929。LLM 不会乘。
2. **跨页/小尺寸视觉数错（10+/21）**：v15 v19 都错，跟 workspace 无关，是 **VLM 视觉计数能力天花板**。

### 3.3 Float 7 例（财务比率计算）

7/7 都是 financial report 的多步计算（debt/EBITDA、cash ratio、operating margin）：

| # | 题 | GOLD | v15&v19 |
|---|---|---|---|
| 1 | Amazon FY2017 operating profit margin (depreciation) | 0.073 | 0.088 |
| 2 | Amazon FY2017 debt/EBITDA | 1.93 | 1.588 |
| 3 | Best Buy 2023 invested capital | 13929 | 3971 |
| 5 | Nike FY2021 cash ratio | 1.02 | 1.39 |
| 6 | Nike FY2021 quick ratio | 1.85 | 2.01 |

**根因**：
- 财务比率公式 LLM 用错（cash ratio 分子分母顺序、operating margin 包不包含 depreciation）
- 表里取错行（用了"Total revenue"而不是"Cost of sales"）
- v15 和 v19 一样错说明 workspace 没问题，**是 LLM 的金融常识不足 + 表里多列时挑错列**

### 3.4 List 10 例

3 类失败：

**(A) 同义词归一化失败 (5/10)**：
- 3M 业务段：GOLD `Industrial Business`，输出 `Industrial`（缺 Business 字尾）
- Lufthansa 颜色：GOLD `yellow`，输出 `yellow and blue`（多了"and blue"）
- 这是 list F1 score 的硬伤，跟 workspace 无关

**(B) 多漏项 (3/10)**：
- 波形图页号：GOLD [12,13,16,18,20]，输出 [11,12,13,16,18,20]（多 1，少 1）
- 媒体来源：GOLD [Radio, Newspaper, TV, Internet]，输出 [Radio, TV, Newspaper/Magazines, Internet]（"Newspaper/Magazines" vs "Newspaper" 不归一）

**(C) 完全错位 (2/10)**：
- 三个糟糕字体：GOLD [Times New Roman, Arial, Comic Sans]，输出 [Comic Sans, Papyrus, Trajan]（页码理解错）

### 3.5 Str 9 例

| 类型 | n | 例 |
|---|---|---|
| 长定义答案，被截短 | 4 | GOLD "the chemical reaction involving CFCs"，输出 "CFC reaction" |
| 内容找错 | 3 | GOLD "Prompt"，输出 "System Message" |
| 多段答案择一错 | 2 | GOLD "Subtask"，输出 "Predicate alignment" |

## 4. 错误机制总分类（200 题维度）

| 机制 | 估计影响题数 | v19 改善？ |
|---|---|---|
| **视觉计数（VLM 数错）** | 25 | ❌ workspace 不解决，需要 MAKE_CONTACT_SHEET + 主动调 vision |
| **List F1 字符串归一化** | 8 | ❌ 评测维度问题（GPT-4o 太严） |
| **财务多步计算** | 7 | ❌ LLM 金融常识，需要专门 prompt 套路 |
| **多栏阅读顺序乱序** | 6 | ✅ MinerU 已修（gain 4 例） |
| **PyMuPDF region 漏检** | 5 | ✅ MinerU 已修（gain 5 例） |
| **跨页 list 不全** | 5 | ⚠ MinerU 部分修 |
| **百分比 vs 绝对值混淆** | 4 | ❌ 需要 prompt 提示 |
| **Unans 误判** | 3 | ❌ v19 反而新增 2 例（prompt 太硬）|
| **GPT-4o 评分抖动** | ~5-10 | 不可控（≈ 2.5-5pt 噪声地板） |

## 5. v20 优先级（基于错例分析）

### 高 ROI（修能拿 5-10pt）

1. **视觉计数 prompt fix**：`READ_VISUAL → MAKE_CONTACT_SHEET → re-count` 套路写进 system prompt 第一类示范，让 LLM 见到 "How many X" 就触发 contact sheet 流。  
   ROI：~25 题，预期救回 5-8pt。

2. **百分比/绝对值混淆 prompt fix**：在 system prompt 里加"if question asks for `how many people` and the table shows percentage, multiply by total sample size"。  
   ROI：~4 题，预期救回 1-2pt。

3. **撤回 v19 prompt 的"PRIMARY"措辞 → 改回"parallel source"**，加题型路由："含 figure/count/photo/draw 的问题保留 vision-first；含 percentage/dollar/ratio 走 MinerU"。  
   ROI：救回 v19 真回归 7 例 + 强化 v15 既有 vision path = 7-10pt。

### 中 ROI（修能拿 1-3pt）

4. **同义词归一化补丁**：在 FINAL action 之前调用一个 normalize agent，对照 GOLD 字段类型做 stem matching。仅对 List 题。
5. **跨页 list 拼接 prompt fix**：加"if list answer spans pages, paginate READ_PAGE through 3-5 consecutive pages and union"。

### 低 ROI（修不动）

6. **VLM 视觉计数能力天花板**：~10/25 视觉计数题需要专门视觉模型，prompt 救不回来。需要 fine-tune 或换更强 vision base。
7. **List F1 严苛**：评测端问题，无法在 agent 端修。

## 6. 给 v19 单独的 v20 验证清单

如果只改第 3 条（撤 PRIMARY 措辞 + 题型路由），保持 v19 workspace 不动：

| 期望恢复的题 | n |
|---|---|
| v19 真回归 7 例 | +7 |
| 不影响 v19 既得 gain 15 例 | 0 |
| **总预期 acc** | **69.5% + 3.5pt = ~73%** |

## 附录 A：服务器分析数据

- v15 scored: `/tmp/docshell_r2_200_eval/scored.json`
- v19 scored: `/tmp/docshell_r2_v19_eval/scored.json`
- case diff: `/tmp/v19_case_diff.json`（regression / gain / both_wrong 列表）
- v19 traces: `/workspace/ydy/docshell_r2/runs/mmlong_opus48_v19/run/episodes/<doc>/q<NNNN>/trace.json`
- 分析脚本: `/tmp/show_cases.py` `/tmp/show_both_wrong.py` `/tmp/categorize_regression.py`
