# Table Low-Score Analysis

This note records the concrete failure modes observed in `runs/prc_bench_v15_docshell_tables_200` before the table-retrieval patch.

## Cases inspected

- `IEduRUO55F q010`: the agent spent 61 turns searching `Human (Tuned)`, `Humanoid`, `standard deviation`, and many guessed numeric values, then finalized with raw page text beginning `Published as a conference paper at ICLR 2024 Figure 4...`. The issue is final-answer quality control, not just retrieval.
- `IEduRUO55F q021`: similar 61-turn search loop over environment counts and hyperparameter terms, ending with the same raw page/figure text. The exact `2048` gold value is not visible in the current MinerU/PDF text, so the system should avoid raw dumps and mark the evidence gap.
- `Rc7dAwVL3v q010`: the agent read diffusion-step evidence and found WER/SMOS globally, but did not systematically read both Table 12 and Table 2 as a table set. It answered "not reported under different diffusion steps" instead of synthesizing the latency table with main WER/SMOS metrics.
- `Rc7dAwVL3v q008`: the current PDF/MinerU text exposes prompt lengths `3s/5s/10s`; the gold answer expects `1.0s`, which appears absent from the available source. The system should distinguish source-missing cases from grounded negatives.
- `FdVXgSJhvz q008/q009`: the agent anchored on limitations and "no adversarial robustness" after exact terms like `30B`, `A6000`, and `llm-rule` were absent. These look like author-response/rebuttal facts missing from the current source.
- `Q1u25ahSuy q013`: the agent read method and speed evidence, but did not search implementation terms like `warp`, `load`, `memory access`, and `sparse overhead`, so the latency mechanism answer stayed too generic.

## Implemented safeguards

- Added table-first tools: `LIST_TABLES`, `TABLE_SEARCH`, and `READ_TABLE`.
- Added MinerU table `## Flattened Rows`, turning multi-row/colspan tables into key-value facts such as `Model=NaturalSpeech 2 | Diffusion Step=150 | RTF=0.366 | CMOS=0.00`.
- Expanded table queries for metrics and implementation terms: WER/SMOS/CMOS, VISQOL, diffusion steps, prompt length, hyperparameters, latency/overhead, cost/memory, and error bars.
- Added a final guard that suppresses raw page boilerplate answers.
- Added a negative-final guard for table/numeric questions: before saying information is not reported, the agent must use table search/read evidence when tables exist.

