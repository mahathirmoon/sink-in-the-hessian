# Paper to code

For every table, figure and headline number of the paper, this file names the script that computes it, the output file
that holds it, the raw results it reads, and the GPU script that produced those raw results.

**How to read the tables**
- Script and output paths are relative to `experiments_and_analysis/`: `analyze_x6.py` means
  `experiments_and_analysis/analyze_x6.py`. Figures are in `experiments_and_analysis/paper_figures/` and the two
  generated appendix tables in `experiments_and_analysis/paper_tables/`.
- GPU scripts (last column) are relative to `gpu_code/`. `final/<kernel>/run.py` is the exact script of one main-grid
  GPU job; "main-grid kernels" means the `final/fin-r*` and `final/fin-s*` jobs.
- E01-E33 name the raw-results folders. [`experiments_and_analysis/README.md`](experiments_and_analysis/README.md)
  lists every folder with its full name, its content and the script that produced it.
- "`.txt` line N" is a line of the saved output file of the script in the same row. `python reproduce.py` rewrites every
  output and checks it against the saved copy, so these line numbers stay valid.
- The paper says "case" where the output files say "cell" (one model under one quantizer setting). Omit / keep / delete
  are `mid` / `bos` / `bos-1` in the files; the root [`README.md`](README.md) lists all variant keys.
- Numbering follows the paper: Tables 1-15, Figures 1-5, Appendices A-E.

## 1. Abstract and Introduction

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Intro (finding 1), RQ1 and Table 7: a random row of the same norm recovers little (at most 15%) | random row vs sink row | `analyze_x6.py` (Llama-3.2-1B); 3B and Qwen3-1.7B: see Table 2a row | `x6_analysis.json` key `recovered_share` (`midR` = -0.137) | Mechanism runs (E12, E12a) | `make_x6.py`, `make_rev.py` |
| Abstract and Intro: Llama-3.2-1B standard perplexity 4135 (keep) vs 14.4 (omit); deployment-matched 10.6 vs 11.7; mean damage 10.8 vs 20.9 | the "puzzle" | `analysis_evaluation_protocol_ranking.py`; also `recheck_independent.py` | `analysis_evaluation_protocol_ranking.txt` line 39; `recheck_independent.txt` lines 6, 129-130 | Main grid E01a (`results_Llama-3.2-1B-A.json`) | `final/fin-r1-small` |
| Abstract and RQ2: in 13 Llama base cells the standard protocol never picks the best calibration, the deployment-matched one always does | RQ2 headline | `analysis_evaluation_protocol_ranking.py` | `.txt` line 33 ("Llama base only cells 13 / standard right 0 / start right 13"); `recheck_independent.txt` lines 112-117 | E13, E13a, E05-06, E08, main grid, E23, E24 | see those folders |
| Abstract: Tamil, Bangla, Telugu lose most | per-language benefit | `analysis_start_token_effect_by_script.py` | `analysis_start_token_effect_by_script.txt` section Q4 | Main grid (E01, E02) | main-grid kernels (`final/fin-*`) |
| Intro list item 3: "about twice the mean for Tamil, Bangla and Telugu" | ratios 2.37, 2.14, 2.01 | same | same, Q4 lines 64-66 | Main grid | main-grid kernels |
| Figure 1 (`fig_glance`) | (a) schematic of GPTQ's Hessian under omit / keep / delete; (b) extra FLORES damage of the calibration each protocol picks in the 13 Llama base cases (standard: mean +11.6; deployment-matched: 0 in all 13) | `make_paper_figures.py` function `fig_glance` | `paper_figures/fig_glance.pdf`; (a) is a drawing (illustrative matrices, fixed seed); (b) reads `cost_std` and `cost_start` of the 13 Llama base cells from `analysis_evaluation_protocol_ranking.json` (mean 11.60 = `.txt` line 33) | E13, E13a, E05-06, E08, main grid, E23, E24 | see RQ2 |
| Figure 2 (`fig_hero`) (a) | schematic of omit/keep/delete | `make_paper_figures.py` function `fig_hero` | `paper_figures/fig_hero.pdf` | none (drawing) | none |
| Figure 2 (b): sink error per layer at the MLP output projection; keep mean 0.023, omit 0.039, delete 0.081 vs RTN 0.063, delete worse in all 16 layers | what GPTQ protects | `make_paper_figures.py` plots `x6.d3_start_err[...]["down"]` | `paper_figures/fig_hero.pdf`; the caption means are NOT printed by any script (see "Not computed by any script") | E12 (`results_Llama-3.2-1B-x6.json`) | `make_x6.py` |
| Figure 2 (c): per-language damage, mean of 5 native models, omit vs keep | who pays | `make_paper_figures.py` (reads raw files directly) | `paper_figures/fig_hero.pdf` | Main grid `results_<model>-A.json` of Llama-3.2-1B, Gemma-2-2B, Llama-3.2-3B, Mistral-7B, Llama-3.1-8B | main-grid kernels |
| Abstract and Intro: GPTQModel's deletion result reproduced, 12.50 vs their 12.51 | conflict reproduced under the standard protocol | `analysis_gptqmodel_conflict.py` | `analysis_gptqmodel_conflict.txt` line 5 (`GM2`, first column) | E23 (`results_Llama-3.2-1B-x10gm.json`) | `make_rev6.py` |
| Abstract, RQ1 and Table 6: keep lowers damage by 16-40% with act-order (Llama-3.2-1B and -3B) and 48-55% without | effect under four quantizer settings | `analysis_sink_benefit_vs_saturation_cost.py` | `analysis_sink_benefit_vs_saturation_cost.txt` (Table 9 values): 1B asym+act 14.77 -> 10.29, sym+act 22.67 -> 13.69; 3B asym+act 4.99 -> 4.17, sym+act 7.69 -> 5.91; without act-order 1B 20.88 -> 10.78, 28.47 -> 14.11, 3B 9.14 -> 4.63, 13.47 -> 6.05 | E13, E13a, main grid | `make_x7.py`, `make_rev.py`, main-grid kernels |
| Intro: GPTQModel 130.05 -> 12.51; llm-compressor report | toolkit reports | none (cited GitHub reports) | none | none | none |

## 2. Section 3 (theory) and Appendix A (proofs)

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Lemma 1 premise: start-token rows identical in every window (max difference 0.0) | position-0 input depends only on the first token | `analyze_x6.py`; `recheck_independent.py` | `x6_analysis.json` key `premise.bos_start_rows_max_abs_diff_any_layer` = 0.0; `recheck_independent.txt` line 89 | E12 (key `x6.d2_layer_input`); 3B and Qwen3-1.7B: E12a raw files, same key (no script prints them) | `make_x6.py`, `make_rev.py` |
| Sink row holds 99.5% of the trace (Llama-3.2-1B, layer 1, MLP output); "about 200-fold" (= 1/0.005) | size of the damping effect | `recheck_independent.py`; `analysis_cap_heldout_translation_coverage.py` | `recheck_independent.txt` line 91 (0.995); `analysis_cap_heldout_translation_coverage.txt` line 63 (0.9952) | E12; E21 | `make_x6.py`; `make_rev2.py` |
| "c kappa_q reaches order 10^5" | first-step n*kappa | `analysis_cap_heldout_translation_coverage.py` | `.txt` lines 63-66 (7.62e5, 5.21e4, 8.74e5; 291 for the instruct model) | E21 | `make_rev2.py` |
| Measured drop in sink error 2.3-2.4-fold | see Table 2a | see Table 2a | see Table 2a | E12, E12a | `make_x6.py`, `make_rev.py` |
| Appendix A numeric check: 1,050 instances vs 50-digit arithmetic, accurate to 1e-8 up to condition 1e6; 18 full GPTQ sweeps match to 3.4e-6; Tests 1-6 | Proposition 1 holds numerically | `theory_check/verify_proposition_numerically.py` | none: prints to screen only (see "Not computed by any script"). The script's loops give exactly 5x5x3x2x7 = 1,050 Test-1 instances and 3x3x2 = 18 Test-4 sweeps | none (synthetic) | none |
| Lemma, Corollary, Proposition proofs | math | none | none | none | none |

## 3. Section 4 (Setup and Statistics)

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Models, 4-bit, group 128, damping, calibration 160x512, 21-language 8 windows, FLORES 100/60 passages, Belebele 300 | setup | engine configuration | `final/final_resident.py` and `final/final_stream.py` (`CFG`: `seq_len=512, n_en=160, n_eval=100, n_eval_extra=60, n_bele=300`), `final/configs.py` | all | all |
| GPTQ matches the reference code "to within 1.2% (ratio 0.988-1.007 in 360 single-layer checks)" | engine check | none | only in Kaggle log lines "loss ratio ours/reference" (see "Not computed by any script"): 360 lines in 30 logs of valid runs (16 more in the INVALID Granite run are not counted); minimum 0.988 = Gemma-2-2B Rev8 run, layer 0 attention; maximum 1.007 = Qwen3-1.7B E13a symmetric | many folders (`*.log`) | all engines |
| GPTQModel v7.12.2 and v7.15.0; textbook implementation | other implementations | - | - | E15 (v7.12.2), E23 (v7.15.0), E24 (textbook) | `make_rev_e15.py`, `make_rev6.py` |
| Position-0 inputs identical in Llama-3.2-1B, -3B, Qwen3-1.7B | premise | see Section 2 row 1 | see Section 2 | E12, E12a | `make_x6.py`, `make_rev.py` |
| Redrawing calibration windows: SD 0.03-1.10 (English) and 0.02-0.14 (21 languages) | calibration noise | `analysis_calibration_draw_noise.py` | `analysis_calibration_draw_noise.txt` column SD (0.031 ... 1.100; 0.020 ... 0.144) | via `master_results.csv` (from `make_master_csv.py`): main grid incl. extra draws, E05-06 extra draws | main-grid kernels, `make_x_kernels.py` |
| Llama and Gemma entries 4.6-91 times sqrt(2) SD; 13 of 16 Mistral/Qwen entries below 2 (dagger) | which effects exceed noise | same | same, column "ratio" and lines 35-42 (Llama-3.2-1B 4.6 ... 90.7) | same | same |
| "105 headline numbers; all match" | independent check | `recheck_independent.py` | `recheck_independent.txt` line 140 (`SUMMARY: 105 checks, 0 FAIL`) | groups 1-4 (and E12, E13, E13a, E14, E24, E26-E28 for some checks) | see folders |

## 4. RQ1 (Section 5): the start token protects a direction

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Table 2a, Llama-3.2-1B row: 89%, 93%, -14% | recovery of sink row x0.25, x1, random row | `analyze_x6.py`; `recheck_independent.py` | `x6_analysis.json` key `recovered_share` (`midA0.25` 0.893, `midB` 0.935, `midR` -0.137); `recheck_independent.txt` lines 71-78 | E12 | `make_x6.py` |
| Table 2a, Llama-3.2-3B row (91%, 97%, 10%) and Qwen3-1.7B row (77%, 96%, 15%) | same for two more models | none (no analysis script; see "Not computed by any script") | mean D per variant is printed in the Kaggle logs (`full X6 summary` lines): 3B body 7.87, x0.25 4.91, x1 4.72, random 7.56, keep 4.63; Qwen body 18.99, x0.25 10.64, x1 8.52, random 17.39, keep 8.10 | E12a (`results_*-x6.json`, `gptq-rev-mechanism-*.log`) | `make_rev.py` |
| Table 2a, column "sink err." (2.4x, 2.4x, 2.3x) | value-projection sink error, body only / full sink row | none (see "Not computed by any script") | raw key `x6.d3_start_err[<variant>]["v"]` | E12, E12a | `make_x6.py`, `make_rev.py` |
| Table 2b: D(keep) - D(omit) for 8 models x 4 cells, with * | start token alone, language and damping fixed | `analysis_damping_controlled_start_token.py` | `analysis_damping_controlled_start_token.txt` lines 4-35 (e.g. Llama-3.2-1B -10.10, -7.21, -11.45, -8.84) | Main grid (E01, E02) | main-grid kernels |
| Table 2b, dagger marks | effect below twice the two-draw SD | `analysis_calibration_draw_noise.py` | `analysis_calibration_draw_noise.txt` column "ratio" < 2 | via `master_results.csv` | main-grid kernels |
| "Recovers 77-91% at weight 0.25; random row -14% to 15%" | summary of Table 2a | as Table 2a | as Table 2a | E12, E12a | as Table 2a |
| "Random row changes the sink error by at most 2%" | random row has no direction effect | none (see "Not computed by any script") | raw key `x6.d3_start_err`, random vs body only (1.019, 1.001, 1.007 at value projection) | E12, E12a | as Table 2a |
| 2x2 design (Llama-3.2-1B): row -6.05* and -7.72*; context +1.25* and -0.42* | Hessian row vs context | `analyze_x1x4.py`; `recheck_independent.py` | `x1x4_analysis.json` key `Llama-3.2-1B.factorial` (`row | no context` -6.049, `row | context` -7.720, `context | no row` +1.248, `context | row` -0.423, with CIs); `recheck_independent.txt` lines 66-68 | E05-06 (Llama-3.2-1B `results_Llama-3.2-1B-x1.json`) | `make_x1.py`, `make_x_kernels.py` |
| Deletion raises damage over keep in 19 of the 23 cases with a deletion run | see RQ2 deletion | `analysis_choose_sink_row_by_WikiText_perplexity.py` | `.txt` line 30 | see RQ2 | see RQ2 |
| Start token helps in all 32 cells; family ranges 2.9-11.5 (Llama), 0.8-1.9 (Gemma), 0.04-2.5 (Mistral), 0.02-0.71 (Qwen) | Table 2b summary | `analysis_damping_controlled_start_token.py` | `.txt` line 37 ("32 / 32 cells") and lines 4-35 | Main grid | main-grid kernels |
| Damping substitutes: 0.01 -> 0.1 lowers damage by 4.47 without the token, 1.57 with it | P3 | same | `.txt` line 42 | Main grid E01a | `final/fin-r1-small` |
| Start token beats omit in 17 of 20 setting cells; exceptions are small instruct models | 4 quantizer settings | `analysis_sink_benefit_vs_saturation_cost.py` (lists D of every cell) | `analysis_sink_benefit_vs_saturation_cost.txt` lines 19-119 (count keep < omit per setting; exceptions: Llama-1B-Instruct asym+act and sym, Qwen2.5-1.5B-Instruct sym+act) | E13, E13a, E14 | `make_x7.py`, `make_rev.py` |
| SparseGPT, Wanda, AWQ change damage by at most 1.87, mixed sign | scope: GPTQ only | `analyze_x2x3.py` | `x2x3_analysis.json` keys `<model>.contrasts["sgpt|awq|wanda ...: mid - bos"]` (largest: Qwen3-1.7B `wanda BAL: mid - bos` = 1.87) | E09-10 (Wanda, AWQ), E11 (SparseGPT) | `make_x2.py`, `make_x2_kernels.py`, `make_x2s.py` |
| C4 recipe on Llama-3.2-1B: damage 19.40 (omit) vs 11.90 (keep), RTN 17.90 | common recipe gives same picture | `analyze_x2x3.py` | `x2x3_analysis.json` `Llama-3.2-1B.mean_D` (`gptq|ENC4|0.01|mid|d0` 19.396, `gptq|ENC4|0.01|bos|d0` 11.896, `rtn` 17.896) | E09-10 (`results_Llama-3.2-1B-x3c4.json`), E01a (`results_Llama-3.2-1B-c4.json`) | `make_x2.py`; `final/fin-r1-small` |
| C4 recipe perplexity: standard 4748 vs 12.3, deployment-matched 10.7 vs 11.3 | same | `make_master_csv.py` | `master_results.csv` rows `Llama-3.2-1B,gptq,ENC4,...` (columns `wikitext_ppl_nostart`, `wikitext_ppl_start`: 4748.12/10.66 and 12.29/11.28) | same | same |
| Substitutes: other first tokens recover 46-78% (1B), -14 to 87% (3B), none on Gemma; 10-50% start recovers 52-90%; "three of four predictions failed" | other fixed first tokens, mixed calibration | `analysis_first_token_mixed_chat.py` | `analysis_first_token_mixed_chat.txt` lines 3-20 (E30), 36-56 (E31), P1-P4 verdicts on lines 8, 14, 20, 42, 49 | E30-31 | `make_rev8.py` |

## Tables 1, 6 and 7 (no numbers of their own)

| Paper item | What it shows | Where its content comes from |
|---|---|---|
| Table 1 (terms: start token, native, convention; omit, keep, delete; standard, deployment-matched, damage D, case) | definitions | Setup text and Section 3; no data |
| Table 7 (what was known and what we add) | novelty | each row repeats a claim made and cited in Sections 1-7 |
| Table 6 (what to do: if / do / evidence) | recommendations | each "evidence" cell points to an item already listed here: "halves damage" = Figure 3 (FLORES 20.9 -> 10.8, 9.1 -> 4.6, 9.2 -> 4.9; also Table 15 last row); "+274-323 without it" = Appendix C paragraph "Each model under its own default" (+298.13, +273.71, +323.18; English, d = 0.01); "delete: poor with act-order" = Table 9 (Llama-3.2-1B 35.52 vs omit 14.77 and 61.96 vs 22.67; Llama-3.2-3B 10.51 vs 4.99 and 13.63 vs 7.69); chat template = Table 14; 13/13 and 0/13 = Table 3 |

## 5. RQ2 (Section 6): evaluation should match deployment

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Figure 3 (`fig_verdict`): standard WikiText-2, deployed WikiText-2, FLORES mean, Bangla, omit vs keep, 3 Llama models; keep values 4135, 3965, 9481; unquantized 9.8, 7.8, 6.2 | four measures disagree | `make_paper_figures.py` function `fig_verdict` (reads raw files directly) | `paper_figures/fig_verdict.pdf`; same numbers in `analysis_evaluation_protocol_ranking.txt` lines 39, 43, 45 and `master_results.csv` (`D_bn`: 55.07 -> 27.38 for 1B, "keep halves") | Main grid `results_Llama-3.2-1B-A.json`, `results_Llama-3.2-3B-A.json`, `results_Llama-3.1-8B-A.json` | `final/fin-r1-small`, `fin-r4-llama3b`, `fin-s1-llama8b-en` |
| Abstract, Introduction, RQ2 and Table 3 row "Llama base": 29 cases from 10 models; 13 Llama base cases (8 from Llama-3.2-1B, 4 from Llama-3.2-3B, 1 from Llama-3.1-8B): deployment-matched right in 13, standard in 0; extra damage 11.60 (Bangla 27.26). The older count over all 15 native base cases (Gemma and Mistral included: 15, 0, 10.23 (24.14)) is in line 32 and is no longer used in the paper | RQ2 headline | `analysis_evaluation_protocol_ranking.py`; `recheck_independent.py` | `analysis_evaluation_protocol_ranking.txt` line 33 (Llama base) and line 32 (native base); `recheck_independent.txt` lines 100-105 (native base count) | E13, E13a, E14, E05-06, E08, main grid (E01, E02), E23, E24 | `make_x7.py`, `make_rev.py`, `make_x1.py`, `make_midb.py`, `make_midb8.py`, main-grid kernels, `make_rev6.py` |
| All 29 cells: deployment-matched right in 28 (miss = 0.02), standard in 8 | all cells | same | `.txt` line 36 and line 26 (Qwen3-4B, +0.02); `recheck_independent.txt` lines 94-99 | same | same |
| Mistral: deployment-matched prefers keep by only 0.01 | small differences | same | `.txt` line 67 ("start-ppl gap 0.01") | E02d | `final/fin-s4-mistral-en` |
| Table 3 (per model: cases, std right, depl right, extra damage (Bangla)); rows Llama base (13, 0, 13, 11.60 (27.3)) and, under "Not counted in the headline", Gemma, Mistral, Llama-1B-Inst., Qwen | RQ2 per model | same | `.txt` lines 48-58 (cell counts); costs: lines 33-36 for Llama-1B-Inst (4.18, 8.67), Qwen (0.27, 0.42), All (5.96, 13.83); single-cell models lines 20, 24, 25; Llama base row: line 33; Llama-3.2-1B (15.61 (37.7)) and Llama-3.2-3B (5.43 (11.1)) are the means of the per-cell lines 2-5, 27-30 and 6-8, 23 (no line prints them; checked by hand) | same | same |
| Table 3, Gemma "not significant" and Mistral dagger | noise marks | `analysis_choose_sink_row_by_WikiText_perplexity.py`; `analysis_calibration_draw_noise.py` | `analysis_choose_sink_row_by_WikiText_perplexity.txt` line 4 (Gemma +0.14 [-0.00, +0.28], no *); `analysis_calibration_draw_noise.txt` line 14 (Mistral ratio 1.7) | E05-06 Gemma; main grid | `make_x_kernels.py`; main-grid kernels |
| GPTQModel issue numbers 53.85 vs 18.39 | toolkit motivation | none (cited report) | none | none | none |
| Table 4 (toolkit conflict, base Llama-3.2-1B): all WikiText and FLORES values; unquantized 9.29 / 9.36 | conflict reproduced | `analysis_gptqmodel_conflict.py` | `analysis_gptqmodel_conflict.txt` lines 2-11 (GPTQModel rows GM1-GM8), 22-31 (textbook T1-T3); `recheck_independent.txt` lines 120-128 (T1-T3) | E23 (`results_Llama-3.2-1B-x10gm.json`), E24 (`results_Llama-3.2-1B-x10tb.json`) | `make_rev6.py` |
| Deletion adds +28.81 [18.68, 41.79] (their rows and recipe) and +45.67 [34.84, 58.98] (textbook); hurts non-Latin more in every setting; batch size 1 = 8 | conflict details | same | `.txt` lines 14, 19, 34 and the non-Latin/Latin columns | E23, E24 | `make_rev6.py` |
| "Why the ranking reverses": keep raises error on s' by 23% [8, 40] and 34% [11, 61]; lowers it on s; later tokens < 3%; deletion raises s' error 2.4-3.4-fold; 90-92% of extra error in layers 0, 1, 13-15; cosine >= 0.95 in layers 2-12 | sink-direction check (frozen predictions) | `analysis_sink_direction_check.py` | `analysis_sink_direction_check.txt` lines 22-30 (P1-P3, delete/omit), 33-39 (per-layer cosine and 92% / 90%) | E29 (`results_Llama-3.2-1B-x11mech.json`) | `make_rev7_mech.py` |
| Deletion raises damage over keep in all 10 native base-model cases (9 significant; Gemma's is not) and all 9 convention cases; it helps in 4, all Llama-3.2-1B-Instruct | deletion usually hurts | `analysis_choose_sink_row_by_WikiText_perplexity.py` | `.txt` lines 4-26 (Gemma +0.14 [-0.00, +0.28] is the non-significant one) and line 30 (19 / 23, significant in 18) | E13, E13a, E14, E05-06, E08 | `make_x7.py`, `make_rev.py`, `make_x1.py`, `make_midb.py`, `make_midb8.py` |
| Act-order Llama-3.2-1B: delete 13.69 -> 61.96 (symmetric + act-order) | worst deletion case | `analyze_x7.py`; `analysis_sink_benefit_vs_saturation_cost.py`; `recheck_independent.py` | `analysis_sink_benefit_vs_saturation_cost.txt` lines 26, 41; `recheck_independent.txt` lines 84-85; `x7_analysis.json` | E13 (`results_Llama-3.2-1B-x7b.json`) | `make_x7.py` |
| Deletion helps only on Llama-3.2-1B-Instruct (4 cells) | P4 | `analysis_choose_sink_row_by_WikiText_perplexity.py` | `.txt` lines 10-13 | E14 | `make_rev.py` |
| Held-out families: deletion helped in 2 of 6 cells, Granite act-order 83.62 vs 8.49 | held-out check | `analysis_cap_heldout_translation_coverage.py`; `analysis_final_heldout_cap.py` | `analysis_cap_heldout_translation_coverage.txt` lines 29-34; `analysis_final_heldout_cap.txt` line 20 | E18 | `make_rev2.py`, `make_rev4.py` |
| Chat templates: keep beats delete by 3.56* (9.44 vs 13.00); delete wins by 11.11* with start token alone; chat prefix 12.06 (Llama); Qwen 7.33 vs 7.55 | chat evaluation changes the answer | `analysis_first_token_mixed_chat.py` | `analysis_first_token_mixed_chat.txt` lines 59-77 | E32 | `make_rev8.py` |

## 6. RQ3 (Section 7): which languages lose most

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Table 5 (RTN, Omit, Keep + 21-lang for 10 models) | mean damage | `recheck_independent.py`; also `analyze_final.py`, `make_master_csv.py` | `recheck_independent.txt` lines 2-31; `final_summary.json`; `master_results.csv` | Main grid E01a-e, E02a-f, E03a-b | main-grid kernels incl. `fin-s7-llama8b-inst-nomt`, `fin-s8-*` |
| Table 5, * (omit significantly worse than RTN) and "Keep + 21-lang beats RTN in all ten" | significance | `analyze_stats.py`; `recheck_independent.py` | `stats_final.json` key `two_level.<model>["EN-mid .01 - RTN"]` and `["BAL-bos .1 - RTN"]`; `recheck_independent.txt` lines 36-47 (8 of 10 worse, 10 of 10 better) | same | same |
| Act-order beats RTN: Llama-3.2-1B 14.77 vs 17.90 | GPTQ can beat RTN with act-order | `analyze_x7.py`; `recheck_independent.py` | `recheck_independent.txt` line 86 (-3.12); `analysis_sink_benefit_vs_saturation_cost.txt` line 29 | E13 | `make_x7.py` |
| Non-Latin vs Latin extra damage: +4.11 vs +1.72 (gap 2.39, p = 0.001); Qwen +1.95 vs -1.14 (gap 3.09, p = 0.0003) | script gap | none (see "Not computed by any script") | none | Main grid | main-grid kernels |
| Native base models: mean gap +2.45; start token alone cuts the gap 84-95% (3B, 8B, Mistral), more than removes it (1B), 21% (Gemma); Qwen +3.38 -> +3.31, 21-language -1.08 | start token vs calibration language | `analysis_start_token_effect_by_script.py` | `analysis_start_token_effect_by_script.txt` section Q2, lines 42-51 | Main grid | main-grid kernels |
| Figure 4 (`fig_dissociation`) | script gap per model, three calibrations | `make_paper_figures.py` function `fig_dissociation` | `paper_figures/fig_dissociation.pdf`; data `analysis_start_token_effect_by_script.json` key `Q2` | Main grid | main-grid kernels |
| Per language: start token helps non-Latin more in 20 of 20 native cells (9 significant) | Q1 | same script | `.txt` line 36 | Main grid | main-grid kernels |
| Tamil, Bangla, Telugu, Thai 1.6-2.4x the average; English and Spanish 0.37-0.41x | per-language benefit | same | `.txt` section Q4, lines 64-84 | Main grid | main-grid kernels |
| Bangla ranks 2nd or 3rd in 4 of 5 native models | Bangla | same | `.txt` section Q3, lines 54-58 | Main grid | main-grid kernels |
| Belebele: start token alone +5.6 [3.8, 7.3] (3B), +5.1 [3.5, 6.7] (8B); Bangla +9.0 [4.0, 14.0], +7.0 [1.7, 12.7]; below / above RTN; damping alone not significant; Mistral and Qwen3-4B not significant | effect beyond perplexity | `analysis_belebele_start_token_alone.py`; `recheck_independent.py` (5.6, 5.1) | `analysis_belebele_start_token_alone.txt` lines 24-44 (3B), 68-83 (8B), 2-17 (Mistral), 46-61 (Qwen3-4B); `recheck_independent.txt` lines 137-138 | E25-E28 (new omit d=0.1 run) + main grid `-A.json` of the same model (old runs) | `make_rev6.py`; main-grid kernels |

## 7. Recommendations and Limitations

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Keep-calibrated model without the start token: +274 to +323 over omit (Llama base) | deploy with the token | `analyze_extra.py` (part A), `make_master_csv.py` | `extra_analysis.json` key `A_nostart.<model>` (`EN-bos .01`.D_nostart minus `EN-mid .01`.D_nostart); `master_results.csv` column `D_nostart` | Main grid | main-grid kernels |
| Table 6 and Recommendations: deployment-matched perplexity right in 13/13 Llama base cases, standard in 0/13 | see RQ2 | see RQ2 | see RQ2 | see RQ2 | see RQ2 |
| Held-out: "chose correctly in all three significant held-out cells" | rule on held-out models | `analysis_cap_heldout_translation_coverage.py` | `.txt` line 35 | E18 | `make_rev2.py`, `make_rev4.py` |
| Limitations: Spearman 0.07 between cosine and recovery | first-token cosine does not predict | `analysis_first_token_mixed_chat.py` | `.txt` line 20 | E30-31, E33 | `make_rev8.py` |
| Limitations: 29 cells, 13 Llama; 3 of 6 held-out cells significant; translation 30 passages | scope | see RQ2 and Appendix C | see those rows | - | - |

## 8. Appendix C (complete tables) and Figure 5

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Figure 5 (`fig_per_language`) | per-language benefit ratio, native models | `make_paper_figures.py` function `fig_per_language` | `paper_figures/fig_per_language.pdf`; data `analysis_start_token_effect_by_script.json` key `Q4` | Main grid | main-grid kernels |
| Table 8 (which model enters which analysis) | inventory | none (written by hand from the other tables) | counts agree with `analysis_evaluation_protocol_ranking.txt` lines 48-58 and `analysis_choose_sink_row_by_WikiText_perplexity.txt` | - | - |
| Table 9 (all 20 model-setting cells: Omit, Keep, Delete, Added, RTN) | 4 settings x 5 models | `analysis_sink_benefit_vs_saturation_cost.py` (all cells); `analyze_x7.py` (Llama-3.2-1B); `analyze_midb.py` (3B asymmetric delete 7.73, added 4.72); `analyze_x1x4.py` (Qwen3-1.7B asymmetric delete 11.50, added 8.52) | `analysis_sink_benefit_vs_saturation_cost.txt` lines 19-119; `x7_analysis.json`; `midb_analysis.json` `Llama-3.2-3B.mean_D`; `x1x4_analysis.json` `Qwen3-1.7B.x1`; 3B asymmetric omit/keep from main grid (`master_results.csv`, 9.14 / 4.63; the rerun 4.55 is in `analysis_sink_benefit_vs_saturation_cost.txt` line 45) | E13, E13a, E14, E08, E05-06, main grid | `make_x7.py`, `make_rev.py`, `make_midb.py`, `make_x1.py`, main-grid kernels |
| Table 10 (RQ2, all 29 cells: best, standard pick, cost (bn)) | per-cell RQ2 | `analysis_evaluation_protocol_ranking.py` | `analysis_evaluation_protocol_ranking.txt` lines 2-30 | E13, E13a, E14, E05-06, E08, main grid, E23, E24 | see RQ2 |
| Table 11 (held-out families: Keep, Delete, Capped; frozen predictions) | held-out check | `analysis_cap_heldout_translation_coverage.py` (OLMo-2-1B, rule 23/23 is in the next script); `analysis_final_heldout_cap.py` (SmolLM2, Granite, predictions (i)-(iii)); `analysis_choose_sink_row_by_WikiText_perplexity.py` (23 of 23 discovery cells) | `analysis_cap_heldout_translation_coverage.txt` lines 3-13 (cap beats deletion 10/10), 11-12 (OLMo capped), 29-35 (keep/delete, Bangla agrees 3 of 6); `analysis_final_heldout_cap.txt` lines 4-27 (incl. 1.89 [0.80, 2.85] and 10.05); `analysis_choose_sink_row_by_WikiText_perplexity.txt` line 28 | E18, E19, E20, E22 | `make_rev2.py`, `make_rev3.py`, `make_rev4.py`, `make_rev5.py` |
| Table 12 (coverage score: rho, partial rho, Bangla rank) | coverage vs damage | `analysis_cap_heldout_translation_coverage.py` | `.txt` lines 70-73 | E21 (+ E13, E13a, E14 for damage) | `make_rev2.py` |
| Table 15 (FLORES damage per language, omit/keep, 8 grid models; means = Table 2b first column) | every language | `make_table_per_language_flores.py` | `paper_tables/tab_per_language_flores.tex` | Main grid (`1_Main_Result_GPTQ_vs_RTN_10_models/*/results_<model>-A.json`, keys `gptq\|EN\|0.01\|mid\|d0` and `gptq\|EN\|0.01\|bos\|d0`) | main-grid kernels |
| Paragraph "Sink error at the MLP down projection" and value projection | sink error by variant | none (see "Not computed by any script") | raw key `x6.d3_start_err` | E12, E12a | `make_x6.py`, `make_rev.py` |
| Paragraph "Each model under its own default": Qwen -0.17, -0.08, -0.00 (d=.01), -0.08, +0.06, +0.01 (d=.1); native +298.13, +273.71, +323.18, +0.63, -2.06 | evaluation without the start token | `make_master_csv.py`; `analyze_extra.py` | values: `master_results.csv` column `D_nostart` (keep minus omit) and `extra_analysis.json` `A_nostart`; significance marks: not in any file (see "Not computed by any script") | Main grid | main-grid kernels |
| Paragraph "Script or tokenization?": tokens per byte 0.45-0.64 vs 0.21; +1.23 [0.57, 1.78]; +0.63 [0.29, 0.94]; 105 pairs; rho 0.66-0.89 | fertility vs script | `analysis_start_token_effect_by_script.py` (Q5); `analysis_cap_heldout_translation_coverage.py` (rho) | `analysis_start_token_effect_by_script.txt` lines 87-94; `analysis_cap_heldout_translation_coverage.txt` lines 70-73 | Main grid; E21 | main-grid kernels; `make_rev2.py` |
| Paragraph "Released checkpoints": 2.57 vs 4.48 (Llama-3.1-8B-Instruct), 1.54 vs 2.48 (Qwen2.5-7B-Instruct) | own recipe vs public checkpoints | `recheck_independent.py` | `.txt` lines 28, 31, 32, 33 | E03a, E03b | `final/fin-s7-llama8b-inst-nomt`, `fin-s8-qwen25-inst`, `fin-s8-qwen25-part2-nomt` |
| Paragraph "Mistral and Gemma in RQ2": Mistral 5.43 vs 5.45 (standard), 5.53 vs 5.52 (deployed), FLORES 5.63 vs 3.10; Gemma unquantized 70.0 vs 8.7 | small differences | `make_master_csv.py`; `analysis_evaluation_protocol_ranking.py` | `master_results.csv` rows `main grid,Mistral-7B,gptq,EN,0.01,mid/bos,d0`; `analysis_evaluation_protocol_ranking.txt` line 42 (Gemma base 70.0/8.7) | E02d; E01c | `final/fin-s4-mistral-en`; `fin-r3-gemma2` |
| Paragraph "A large standard-protocol value": omit on Llama-3.2-3B 137, two more draws 127 and 149, deployed 8.6 | one strange value | `make_master_csv.py` | `master_results.csv` rows `Llama-3.2-3B,gptq,EN,0.01,mid,d0/d1/d2` (137.1, 126.86, 148.83; 8.58) | E01d | `final/fin-r4-llama3b` |
| Paragraph "Textbook anchors": 10.56 vs 10.78, 13.73 vs 13.69, 67.29 vs 61.96 | textbook GPTQ reproduces our engine | `analysis_gptqmodel_conflict.py` | `.txt` lines 38-41 | E24 | `make_rev6.py` |
| Table 13 (other fixed first tokens and mixed calibration) | D, recovery, D no token, cosine | `analysis_first_token_mixed_chat.py`, then `make_table_first_token_mixed_chat.py` | `analysis_first_token_mixed_chat.json` keys `E30`, `E31` (text: `.txt` lines 3-19, 36-56); LaTeX: `paper_tables/tab_first_token_mixed_chat.tex` (written by the second script) | E30-31, E33 | `make_rev8.py` |
| Table 14 (instruct models under three evaluations) | chat template | same two scripts | `analysis_first_token_mixed_chat.json` key `E32` (text: `.txt` lines 59-74) | E32 | `make_rev8.py` |
| Paragraph "Cosine by layer": >= 0.98 from layer 2 to the last three; layer 0 0.02-0.20; layer 1 0.85-0.99 (newline, ".") and 0.35-0.59 (words); last three 0.75-0.94 | per-layer cosine | `analysis_first_token_mixed_chat.py` | `.txt` lines 21-33 | E33 (`results_x12_first_token_cosine.json`) | `make_rev8.py` |
| Paragraph "Translation test": 30 Bangla->English outputs stay in Bangla (chrF 0.2) vs 7% kept (30.8), base 0% (34.8); act-order 33% kept, 7% deleted | translation | `analysis_cap_heldout_translation_coverage.py` | `.txt` lines 38-46 | E19 (Llama-3.2-1B-Instruct) | `make_rev2.py` |
| Paragraph "Belebele on Llama-3.2-3B": 50.7, 41.0, 44.4, 42.0, 43.9% | Belebele for first-token runs | `analysis_first_token_mixed_chat.py` | `.txt` line 50 | E30-31 (Llama-3.2-3B) | `make_rev8.py` |
| Paragraph "A newline as the first token" (earlier run): 12% (Qwen3-1.7B), negative (Qwen3-0.6B), 3% (Gemma) | earlier newline result | `analyze_x1x4.py` | `x1x4_analysis.json` key `<model>.factorial["share of bos gain from a fixed newline row ..."]` (0.118, -0.854, 0.027) | E05-06 | `make_x1.py`, `make_x_kernels.py` |
| Paragraph "What did not work": Hessian-geometry predictor rho = -0.38 | failed idea | `analyze_stats.py` | `stats_final.json` key `kappa.lomo.rho` (-0.381) | group 5 folder `5_Not_in_Paper_Failed_Ideas/E04_NotInPaper_Hessian_geometry_kbar_prediction` | `g3_part.py` (kernels `final/fin-g3-riemann`, `final/fin-g3a-small`, `final/fin-g3b-large`) |
| Same paragraph: sink-activation magnitude rho = -0.07 | failed idea | `analyze_extra.py` (part B) | `extra_analysis.json` key `B_spike["EN-mid - EN-bos (.01)"].rho` (-0.071) | group 5 folder `5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike` | generator not kept in this repository |
| Same paragraph: first Granite run NaN in fp16, re-run in fp32 with logit scaling | run history | none | `7_Held-out_families_cap_and_diagnostics/E18_Held-out_WikiText_rule_Granite-3.3-2B/INVALID_first_run_missing_logits_scaling/`; reason in the docstring of `make_rev4.py` | E18 Granite | `make_rev4.py` |

## 9. Appendix D (details for Sections 5-7)

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Row weight: value-projection sink error 0.199, 0.119, 0.095 at x0.5, x2, x4 | dose response of sink error | none (see "Not computed by any script") | raw key `x6.d3_start_err` (`midA0.5`, `midA2`, `midA4`, site `v`) | E12 | `make_x6.py` |
| Row and context (2x2 design) | see RQ1 | `analyze_x1x4.py` | `x1x4_analysis.json` `Llama-3.2-1B.factorial` | E05-06 | `make_x1.py` |
| Mixed calibration: 55% and 73% (1B), 52% and 90% (3B); no-token damage 38, 40 vs 329 and 31 (1B), 100, 159 vs 358 and 84 (3B) | mixed calibration | `analysis_first_token_mixed_chat.py` | `.txt` lines 36-49 | E30-31 | `make_rev8.py` |
| Mixed vs x0.25 row (89%) | comparison with Table 2a | `analyze_x6.py` | `x6_analysis.json` `recovered_share.midA0.25` | E12 | `make_x6.py` |
| Other first tokens: cosine 0.86-0.92 (1B), higher (3B), near zero (Gemma); Spearman 0.07 over 8 pairs | first-token cosine | `analysis_first_token_mixed_chat.py` | `.txt` lines 4-20 | E30-31, E33 | `make_rev8.py` |
| Toolkit conflict: 2124.30; +12.48 [9.01, 16.83] and +8.20 [5.58, 11.53]; non-Latin +37.74 vs Latin +16.90 | more conflict details | `analysis_gptqmodel_conflict.py` | `.txt` lines 10, 14, 16-17 | E23 | `make_rev6.py` |
| Ranking reversal: error on s 0.84 and 0.74 times omit; 32 standard windows; standard 2669 vs 13.7, deployed 10.1 vs 11.7 | sink-direction check details | `analysis_sink_direction_check.py` | `.txt` lines 2, 8-9, 23, 28 | E29 | `make_rev7_mech.py` |
| Deletion: first-step n*kappa 291 vs 5.2e4-8.7e5 | P4 diagnostic | `analysis_cap_heldout_translation_coverage.py` | `.txt` lines 63-66 | E21 | `make_rev2.py` |
| Deletion: rho = 0.40 across four models | weak predictor | none found (see "Not computed by any script") | - | E21 | `make_rev2.py` |
| Deletion: 14 native cells (four instruct), deletion increases damage in 10 | deletion count | `analysis_choose_sink_row_by_WikiText_perplexity.py` | `.txt` lines 4-17 (count native rows with dFLORES > 0) | E13, E13a, E14, E05-06, E08 | see RQ2 |
| Chat template: Llama prefix = start token + 29 tokens (30 in total) | template length | `analysis_first_token_mixed_chat.py` | `.txt` line 59 ("chat prefix 30 tokens") | E32 | `make_rev8.py` |
| Script gap: 84-255% removed; mean native per-language difference -2.34; Qwen 7 of 12; relative 15 of 20 (4 significant) | script-gap details | `analysis_start_token_effect_by_script.py` | `.txt` lines 36-37, 42-46 | Main grid | main-grid kernels |
| Languages: Bangla 27.68 vs mean 10.10 (Llama-3.2-1B); Gemma Bangla 10th; ru, ja, zh below average | per-language details | same | `.txt` lines 54-55 (Q3), 78-82 (Q4) | Main grid | main-grid kernels |

## 10. Appendix E (configurations and reproducibility)

| Paper item | What it shows | Script | Output file | Raw results folder(s) | Kaggle experiment script |
|---|---|---|---|---|---|
| Resampling FLORES source passages as clusters changes 1 of 98 significance calls | robustness of CIs | `analyze_robust.py` | `robust_cluster.json` key `significance_changes` (one entry: Gemma-2-2B `bos-1 - bos`; 98 contrasts in total) | groups 1, 2, 4 | main-grid kernels, `make_x1.py`, `make_x2.py` |
| WikiText-2 windows; 7-8B models use the first 60 windows | evaluation config | engines | `final/final_resident.py`, `final/final_stream.py`; also noted in `make_master_csv.py` header | - | - |
| First-token checker ("we release a checker") | tool | `check_first_token.py` | - | - | - |

---

---

## Files the paper does not use

- `analyze_bele.py` -> `bele_ci.json` (old Belebele contrasts that mix the start token and damping; the paper uses
  `analysis_belebele_start_token_alone.py`) and `analyze_bele_lang.py` -> `bele_lang.json` (Belebele per language).
- `analyze_x5.py` and its raw folder `5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike`. One
  number reaches the paper indirectly, through `analyze_extra.py` (rho = -0.07).
- `analyze_extra.py` parts C, D and E (per-language harm, damping, English vs the rest); the paper uses parts A and B.
- `analysis_sink_benefit_vs_saturation_cost.py`: its correlations and saturation numbers; the paper takes only the
  per-cell mean damage (Table 9).
- `analysis_choose_sink_row_by_WikiText_perplexity.py` part 2 ("regret" over all formats) and
  `analysis_cap_heldout_translation_coverage.py` section 2a (three-way choice full / cap / removed).
- The magnitude-pruning and token-matched C4 (`C4S`) parts of `x2x3_analysis.json`.
- Raw folders kept for the record and ignored by every script: `1_Main_Result_GPTQ_vs_RTN_10_models/_E01_Main_grid_first_attempt_old_log_only`,
  every `*_PARTIAL_*` and `*_FAILED_*` folder, `INVALID_first_run_missing_logits_scaling` inside the E18 Granite folder,
  `duplicate_run_ACCOUNT` inside E26, and every `*smoke.json` file (in-script smoke tests).
- `E02c` and `E02f` (extra calibration draws of the 7-8B models) enter only the calibration-noise SDs of Section 4.
- `6_Mechanism_and_settings_more_models/E15_GPTQModel_toolkit_end_to_end_Llama-3.2-1B` gives no number; it is the
  source of the words "GPTQModel v7.12.2" in Setup.
- `gpu_code/early_exploration_not_in_paper/` (early analysis, plotting and generator scripts that produced no final
  result) and `gpu_code/checks_for_downloaded_runs/` (checks run on a downloaded GPU run before it was merged).

## Not computed by any script

These paper numbers are not printed by any script. Each was checked by hand against the raw files or the logs.

1. **Table 2a rows for Llama-3.2-3B and Qwen3-1.7B** (recovery 91/97/10% and 77/96/15%). No analysis script reads the
   E12a folders. The mean damage values printed in their GPU logs (`full X6 summary` lines of
   `gptq-rev-mechanism-*.log`) give exactly these percentages: 3B body only 7.87, x0.25 4.91, x1 4.72, random 7.56,
   keep 4.63; Qwen3-1.7B 18.99, 10.64, 8.52, 17.39, 8.10.
2. **Sink-error numbers from the raw key `x6.d3_start_err`**: Table 2a column "sink err." (2.4x, 2.4x, 2.3x); Figure 2
   caption (0.023 / 0.039 / 0.081 vs 0.063; "all 16 layers"); RQ1 "random row changes it by at most 2%"; Appendix C
   "Sink error at the MLP down projection"; Appendix D "Row weight" (0.199, 0.119, 0.095). `make_paper_figures.py` draws
   the per-layer lines but prints no means. Recomputed from the raw files, all match up to rounding (Llama-3.2-1B
   "+0.25" at the down projection is 0.0395, printed 0.040; Qwen3-1.7B keep is 0.0905, printed 0.090).
3. **"Ratio 0.988-1.007 in 360 single-layer checks"** (Setup: our GPTQ against the reference implementation). These are
   the "loss ratio ours/reference" lines of the GPU logs (`*.log`): 360 lines in 30 logs of valid runs (16 more in the
   invalid first Granite run are not counted).
4. **Significance marks in "Each model under its own default"** (Appendix C). The values are in `master_results.csv`
   (column `D_nostart`) and `extra_analysis.json` (`A_nostart`); no file holds a confidence interval for them.
5. **rho = 0.40 across four models** (Appendix D, Deletion). Spearman by hand over the four models of
   `analysis_cap_heldout_translation_coverage.txt` section 4a: first-step n*kappa (Llama-3.2-1B-Instruct 291 <
   Qwen3-1.7B 5.21e4 < Llama-3.2-1B 7.62e5 < Qwen2.5-1.5B-Instruct 8.74e5) against D(delete) - D(keep) in the
   asymmetric cell of Table 9 (-11.11, +3.40, +7.72, +2.61). Rank differences 0, 1, 1, 2; rho = 1 - 6*6/(4*15) = 0.40.
6. **Hand-averaged values**: Table 3 costs for Llama-3.2-1B (15.61 (37.7)) and Llama-3.2-3B (5.43 (11.1)) are means of
   per-cell lines 2-5, 27-30 and 6-8, 23 of `analysis_evaluation_protocol_ranking.txt`. "17 of 20 cases" (RQ1) and "10
   of 14 native cases" (Appendix D) are counts of table rows.
7. **"Automatic damping selection (no better than a fixed value)" and "Qwen3-8B was dropped for an abnormal baseline"**
   (Appendix C, "What did not work"). Their GPU code is `gpu_code/early_exploration_not_in_paper/make14.py` and
   `make16.py`; the results are not in this repository. Both are one-line remarks about failed attempts.
8. **External numbers** (GPTQModel 130.05 -> 12.51, 53.85 vs 18.39, 8.2 vs 600-2300 per window; the llm-compressor
   report) come from the cited GitHub pull requests and issues, not from our code.

One rounding difference, not an error: Table 2b, Mistral-7B, 21 languages, damping 0.1 is -0.40 in
`analysis_damping_controlled_start_token.txt` (the paper's value) and -0.41 in `analysis_calibration_draw_noise.txt`,
which reads 3-decimal values from `master_results.csv`.
