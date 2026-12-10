# Raw results and analysis

This folder holds the raw results of every GPU run (`<group>/E##_*/results_*.json` and the run logs), the analysis
scripts, and their saved outputs. To rebuild and check everything, run `python reproduce.py` from the repository root.
To run one script: `python -I <script>.py` from this folder; it writes `<script>.txt` and/or `.json` next to itself.
[`../PAPER_TO_CODE.md`](../PAPER_TO_CODE.md) maps every number in the paper to a script and an output line.

## Metric and statistics

- **Damage D** = % increase in FLORES-200 bits per byte over the 16-bit model, per language. 21 languages: the 5 core
  languages (en, ru, hi, bn, sw) have 100 passages and the other 16 have 60 (`n_eval_extra`); every model sees the same
  passages. "Mean D" is the average over the 21 languages; lower is better. FLORES is evaluated with the start token
  unless stated otherwise. `nll_bits_nostart` is evaluated without it; the first passage token is then not scored, so
  compare a no-start D only with another no-start D.
- **WikiText-2 perplexity** (`wikitext_ppl` = [standard, start token in every window]): models up to 4B use all
  2048-token test windows; the 7-8B models use the first 60 windows.
- **Belebele** (`bele`): 300 questions x 21 languages, log-likelihood scoring, models of 3B and more.
- **Confidence intervals**: two-level bootstrap (languages, then passages within each resampled language; paired, so
  both arms and the 16-bit base use the same passages), percentile 95% CI, B = 10000. The seed is derived from (model,
  contrast), so a CI does not depend on other files. `*` = the CI excludes 0. A CI with a bound within 15% of its
  half-width of 0 is re-run with 10 other seeds and listed under `borderline` ("k/10 seeds significant").
- **Worse or better than RTN per language** (`final_summary.json`): paired passage bootstrap per language, one-sided in
  each direction, Holm over the 21 languages at 0.05, B = 20000, seed per (model, variant, language).
  `n_langs_point_above_rtn` in some JSONs is an untested count of point estimates.
- **Calibration-draw noise**: draws `d0`-`d4` are disjoint consecutive blocks of windows from the same article stream
  (no random seed). `analysis_calibration_draw_noise.py` turns them into the SDs and dagger marks of the paper.

## What the GPU code does

- **GPTQ**: the IST-DASLab algorithm (block 128, group 128, asymmetric 4-bit, damping relative to the mean Hessian
  diagonal), no act-order unless the method key says `_act`, not true-sequential (all linear layers of a block use
  Hessians from one forward pass of that block; inputs come from the already quantized earlier blocks). Each run checks
  single layers against a port of IST-DASLab `fasterquant` (log lines "loss ratio ours/reference").
- **Exception: the instruct runs E03a/E03b (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct) use symmetric 4-bit** for GPTQ
  and RTN, to match the released checkpoints (`sym: True`); the `quant` column of `master_results.csv` says so. Do not
  compare them with the asymmetric base-model numbers.
- **Calibration windows**: Wikipedia articles (the first ~1024 tokens of each) are concatenated and cut into 512-token
  windows. `mid` (omit) is a window without the start token; it may begin at an article start or span two articles.
  `bos` (keep) is the same kind of window with the start token at position 0. Examples of start tokens: Llama 128000,
  Gemma `<bos>` (2). Qwen's tokenizer adds no start token by default (a "convention" case in the paper); there the start
  token is `<|endoftext|>` (151643).
- **BAL21**: 21 languages x 8 windows (about 4 articles per language); per-language Hessians are trace-normalized, then
  averaged. **C4S**: C4, token-matched 160 x 512. **ENC4**: C4, 128 x 2048, with (`bos`, main grid) or without (`mid`,
  E09-10) the start token. Both C4 sets take the first C4 documents in stream order, concatenated. This is the GPTQ
  token budget, not GPTQ's random-crop sampling.
- **Position 0**: in a causal model position 0 attends only to itself, so the start-token rows of every window are
  identical at every layer and the keep Hessian contains exactly n s s^T. The check at every layer is
  `x6.d2_layer_input` (E12, E12a). The logged "premise max |diff| 0.0" of the E05-06 runs is taken at the embeddings
  and is therefore trivially 0.
- **SparseGPT**: the first runs (`-x2.json`) pruned q|k|v and gate|up as one stacked matrix, so per-matrix sparsity was
  not 50%. Those keys are superseded and ignored by every script (`analyze_stats.superseded`); the per-matrix re-run is
  E11 (`-x2s.json`). Wanda, AWQ, magnitude pruning, GPTQ and RTN were not affected.
- **Engines**: `gpu_code/final/final_resident.py` (models up to 4B) and `gpu_code/final/final_stream.py` (7-8B, weights
  streamed from the CPU). They share the calibration code and the GPTQ algorithm but are not bit-identical: the
  streaming engine accumulates Hessians in fp32 in place and rounds group scales to fp16 before dequantizing (measured
  effect ~1e-7 relative, 0.7% of one quantization step). Both engines catch exceptions per model and drop unknown job
  conditions without an error, so every results file was checked for all expected keys, `partial: false` and finite
  values.

## Experiment index

Tag = the suffix of `results_<model>-<tag>.json`. GPU scripts are in `../gpu_code/`.

| Folder | Tag | Content | GPU script |
|---|---|---|---|
| **1_Main_Result_GPTQ_vs_RTN_10_models** | | | |
| `E01a_Main_grid_Qwen3-0.6B_and_Llama-3.2-1B`, `E01b_Main_grid_Qwen3-1.7B`, `E01c_Main_grid_Gemma-2-2B`, `E01d_Main_grid_Llama-3.2-3B`, `E01e_Main_grid_Qwen3-4B` | `A`, `B`, `c4` | `A`: English calibration, omit/keep x damping 0.01/0.1, RTN, Belebele (3B, 4B); `B`: 21-language calibration and extra draws; `c4`: C4 128 x 2048 keep | engine `final/final_resident.py`, plan `final/configs.py`, jobs `final/fin-r1-small` ... `final/fin-r5-qwen4b` |
| `E02a_Big_model_Llama-3.1-8B_English_calibration`, `E02b_..._21-language_balanced`, `E02c_..._extra_sample_sets`, and the same three for Mistral-7B (`E02d`-`E02f`) | `A`, `B`, `C` | the same grid for Llama-3.1-8B and Mistral-7B (`C` = extra draws) | engine `final/final_stream.py`, jobs `final/fin-s1-llama8b-en` ... `final/fin-s6-mistral-seeds` |
| `E03a_Instruct_vs_released_checkpoint_Llama-3.1-8B-Instruct`, `E03b_Instruct_vs_released_checkpoint_Qwen2.5-7B-Instruct` | `full` | symmetric GPTQ and RTN vs the vendor GPTQ-Int4 checkpoints (`released`); E03b merged from two runs (`merge_note`) | `final/final_stream.py`, jobs `final/fin-s7-llama8b-inst-nomt`, `final/fin-s8-qwen25-inst`, `final/fin-s8-qwen25-part2-nomt` |
| **2_Cause_Start_Token_Row** | | | |
| `E05-06_Start_token_row_surgery_and_extra_samples_{Qwen3-0.6B_Llama-3.2-1B, Qwen3-1.7B, Gemma-2-2B}` | `x1`, `x4` | `x1`: Hessian row surgery (`mid-1`, `bos-1`, `midB`, `bosM`, `alt`); `x4`: extra draws `d3`, `d4` | `make_x1.py` (builds `final/final_x1.py`), jobs from `make_x_kernels.py` |
| `E08_Start_token_row_on_big_Llama_{Llama-3.2-3B, Llama-3.1-8B}` | `x1` | omit (anchor), `midB`, `bos-1` | `make_midb.py` (3B); `make_midb8.py` + `make_x1_stream.py` (8B) |
| **3_Mechanism_and_Toolkit_Settings** | | | |
| `E12_Mechanism_dose_response_random_control_Llama-3.2-1B` | `x6` | sink-row weight `midA<a>`, random row `midR`; diagnostics in key `x6` (d1 Hessian geometry, d2 position-0 check per layer, d3 sink error, d4 attention on key 0) | `make_x6.py` (builds `final_x6.py`) |
| `E13_Act-order_and_symmetric_quantization_Llama-3.2-1B` | `x7a`, `x7b` | `x7a`: asymmetric and asymmetric + act-order; `x7b`: symmetric and symmetric + act-order; 5 calibrations each; diagnostics in key `x7` | `make_x7.py` (builds `final_x7.py`) |
| **4_Other_Methods_and_C4_Data** | | | |
| `E09-10_Other_methods_and_C4_calibration_{Llama-3.2-1B, Qwen3-1.7B}` | `x2`, `x3c4` | `x2`: Wanda, AWQ, magnitude (SparseGPT keys superseded); `x3c4`: C4 128 x 2048 omit | `make_x2.py` (builds `final_x2.py`), jobs from `make_x2_kernels.py` |
| `E11_SparseGPT_bug_fixed_rerun_{Llama-3.2-1B, Qwen3-1.7B}` | `x2s` | per-matrix SparseGPT (+ GPTQ anchor) | `make_x2s.py` (builds `final_x2s.py`) |
| **5_Not_in_Paper_Failed_Ideas** | | | |
| `E04_NotInPaper_Hessian_geometry_kbar_prediction` | `g3_<model>.json` | Hessian geometry (kappa-bar) per model, predictions registered before the run | `g3_part.py`, jobs `final/fin-g3-*` |
| `E07_NotInPaper_downproj_kbar_and_sink_spike` | `x5_<model>.json` | kappa-bar at the MLP down projection, sink-activation spike | not kept |
| **6_Mechanism_and_settings_more_models** | | | |
| `E12a_Mechanism_dose_response_random_control_{Llama-3.2-3B, Qwen3-1.7B}` | `x6` | as E12 | `make_rev.py` (engine `final_x6.py`) |
| `E13a_Act-order_and_symmetric_{Llama-3.2-3B, Qwen3-1.7B}` | `x7a`, `x7b` | as E13 | `make_rev.py` (engine `final_x7.py`) |
| `E14_Instruct_sink_row_weight_and_translation_{Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct}` | `x8a`-`x8d` | four settings x five calibrations, translation (chrF); the Qwen run was split into four parts | `make_rev.py` (builds `final_x8.py`), `make_rev_qwen_split.py`, `patch_sink_fp32.py`, `patch_sink_noautocast.py` |
| `E15_GPTQModel_toolkit_end_to_end_Llama-3.2-1B` | `x9` | GPTQModel v7.12.2 end to end (keys `gptqmodel\|<setting>\|<format>\|keep/exclude`) | `make_rev_e15.py` |
| **7_Held-out_families_cap_and_diagnostics** | | | |
| `E18_Held-out_WikiText_rule_{OLMo-2-1B, SmolLM2-1.7B, Granite-3.3-2B}` | `x9`, `x9ga`, `x9gb` | keep vs delete on held-out families (Granite: `x9ga` asymmetric, `x9gb` act-order) | `make_rev2.py` (builds `final_x9.py`); Granite `make_rev4.py` (builds `final_x9g.py`) |
| `E19_Sink_row_weight_and_cap_{Llama-3.2-1B-Instruct, Llama-3.2-1B_base}` | `x9a`, `x9b` | sink-row weight `bosA<a>`, capped rows `bosC4`, translation outputs | `make_rev2.py` |
| `E20_Sink_row_cap_across_families_OLMo-2-1B_Qwen3-1.7B` | `x9c` | capped rows outside Llama | `make_rev3.py` |
| `E21_Diagnostics_kappa_and_language_coverage_4_models` | `x9diag.json` | first-step n*kappa, sink trace share, language coverage score | `make_rev2.py` |
| **8_Held-out_cap_test** (predictions: `FROZEN_RECIPE_AND_PREDICTIONS_1Dec2026.md`) | | | |
| `E22_Held-out_cap_{SmolLM2-1.7B, Granite-3.3-2B}` | `x9c`, `x9gc`, `x9gd` | capped rows on held-out models | `make_rev5.py` |
| **9_Toolkit_conflict_and_Belebele** | | | |
| `E23_GPTQModel_conflict_Llama-3.2-1B` | `x10gm` | GPTQModel v7.15.0, their recipe and ours (rows `GM1`-`GM8`) | `make_rev6.py` |
| `E24_Textbook_GPTQ_conflict_Llama-3.2-1B` | `x10tb` | textbook GPTQ (rows `T1`-`T6`) | `make_rev6.py` |
| `E25`-`E28_Belebele_start_token_alone_{Mistral-7B, Llama-3.2-3B, Qwen3-4B, Llama-3.1-8B}` | `bele` | English omit at damping 0.1, to compare with keep at 0.1 | `make_rev6.py` (engines unchanged) |
| **10_Sink_direction_check** (predictions: `FROZEN_PREDICTIONS_E29_9Dec2026.md`) | | | |
| `E29_Sink_direction_check_Llama-3.2-1B` | `x11mech` | error along the sink direction s, along s' and on later tokens (rows `A1`-`A6`) | `make_rev7_mech.py` |
| **11_First_tokens_mixed_calibration_chat** (predictions: `FROZEN_PREDICTIONS_Rev8_9Dec2026.md`; notes in its `README.md`) | | | |
| `E30-31_First_token_identity_and_mixed_calibration_{Llama-3.2-1B, Llama-3.2-3B, Gemma-2-2B}` | `x12` | other first tokens (`alt`, `altP`, `altW`, `altR`), mixed calibration (`mix0.1`, `mix0.5`) | `make_rev8.py` (builds `final_x12.py`) |
| `E32_Chat_template_calibration_{Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct}` | `x12` | chat-template calibration and evaluation (`chat`, `nll_bits_chat`) | `make_rev8.py` |
| `E33_First_token_cosine_3_models` | `x12_first_token_cosine.json` | per-layer cosine of first-token activations | `make_rev8.py` |

Names in braces stand for one folder per model. Kept for the record and read by no script: `_E01_Main_grid_first_attempt_old_log_only`,
folders marked `PARTIAL`, `FAILED` or `cancelled_run`, `INVALID_first_run_missing_logits_scaling` (E18 Granite, a first run
without Granite's logit scaling), `duplicate_run_ACCOUNT` (E26), `smoke_only` (E15) and every `*smoke.json`.
`folder_name_map_old_to_new.json` maps the run names used in logs and older notes to these folders.

## Analysis scripts

`python reproduce.py --list` (from the root) prints every step with its outputs and the paper items it feeds. Order
matters in four places; `reproduce.py` respects it:

- `analyze_final.py` -> `final_summary.json` -> `analyze_stats.py` -> `stats_final.json`. Most `analyze_*.py` scripts
  and `analysis_belebele_start_token_alone.py` import `analyze_stats`.
- `make_master_csv.py` -> `master_results.csv` -> `analysis_calibration_draw_noise.py`.
- `analysis_first_token_mixed_chat.py` -> `make_table_first_token_mixed_chat.py`.
- `analysis_evaluation_protocol_ranking.py` and `analysis_start_token_effect_by_script.py` -> `make_paper_figures.py`.

`analyze_final.py`, `analyze_stats.py` (and so `analyze_robust.py`), `analyze_x1x4.py`, `analyze_x5.py`,
`analyze_extra.py` and `make_master_csv.py` read groups 1-5 only. They were written on 20 Nov 2026, before groups 6-11
existed; the later groups are analysed by their own `analysis_*.py` scripts.

| Script | Output | Used for |
|---|---|---|
| `recheck_independent.py` | `recheck_independent.txt` | 105 headline numbers recomputed without importing any other script |
| `analyze_final.py` | `final_summary.json` | mean and worst D; languages worse/better than RTN |
| `analyze_stats.py` | `stats_final.json` | bootstrap contrasts (Table 5 marks), failed geometry predictor |
| `analyze_x1x4.py`, `analyze_x2x3.py`, `analyze_x6.py`, `analyze_x7.py`, `analyze_midb.py` | `x1x4_analysis.json`, `x2x3_analysis.json`, `x6_analysis.json`, `x7_analysis.json`, `midb_analysis.json` | row surgery and 2x2 design, other methods and C4, Table 2a, Table 9 |
| `analyze_robust.py` | `robust_cluster.json` | CIs with FLORES source passages resampled as clusters |
| `analyze_extra.py` | `extra_analysis.json` | evaluation without the start token; sink-spike predictor |
| `analyze_x5.py`, `analyze_bele.py`, `analyze_bele_lang.py` | `5_.../E07_.../x5_analysis.json`, `bele_ci.json`, `bele_lang.json` | not used in the paper |
| `make_master_csv.py` | `master_results.csv` | one row per (model, variant) |
| `analysis_*.py` | `analysis_*.txt`, `.json` | one question each; the script name says which |
| `make_table_*.py` | `paper_tables/*.tex` | appendix Tables 14, 15, 17 |
| `make_paper_figures.py` | `paper_figures/*.pdf`, `*.png` | Figures 1-5 |
| `theory_check/verify_proposition_numerically.py` | `theory_check/verify_proposition_numerically_output.txt` (its screen output) | Appendix A |
