# Calibration mismatch in reconstruction-based LLM compression — final results

All numbers in the paper come from the files in this folder. Kaggle kernel names for every run are in `run_names.json`.

## Metric
- **D** = % increase in FLORES-200 bits-per-byte over the 16-bit model, per language. 21 languages: the 5 core languages
  (en, ru, hi, bn, sw) have 100 passages, the other 16 have 60 (`n_eval_extra`); the same passages for every model.
  "mean D" = average over the 21 languages. Lower is better. Evaluated with the start token unless stated otherwise
  (`nll_bits_nostart` = evaluated without it; the first passage token is then not scored, so compare D_nostart only with
  D_nostart).
- **Belebele**: 300 questions x 21 languages, log-likelihood scoring (only for models >= 3B). Run for EN-mid at damping .01
  and for EN-bos / BAL-bos at damping .1 only, so "EN-bos .1 - EN-mid .01" mixes format and damping (labels say so).
- **WikiText-2 ppl**: resident engine (<= 4B) all 2048-token test windows; streaming engine (7-8B) the first 60 windows.
- **CIs**: two-level bootstrap (languages, then passages within each resampled language; paired: both arms and the base use
  the same passages), percentile 95% CI, B = 10000, seed derived from (model, contrast) so a CI does not depend on other
  files. `*` = CI excludes 0. A CI with a bound within 15% of its half-width of 0 is re-run with 10 other seeds and listed
  under `borderline` ("k/10 seeds significant").
- **Worse / better than RTN per language** (`final_summary.json`): paired passage bootstrap per language, one-sided in each
  direction, Holm over the 21 languages at 0.05, B = 20000, seed per (model, variant, language).
  `n_langs_point_above_rtn` in the X1/X2 JSONs is an untested count of point estimates.

## What the code does (method details for the paper)
- GPTQ: IST-DASLab algorithm (block 128, group 128, asymmetric, damping relative to mean diag H), no act-order, not
  true-sequential (all linears of a layer use Hessians from one forward pass of that layer; inputs come from the already
  quantised earlier layers). Verified element-wise against a port of IST-DASLab `fasterquant`.
- **Exception: the instruct runs (s7 Llama-3.1-8B-Instruct, s8 Qwen2.5-7B-Instruct) use SYMMETRIC 4-bit for our GPTQ and
  RTN**, to match the released checkpoints (`sym: True`); `master_results.csv` column `quant` says so. Do not compare
  their numbers with the asymmetric base-model numbers.
- Calibration windows: Wikipedia articles (first ~1024 tokens of each) are concatenated and cut into windows. "mid" = a
  window WITHOUT the start token (it may begin at an article start or span two articles; it is not necessarily
  mid-document); "bos" = the same kind of window with the start token at position 0. Qwen's start token is
  `<|endoftext|>` (151643), Llama 128000, Gemma `<bos>` (2).
- Draws d0-d4 are disjoint consecutive blocks of windows from the same article stream (no random seed).
- BAL21 = 21 languages x 8 windows (about 4 articles per language), per-language Hessians trace-normalised, then averaged.
- C4S = C4 token-matched 160x512; ENC4 = C4 128x2048 with the start token (`bos`, main grid) or without (`mid`, X3). Both
  take the first C4 documents in stream order, concatenated; this is the GPTQ token budget, not GPTQ's random-crop
  sampling, so call it "C4 128x2048", not "the original GPTQ recipe".
- X1 premise: in a causal model position 0 attends only to itself, so the start-token rows of every window are identical at
  every layer and the bos Hessian contains exactly n * s s^T. The logged "premise max |diff| 0.0" is taken at the layer-0
  input (embeddings) and is therefore trivially 0; cite the argument, not that log line.
- SparseGPT (X2): the first runs (`-x2.json`) pruned q|k|v and gate|up as one stacked matrix (shared threshold, per-matrix
  sparsity not 50%). Those keys are superseded and ignored by every script (`analyze_stats.superseded`); the per-matrix
  re-run is `x2sgpt_*/results_*-x2s.json` (generator `_code_backup/make_x2s.py`). Wanda (per output row), AWQ, magnitude,
  GPTQ and RTN were not affected.

## Variant keys (in every `results_*.json`)
`<method>|<calibration>|<damping>|<format>|d<draw>`
- method: `gptq` (4-bit, group 128, asymmetric), `sgpt` (SparseGPT 50%), `awq` (AWQ 4-bit), `wanda` (Wanda 50%);
  baselines `rtn` (round-to-nearest 4-bit), `mag` (magnitude 50%), `released` (vendor's GPTQ-Int4 checkpoint)
- calibration: `EN` (English 160x512), `BAL21` (21 languages x 8, trace-normalised), `C4S` (C4, token-matched 160x512),
  `ENC4` (C4 128x2048, the original GPTQ recipe)
- format: `mid` (window cut from mid-document, no start token), `bos` (window starts with the start token);
  X1 surgery formats `mid-1`, `bos-1`, `midB`, `bosM`, `alt` are defined in `_code_backup/make_x1.py`

- Engines: `final_resident.py` (<= 4B, the exact version all r*/x* kernels ran) and `final_stream.py` (7-8B). They share
  the calibration code and the GPTQ algorithm but are not bit-identical to each other (the streaming engine accumulates
  Hessians in fp32 in place and rounds group scales to fp16 before dequantising; measured effect ~1e-7 relative / 0.7% of
  one quantisation step). Both engines catch exceptions per model and silently drop unknown job conditions; every results
  file was therefore checked for all expected keys, `partial: false` and finite values.

## Folders
| Folder | Content |
|---|---|
| `r1_* … r5_*` | main grid, models <= 4B (Llama-3.2-1B/3B, Qwen3-0.6B/1.7B/4B, Gemma-2-2B): `-A` EN + RTN, `-B` BAL21 + extra draws, `-c4` ENC4-bos |
| `s1-s3_llama8b_*`, `s4-s6_mistral7b_*` | Llama-3.1-8B and Mistral-7B (English, balanced, extra draws) |
| `1_Main_Result_GPTQ_vs_RTN_10_models/E03a_Instruct_vs_released_checkpoint_Llama-3.1-8B-Instruct`, `1_Main_Result_GPTQ_vs_RTN_10_models/E03b_Instruct_vs_released_checkpoint_Qwen2.5-7B-Instruct` | Instruct models incl. the released GPTQ-Int4 checkpoints (`-full.json`; s8 merged from two runs, see `merge_note`) |
| `5_Not_in_Paper_Failed_Ideas/E04_NotInPaper_Hessian_geometry_kbar_prediction` | Hessian geometry (kappa-bar) per model, pre-registered predictions |
| `x1x4_*` | X1 calibration surgery, X4 extra draws (d3, d4) |
| `5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike` | X5 kappa-bar at down_proj / sink spike |
| `x1midb_*` | midB replication on Llama-3.2-3B / Llama-3.1-8B (mid anchor, midB, bos-1); `analyze_midb.py` -> `midb_analysis.json` |
| `x2x3_*` | X2 other methods (Wanda, AWQ, magnitude; SparseGPT keys superseded), X3 C4 calibration |
| `x2sgpt_*` | X2 SparseGPT per-matrix re-run (+ GPTQ EN-mid anchor) |
| `3_Mechanism_and_Toolkit_Settings/E12_Mechanism_dose_response_random_control_Llama-3.2-1B` | X6 mechanism (Llama-3.2-1B): alpha dose-response `midA*`, random rank-one control `midR`, diagnostics in key `x6` (d1 Hessian geometry, d2 premise check at every layer, d3 start-row weight error, d4 attention mass on key 0); anchors bit-identical to X1 |
| `3_Mechanism_and_Toolkit_Settings/E13_Act-order_and_symmetric_quantization_Llama-3.2-1B` | X7 toolkit settings (Llama-3.2-1B, GPTQ EN .01 d0): formats mid, bos, bos-1, midB, midA0.25 x quantisation config asym / asym + act-order (`gptq`, `gptq_act`; `-x7a.json`) and sym / sym + act-order (`gptq_sym`, `gptq_sym_act`, baseline `rtn_sym`; `-x7b.json`); diagnostics in key `x7` (d3 start-row error, d4 sink mass, d5 column saturation); asym anchors bit-identical to X1/X6 |
| `*_PARTIAL`, `*_FAILED_OOM` | superseded runs, kept for the record, ignored by all analyses |
| `figures/` | figures (from `make_figures.py`) |
| `_code_backup/` | generator scripts for every Kaggle kernel; `final/` holds the exact `run.py` of every main-grid kernel (incl. s7 / s8 as pulled from Kaggle); `superseded/` older copies that did not run |

## Analysis scripts (run with `python -I <script>` from this folder, in this order)
| Script | Output |
|---|---|
| `analyze_final.py` (first: `analyze_stats` reads its output) | `final_summary.json`: mean/worst D, languages significantly worse/better than RTN (Holm), Belebele |
| `analyze_stats.py` | `stats_final.json`: two-level bootstrap contrasts, kappa-bar vs harm, pre-registered predictions |
| `analyze_bele.py` | `bele_ci.json`: Belebele cluster-bootstrap contrasts |
| `analyze_x1x4.py`, `analyze_x5.py`, `analyze_x2x3.py` | `x1x4_analysis.json` (incl. the 2x2 `factorial`: start-token row x start-token context, with interaction), `5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike/x5_analysis.json`, `x2x3_analysis.json` |
| `analyze_x6.py` | `x6_analysis.json`: dose-response and random-control contrasts, premise, start-row trace share, sink mass / start-row error vs harm |
| `analyze_x7.py` | `x7_analysis.json`: X7 mean D per setting x format, contrasts inside each setting, act-order and grid effects, diagnostics (sink mass, start-row error, column saturation) vs harm |
| `analyze_robust.py` | `robust_cluster.json`: headline CIs re-computed with FLORES source passages resampled as clusters shared by all languages (translations of the same source), vs the standard bootstrap |
| `analyze_bele_lang.py` | `bele_lang.json`: Belebele accuracy per language and paired per-language differences (question bootstrap, Holm over 21 languages) |
| `analyze_extra.py` | `extra_analysis.json`: no-start deployment, sink spike vs effects, per-language, damping, English vs rest |
| `make_master_csv.py` | `master_results.csv`: one row per (model, variant) |
| `make_figures.py` | `figures/*.png` |
| `validate_x6.py` | pre-merge checks for the X6 run (anchors bit-identical to X1, diagnostics complete) |
| `validate_x7.py` | pre-merge checks for the two X7 runs (`x7a`, `x7b`) |
| `validate_x2.py` | pre-merge checks for a downloaded X2/X3 run (`x2`) or the SparseGPT re-run (`x2s`) |

## Before any public release
Do **not** publish `_code_backup/keys.sh`, `push*.sh`, `pushq*.sh`, `monitor*.sh`, `watch.sh`, `smoke.sh` (account helpers; they
reference a local transcript path). Release the generator scripts, analysis scripts, JSON results and figures only.
