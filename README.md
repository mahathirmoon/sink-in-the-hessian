# The Sink in the Hessian: code and results

Code, raw results and analysis for the anonymous submission "The Sink in the Hessian: The Start Token in GPTQ
Calibration and Evaluation".

The paper studies one choice in GPTQ calibration: whether each calibration window begins with the model's start token
(BOS, an attention sink). Toolkits differ here. The reference GPTQ code **omits** the token, llm-compressor **keeps** it,
and GPTQModel feeds it but **deletes** its row from the Hessian. The paper shows that the token adds an exact rank-one
term to GPTQ's Hessian, that this choice changes the multilingual damage of 4-bit models (FLORES, 21 languages), and
that standard WikiText-2 perplexity ranks the calibrations wrongly because its windows lack the token.

All GPU work (quantization and evaluation of 15 models) is finished, and its raw results are in this repository. Every
number, table and figure in the paper can be rebuilt from them on a CPU in a few minutes.

## Reproduce the paper (CPU only, about 3 minutes)

```
pip install -r requirements.txt      # numpy, scipy, matplotlib, mpmath (pinned to the tested versions)
python reproduce.py                  # rebuild everything and check it against the committed outputs
```

`reproduce.py` copies the repository to a temporary folder, runs the 31 analysis, table and figure steps there (in
dependency order, several in parallel) and compares every output with the committed file. It changes nothing in the
repository. It ends with `All outputs match the committed files.` and exit code 0. Other options:

```
python reproduce.py --quick                          # skip the 1-minute numerical check of Proposition 1
python reproduce.py --list                           # every step, the files it writes and where the paper uses them
python reproduce.py --only analysis_gptqmodel_conflict.py make_paper_figures.py    # some steps (+ what they need)
python reproduce.py --in-place                       # overwrite the committed outputs, then inspect with git diff
```

What the comparison accepts besides identical bytes is explained by `python reproduce.py --help`. In short: a
difference in line endings only, JSON/CSV numbers within 1e-9 relative (the last digit of a float depends on the numpy
build), and an Appendix A check whose float64 rounding errors depend on the BLAS build (there the paper's claims are
checked instead). The figures match byte for byte only with matplotlib 3.11.1 and the Times New Roman font. Elsewhere
they are redrawn with a fallback font, and `reproduce.py` reports that as a warning, not a failure.

To run a single analysis by hand: `cd experiments_and_analysis` and `python -I <script>.py`. Each script writes its
`.txt`/`.json` next to itself.

## What is where

```
README.md                    this file
PAPER_TO_CODE.md             every table, figure and number of the paper -> script -> output -> raw results -> GPU script
reproduce.py                 rebuild and check everything (see above)
requirements.txt             CPU analysis; requirements-gpu.txt for the GPU experiments
experiments_and_analysis/    raw results, analysis scripts and their saved outputs
    README.md                    metric, statistics, method details and an index of all experiments (E01-E33)
    1_ ... 11_<group>/E##_*/     raw results of one experiment: results_<model>-<tag>.json and GPU logs
    analysis_*.py, analyze_*.py  analysis scripts; each saved output (.txt/.json) sits next to its script
    recheck_independent.py       independent recomputation of 105 headline numbers (SUMMARY: 105 checks, 0 FAIL)
    make_paper_figures.py        Figures 1-5 -> paper_figures/
    make_table_*.py              appendix Tables 13-15 -> paper_tables/
    theory_check/                numerical check of Proposition 1 (Appendix A)
gpu_code/                    code that produced the raw results on GPUs (see gpu_code/README.md)
    check_first_token.py         the released tool: does calibration begin the way deployment begins?
```

The experiment groups:

| Group | Experiments | Paper |
|---|---|---|
| `1_Main_Result_GPTQ_vs_RTN_10_models` | E01-E03: main grid, 10 models (omit/keep x English/21 languages x damping, RTN, extra draws, released checkpoints) | Tables 2b, 5, 15; Figures 2-5 |
| `2_Cause_Start_Token_Row` | E05-E08: Hessian row surgery (body only, delete, added sink row), extra draws | RQ1, Tables 9, 10 |
| `3_Mechanism_and_Toolkit_Settings` | E12, E13: sink-row weight and random-row control; act-order and symmetric settings (Llama-3.2-1B) | Table 2a, Table 9 |
| `4_Other_Methods_and_C4_Data` | E09-E11: SparseGPT, Wanda, AWQ; C4 calibration | RQ1 scope |
| `5_Not_in_Paper_Failed_Ideas` | E04, E07: Hessian-geometry predictors that failed | Appendix C "What did not work" |
| `6_Mechanism_and_settings_more_models` | E12a-E15: mechanism and settings on Llama-3.2-3B and Qwen3-1.7B, small instruct models, GPTQModel end to end | Tables 2a, 9, 10 |
| `7_Held-out_families_cap_and_diagnostics` | E18-E21: OLMo-2, SmolLM2, Granite; capped sink row; diagnostics | Tables 11, 12 |
| `8_Held-out_cap_test` | E22: capped row on held-out models, predictions frozen before the run | Table 11 |
| `9_Toolkit_conflict_and_Belebele` | E23-E28: GPTQModel and textbook GPTQ conflict; Belebele with the start token alone | Table 4, RQ3 |
| `10_Sink_direction_check` | E29: error along the sink direction (frozen predictions) | Section 6 |
| `11_First_tokens_mixed_calibration_chat` | E30-E33: other first tokens, mixed calibration, chat templates, cosine | Tables 13, 14 |

Files named `FROZEN_*.md` hold predictions written before the runs they describe; they are kept unchanged. Folders
marked `PARTIAL`, `FAILED`, `INVALID`, `smoke_only` or `duplicate_run` are superseded runs kept for the record; no script
reads them.

## Where the main results come from

| Paper | Script (in `experiments_and_analysis/`) | Output |
|---|---|---|
| Table 2a (sink row vs random row) | `analyze_x6.py` | `x6_analysis.json` |
| Table 2b (start token alone, 32 entries) | `analysis_damping_controlled_start_token.py` | `.txt` |
| Table 3, Table 10, RQ2 headline (13/13 vs 0/13) | `analysis_evaluation_protocol_ranking.py` | `.txt` |
| Table 4 (toolkit conflict) | `analysis_gptqmodel_conflict.py` | `.txt` |
| Table 5 (main results, 10 models) | `recheck_independent.py`, `analyze_final.py`, `analyze_stats.py` | `recheck_independent.txt`, `final_summary.json`, `stats_final.json` |
| Table 9 (four quantizer settings) | `analysis_sink_benefit_vs_saturation_cost.py` | `.txt` |
| Table 11 (held-out families) | `analysis_cap_heldout_translation_coverage.py`, `analysis_final_heldout_cap.py` | `.txt` |
| Tables 13, 14 (first tokens, chat templates) | `analysis_first_token_mixed_chat.py`, `make_table_first_token_mixed_chat.py` | `paper_tables/` |
| Table 15 (per language) | `make_table_per_language_flores.py` | `paper_tables/` |
| RQ3 (script gap, languages, Belebele) | `analysis_start_token_effect_by_script.py`, `analysis_script_gap_test.py`, `analysis_belebele_start_token_alone.py` | `.txt` |
| Figures 1-5 | `make_paper_figures.py` | `paper_figures/` |
| Appendix A (Proposition 1, numerically) | `theory_check/verify_proposition_numerically.py` | `theory_check/..._output.txt` |

[`PAPER_TO_CODE.md`](PAPER_TO_CODE.md) has every other number, with the output line that holds it. It also lists
the few numbers that no script prints (for example values read from GPU logs) and how each was checked.

## Names used in the files

The three calibrations of the paper are `mid` (omit), `bos` (keep) and `bos-1` (delete). Damage D is the % increase
in FLORES bits per byte over the 16-bit model, averaged over 21 languages (lower is better). Each
`results_<model>-<tag>.json` stores, under `nll_bits`, one entry per variant:

`<method>|<calibration>|<damping>|<format>|d<draw>`, for example `gptq|EN|0.01|bos|d0`

| Field | Values |
|---|---|
| method | `gptq` (4-bit, group 128, asymmetric), `gptq_act` (+ act-order), `gptq_sym`, `gptq_sym_act`; `sgpt` (SparseGPT 50%); baselines `base` (16-bit), `rtn`, `rtn_sym`, `released` (vendor GPTQ-Int4 checkpoint). AWQ, Wanda and magnitude pruning use `awq\|...`, `wanda\|...`, `mag` |
| calibration | `EN` (English Wikipedia, 160 x 512 tokens), `BAL21` (21 languages x 8 windows), `ENC4` (C4, 128 x 2048), `C4S` (C4, token-matched 160 x 512) |
| damping | `0.01` or `0.1` (relative to the mean Hessian diagonal) |
| format | `mid` omit; `bos` keep; `bos-1` delete; `mid-1` body only (no first-token row); `midB` body + sink row; `midA<a>` body + sink row weighted a; `midR` body + random row of the same norm; `bosM` keep body + omit first rows; `bosA<a>` keep with sink row weighted a; `bosC<m>` keep with every row norm capped at min(p99.9, m x median); `alt` / `altP` / `altW` / `altR` a newline / "." / "The" / random word as first token; `mix0.1` / `mix0.5` 10% / 50% of windows keep; `chat` chat-template prefix |
| draw | `d0` ... `d4`: disjoint sets of calibration windows |

Other keys in a results file: `nll_bits_nostart` (FLORES evaluated without the start token), `nll_bits_chat` (inside
the chat template), `wikitext_ppl` ([standard windows, start token in every window]), `bele` (Belebele). The toolkit
runs E23/E24 and the sink-direction run E29 use their own keys, decoded in `analysis_gptqmodel_conflict.py` and
`analysis_sink_direction_check.py`. [`experiments_and_analysis/README.md`](experiments_and_analysis/README.md) maps
each file tag (`A`, `x1`, `x6`, ...) to its experiment.

## Re-running the GPU experiments

This is not needed to check the paper. [`gpu_code/README.md`](gpu_code/README.md) explains the engines, the script
that generated each GPU job, and how a run's output becomes a results folder. Library versions are in
`requirements-gpu.txt`; every results file also records its own versions and settings. The runs used one 16 GB NVIDIA
T4 GPU each (a few used an L4).

## Notes

- Account names and local paths in the GPU code and logs were replaced by `ACCOUNT` and `<LOCAL>`.
- Some saved outputs use Windows line endings. `reproduce.py` treats a line-ending difference as identical.
- The longest path in the repository has 180 characters. On Windows, if you clone into a deep folder, use
  `git clone -c core.longpaths=true ...`.

## License

MIT (see `LICENSE`).
