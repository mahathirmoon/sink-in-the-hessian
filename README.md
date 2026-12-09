# Code and results for "The Sink in the Hessian: The Start Token in GPTQ Calibration and Evaluation" (anonymous submission)

This package holds the code that produced every number in the paper, the raw result files, and the analysis scripts
that turn the result files into the tables and figures. Account names and local paths were replaced by `ACCOUNT` and `<LOCAL>`.
The three calibration practices are called omit / keep / delete in the paper; in file and variant names they are
`mid` (omit), `bos` (keep) and `bos-1` (delete).

## Layout
- `experiments_and_analysis/` - one folder per experiment with its `results_*.json` and logs, plus the analysis
  scripts (`analysis_*.py`) and their outputs (`analysis_*.txt`, `analysis_*.json`). `README.md` there defines the
  metric, the variant keys and the bootstrap. Dated prediction files (`FROZEN_*.md`) were written before the runs they
  describe.
- `code/` - the quantization, calibration and evaluation engines (`final_*.py`), the generators that wrote each GPU
  job (`make_*.py`), plotting scripts and the first-token checker (`check_first_token.py`).

## Where the paper's numbers come from
| Paper part | Script |
|---|---|
| Table 2a (direction, not mass) | `analysis_sink_benefit_vs_saturation_cost.py`, `analyze_x1x4.py` |
| Table 2b (32 cases, language and damping fixed) | `analysis_damping_controlled_start_token.py` |
| Other fixed first tokens, mixed calibration, chat templates (and their appendix tables) | `analysis_rev8_first_token_mixed_chat.py`, `make_table_first_token_mixed_chat.py` |
| Table 3 and the 29-case appendix table (which evaluation picks the best calibration) | `analysis_evaluation_protocol_ranking.py` |
| Table 4 (toolkit conflict, GPTQModel and textbook GPTQ) | `analysis_gptqmodel_conflict.py` |
| Why the ranking reverses (first-token direction check) | `analysis_sink_direction_check.py` |
| Table 5 and the script gap figure | `analyze_final.py`, `analysis_start_token_effect_by_script.py` |
| Per-language appendix table (FLORES damage, every language) | `make_table_per_language_flores.py` |
| Belebele | `analysis_belebele_start_token_alone.py`, `analyze_bele.py` |
| Calibration-draw noise | `analysis_calibration_draw_noise.py` |
| Held-out families | `analysis_final_heldout_cap.py` |
| Independent recomputation of 105 headline numbers | `recheck_independent.py` |
| All five figures of the paper (Figure 1 = `fig_glance`, Figure 2 = `fig_hero`) | `make_paper_figures.py`, writes `paper_figures/` |

Run any analysis with `python -I <script>.py` from `experiments_and_analysis/` (numpy only; the figures also need
matplotlib). `make_figures.py` draws the figures of an earlier draft, not those in the paper.
The GPU jobs ran on single 16 GB GPUs, with the library versions recorded inside each result file.

## Quick check (under a minute, no GPU)
```
cd experiments_and_analysis
python -I recheck_independent.py   # last line of recheck_independent.txt: SUMMARY: 105 checks, 0 FAIL
python -I make_paper_figures.py    # redraws the paper's five figures into paper_figures/
```

## License
MIT (see `LICENSE`).
