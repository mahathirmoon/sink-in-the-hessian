# GPU code

This folder holds the code that produced every `results_*.json` in `../experiments_and_analysis/`. Each run used one
16 GB GPU (NVIDIA T4; a few used an L4) on Kaggle. You do not need this code to check the paper; `python reproduce.py`
rebuilds every number from the saved results on a CPU. It is here so the experiments can be read and re-run.
Library versions: `../requirements-gpu.txt`. Every results file also records its own settings (`cfg`, `jobs`) and run
times.

## How a run was made

1. **Engine** (`final_*.py`): one self-contained script. It loads the model, builds the calibration windows
   (Wikipedia, 21 languages, C4), runs GPTQ / RTN (and the other methods), evaluates FLORES, WikiText-2 and Belebele,
   and writes `results_<model>-<tag>.json` and a log.
2. **Generator** (`make_*.py`): builds a new engine by patching an older one (string replacements, most of them checked
   to match exactly once), and/or writes one folder per GPU job holding `run.py` (the engine with its list of
   models and jobs filled in) and `kernel-metadata.json` (the Kaggle job description).
3. The job ran on Kaggle. Its results file and log were downloaded, checked (`checks_for_downloaded_runs/`, below) and
   copied into the experiment folder `E##_*`.

The generators were run from one local working folder that held all engines side by side; its path is replaced by
`<LOCAL>` (variable `SP`) and Kaggle account names by `ACCOUNT`. To rebuild a job, point `SP` at a folder holding the
engine the generator reads (the engines are in this folder and in `final/`), and put your own account into the
generated `kernel-metadata.json`. Paths inside docstrings (for example `3_Experiments_and_Analysis/11_Rev8_Dec/...` or
`_code_backup/`) are the working names of that time. `../experiments_and_analysis/folder_name_map_old_to_new.json`
maps them to the current folders.

## Engines

| Engine | Built by | Adds | Used for |
|---|---|---|---|
| `final/final_resident.py` | `make_final_resident.py` | the main pipeline for models up to 4B (whole model on the GPU) | E01, E25-E28 (Belebele) |
| `final/final_stream.py` | `make_final_stream.py` | the same pipeline for 7-8B models, weights streamed from the CPU | E02, E03, E25-E28 |
| `final/final_x1.py` | `make_x1.py` | Hessian row surgery (`mid-1`, `bos-1`, `midB`, `bosM`, `alt`) and extra draws | E05-06, E08 (3B) |
| `final_stream_x1.py` | `make_x1_stream.py` | the same surgery in the streaming engine | E08 (8B) |
| `final_x2.py`, `final_x2s.py` | `make_x2.py`, `make_x2s.py` | SparseGPT, Wanda, AWQ, magnitude; C4 calibration; per-matrix SparseGPT fix | E09-E11 |
| `final_x6.py` | `make_x6.py` | sink-row weight `midA<a>`, random row `midR`, diagnostics d1-d4 | E12, E12a |
| `final_x7.py` | `make_x7.py` | four quantizer settings (asymmetric / symmetric, with and without act-order) | E13, E13a |
| `final_x8.py` | `make_rev.py` | translation quality (chrF) for instruct models | E14 |
| `final_x9.py` | `make_rev2.py` | start-token row weight `bosA<a>`, row-norm cap `bosC<m>`, held-out Wikipedia evaluation | E18-E22 |
| `final_x9g.py` | `make_rev4.py` | Granite's logit scaling (the first Granite run lacked it and is marked INVALID) | E18, E22 (Granite) |
| `final_x12.py` | `make_rev8.py` | other first tokens, mixed calibration, chat templates, first-token cosine | E30-E33 |

`make_rev_e15.py` (E15), `make_rev6.py` (E23, E24) and `make_rev7_mech.py` (E29, built on `make_rev6.py`) carry their
own code: GPTQModel end to end, a textbook GPTQ implementation and the sink-direction probes. They reuse the data and
evaluation code of `final/final_resident.py` unchanged. E15 installed the GPTQModel release of that day (v7.12.2 in its
log); E23 installs the commit `GM_SHA` named in `make_rev6.py` (v7.15.0 in its log).

## Generators, by experiment

| Experiment | Generator(s) | Jobs |
|---|---|---|
| E01-E03 main grid | `final/configs.py` (run plan) | `final/fin-r1-small` ... `final/fin-r5-qwen4b`, `final/fin-s1-llama8b-en` ... `final/fin-s8-qwen25-part2-nomt` (the exact `run.py` that ran) |
| E04 (failed idea) | `g3_part.py` (geometry add-on) | `final/fin-g3-riemann`, `final/fin-g3a-small`, `final/fin-g3b-large` |
| E05-06 | `make_x1.py`, `make_x_kernels.py` | `final/x-small`, `final/x-qwen17`, `final/x-gemma2` |
| E08 | `make_midb.py` (3B), `make_midb8.py` (8B) | written by the generators |
| E09-E11 | `make_x2.py`, `make_x2_kernels.py`, `make_x2s.py` | written by the generators |
| E12, E13 | `make_x6.py`, `make_x7.py` | written by the generators |
| E12a, E13a, E14 | `make_rev.py`; Qwen2.5-1.5B-Instruct re-run `make_rev_qwen_split.py`; fixes `patch_sink_fp32.py`, `patch_sink_noautocast.py` | written by the generators |
| E15 | `make_rev_e15.py` | written by the generator |
| E18-E21 | `make_rev2.py`, `make_rev3.py` (E20), `make_rev4.py` (Granite) | written by the generators |
| E22 | `make_rev5.py` (recipe and predictions frozen before the run) | written by the generator |
| E23-E28 | `make_rev6.py` | written by the generator |
| E29 | `make_rev7_mech.py` | written by the generator |
| E30-E33 | `make_rev8.py` | written by the generator |

`final/fin-s7-llama8b-inst` is the first E03a job, which ran out of memory (folder `E03a_..._FAILED_out_of_memory`);
`final/fin-s7-llama8b-inst-nomt` is the job that produced E03a. E03b merges `final/fin-s8-qwen25-inst` (part 1) and
`final/fin-s8-qwen25-part2-nomt`.

## Other files

- `check_first_token.py`: the tool released with the paper. It reports whether calibration windows begin with the
  token that deployment begins with. It needs only `transformers` (the tokenizer, no weights):
  ```
  python check_first_token.py --model meta-llama/Llama-3.2-1B --calib calib.json
  python check_first_token.py --model Qwen/Qwen3-1.7B          # deployment side only
  ```
  `calib.json` holds the calibration windows exactly as passed to the quantizer: `[[token ids], ...]` or
  `[{"input_ids": [...], "attention_mask": [...]}, ...]`. The verdict is MATCH, OMIT (deployment has the start
  token, calibration does not) or REVERSE.
- `checks_for_downloaded_runs/validate_x2.py`, `validate_x6.py`, `validate_x7.py`: checks run on a downloaded run
  before it was merged (all expected keys present, finite values, anchors bit-identical to earlier runs). Usage is in
  each docstring.
- `early_exploration_not_in_paper/`: early analysis, plotting and generator scripts (including `make14.py`, automatic
  damping, and `make16.py`, Qwen3-8B; both mentioned in Appendix C "What did not work"). None of them produced a result
  in the paper.
