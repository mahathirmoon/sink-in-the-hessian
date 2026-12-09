# Runs of 9 Dec 2026 (other fixed first tokens, mixed calibration, chat templates)

- Predictions were written in FROZEN_PREDICTIONS_Rev8_9Dec2026.md before the first kernel was pushed.
- Code: FINAL_PAPER/4_Code/make_rev8.py builds final_x12.py from final_x9.py.
- One change after launch (05:04, 9 Dec): the Qwen2.5-1.5B-Instruct kernel failed in its smoke pass (an assertion on
  attention probabilities under fp16). make_rev8.py gained a `sink_fp32` option, which runs only the attention-sink
  diagnostic pass in fp32; it is switched on for that one model. The other kernels were already running with the first
  version, which is identical for them (the option is off). Quantization and FLORES evaluation code did not change.
- Scorer: ../analysis_rev8_first_token_mixed_chat.py (writes .txt/.json next to itself).
- Appendix tables: ../make_table_first_token_mixed_chat.py writes 1_Paper_LaTeX/ACL_8page_Dec/tab_first_token_mixed_chat.tex.
- Scoring (all three base models in): P1 holds on Llama-3.2-1B but fails on Llama-3.2-3B ("The" is worse than omit);
  P2 holds only formally (Spearman 0.07 > 0 over 8 token-model pairs; no real relation); P3 and P4 fail on both Llama models;
  P5 holds (Qwen chat calibration best, but not significantly better than keep).
