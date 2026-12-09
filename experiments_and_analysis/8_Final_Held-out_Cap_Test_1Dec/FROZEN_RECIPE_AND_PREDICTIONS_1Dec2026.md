# Frozen recipe and predictions: written 1 December 2026, BEFORE the held-out cap runs were pushed

This file was written before any result of these runs existed. It is not edited afterwards.
If a prediction fails, the paper reports the failure as it is.

## The recipe being tested (fixed here)

1. Calibrate GPTQ with the start token in every window.
2. Build two candidates:
   - **full**: the start-token row is kept as is.
   - **capped**: every calibration row's norm is capped at min(p99.9, 4 × median) of its batch
     (format `bosC4`, the same code as experiments E19/E20).
3. Pick the candidate with the lower English WikiText-2 perplexity, measured with the start token.
4. Never delete the start-token row.

## Held-out models and cells (no earlier cap run on these models)

| Model | Settings | Already known (29 Nov) | New run |
|---|---|---|---|
| SmolLM2-1.7B | asymmetric; asymmetric + act-order | full, removed | full (anchor) + capped |
| Granite-3.3-2B-base (fp32, logits_scaling fixed) | asymmetric; asymmetric + act-order | full, removed | full (anchor) + capped |

Everything else is fixed as in E18: English calibration, 160 × 512 tokens, damping 0.01, 4-bit, group 128,
FLORES-200 21 languages, held-out Wikipedia (8 languages × 16 windows).
OLMo-2-1B is **not** part of this test: its cap run (E20) was done after its rule result was seen.

## Predictions (primary metric: mean D over 21 FLORES languages; 95% two-level paired bootstrap)

- **P1.** Capped has lower D than removed in each of the 4 cells.
- **P2.** In each cell, the recipe's choice is not significantly worse than the best of {full, capped, removed}
  (the 95% CI of chosen − best includes 0 or lies below it). The mean loss over the 4 cells is ≤ 0.5 D points.
- **P3.** Granite, asymmetric + act-order: capped stays far from the removal catastrophe
  (capped D < 20, against removed 83.62).

## Secondary (reported, not a pass/fail criterion)
Held-out Wikipedia damage and Bangla damage for the same choices.

## Anchor check
The re-run `full` cells must reproduce the 29 Nov `full` values (same code, same seed).
If they do not, the new cells are compared only with the re-run anchors, and this is stated.
