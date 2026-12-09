# Rev8 predictions — written 2026-12-08 22:50 UTC, BEFORE any Rev8 kernel was pushed

Code: FINAL_PAPER/4_Code/make_rev8.py -> final_x12.py. Recipe for every GPTQ job: English calibration, 160 x 512 tokens,
damping 0.01, 4-bit, group 128, asymmetric, no act-order, draw 0. D = FLORES damage (%), mean over 21 languages.
"With the token" = start token before every passage (deployment for native models). "Without" = no start token.

## E30 first-token identity (Llama-3.2-1B, Llama-3.2-3B, Gemma-2-2B)
Variants: omit (mid), keep (bos), newline (alt), "." (altP), "The" (altW), one random lower-case word token (altR, seed 12).
Recovery share of a variant x = (D_omit - D_x) / (D_omit - D_keep), with the token.

- P1. In both Llama models every fixed ordinary first token has lower D than omit, and none has lower D than keep.
- P2. Across the four ordinary first tokens and the models (E33 cosine), recovery share rises with the cosine between the
  token's position-0 activation and the start token's (mean over decoder linears): Spearman rho > 0 over all
  token-model pairs. Reason: GPTQ protects the direction it sees at position 0; protection carries over to the
  deployment direction s only as far as the two directions agree.
- No prediction for Gemma (its start-token effect is small, 21% of the script gap).

## E31 mixed calibration (same three models)
mix0.1 / mix0.5: 10% / 50% of the windows begin with the start token, the rest do not.

- P3. With the token, mix0.1 and mix0.5 each recover at least 80% of keep's benefit on both Llama models.
  Reason: the start-token term enters as 1/(1 + c kappa_q) with first-step n kappa of 5.2e4 to 8.7e5 at the layer-1 MLP output
  of the base models (paper, Deletion in general), so dividing c by 10 or 2 changes the protection little.
- P4. Without the token, mix0.5 and mix0.1 have less than one tenth of keep's damage on both Llama models
  (keep without the token: +274 to +298 points), because ordinary first tokens are also in calibration.

## E32 instruct models with chat templates (Llama-3.2-1B-Instruct; Qwen2.5-1.5B-Instruct)
Variants: omit, keep (BOS only / Qwen: <|endoftext|>), delete (Llama only), chat (chat-template prefix of a user turn).
New evaluation: FLORES passages inside a user turn of the chat template, passage tokens only.

- P5. Qwen2.5-1.5B-Instruct, chat-template evaluation: chat calibration has lower D than both omit and keep.
- P6. Llama-3.2-1B-Instruct: no directional prediction (deletion was best there under start-token evaluation);
  we report all four calibrations under all three evaluations.

## E33 diagnostic
Cosine and norm ratio of position-0 linear inputs (first token x vs start token), unquantized models. No prediction
beyond P2; reported as measured.

Scoring script will be written after the results arrive and will apply these definitions unchanged.
