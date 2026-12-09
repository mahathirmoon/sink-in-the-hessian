# E29 frozen predictions (written 9 Dec 2026, BEFORE the run was pushed; not edited afterwards)

Question: why does keeping the start token look catastrophic under the standard WikiText-2 evaluation (windows without
the start token), while it is the best choice when every window begins with the start token?

Interpretation to test: GPTQ protects only the first-token direction its calibration shows. With *keep*, it protects the
start-token activation s. Without the start token at evaluation, position 0 holds an ordinary token whose activation s'
(also sink-like) was never shown to GPTQ under *keep*, so error lands there. With *omit*, calibration windows begin with
ordinary tokens, so directions like s' are shown.

Setup: base Llama-3.2-1B, textbook GPTQ (same code as E24), our 160 x 512 English Wikipedia windows, d = 0.01, 4-bit,
group 128. Formats: omit (windows without start token), keep (start token at position 0), delete (keep, with position
0 left out of the Hessian). Two settings: asymmetric without act-order; symmetric with act-order.
Probe vectors are taken from the unquantized model (inputs of every decoder linear):
- s: position 0 of the start token;
- s': position 0 of the first tokens of WikiText-2 test windows 1-32 of the standard protocol (no start token);
- body: 128 later positions of start-token windows.
Metric: relative error ||(W_q - W) v|| / ||W v||, averaged over linears (and over vectors for s' and body).

Predictions (primary: mean over all linears):
- P1. s' error is larger under keep than under omit, in both settings.
- P2. s error is smaller under keep than under omit and than under delete, in both settings (replicates E12).
- P3. Body error differs by less than 15% between keep and omit in both settings (the effect is specific to position 0).
- No prediction for delete on s' (exploratory).
If P1 fails, the paper describes the reverse mismatch only as an observation, not as explained.
