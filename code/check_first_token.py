"""First-token checker: does GPTQ calibration begin the way deployment begins?

Usage
  python check_first_token.py --model meta-llama/Llama-3.2-1B --calib calib.json
  python check_first_token.py --model Qwen/Qwen3-1.7B            # deployment side only

--calib: a JSON file holding the calibration windows exactly as they will be passed to the quantizer, either
         [[token ids], ...] or [{"input_ids": [...], "attention_mask": [...]}, ...].

Reports
  1. Deployment: the first token the model's own tokenizer produces by default (and through its chat template, if any).
  2. Calibration: the share of windows whose first *real* token (after any left padding) is that token, and how many
     windows are left-padded (left padding breaks the "position 0 is the same in every window" premise).
  3. A verdict: MATCH, OMIT (deployment starts with a start token, calibration does not), or REVERSE (calibration has
     it, deployment does not).
Needs: pip install transformers (no model weights are downloaded, only the tokenizer).
"""
import argparse, json, sys


def deployment_first_tokens(tok):
    out = {}
    ids = tok("Hello world").input_ids                      # the tokenizer's default (add_special_tokens=True)
    out["plain"] = ids[0] if ids else None
    plain_no_special = tok("Hello world", add_special_tokens=False).input_ids
    out["plain_adds_start_token"] = bool(ids) and bool(plain_no_special) and ids[0] != plain_no_special[0]
    if getattr(tok, "chat_template", None):
        try:
            c = tok.apply_chat_template([{"role": "user", "content": "Hello world"}], tokenize=True,
                                        add_generation_prompt=True)
            c = c["input_ids"] if isinstance(c, dict) else c
            out["chat"] = c[0] if c else None
        except Exception as e:                               # some templates need extra fields
            out["chat"] = "error: %s" % e
    return out


def windows_from_file(path):
    data = json.load(open(path, encoding="utf-8"))
    wins = []
    for w in data:
        if isinstance(w, dict):
            ids, mask = list(w["input_ids"]), list(w.get("attention_mask") or [1] * len(w["input_ids"]))
        else:
            ids, mask = list(w), [1] * len(w)
        wins.append((ids, mask))
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    dep = deployment_first_tokens(tok)
    start = dep["plain"] if dep["plain_adds_start_token"] else None
    name = lambda i: "%s (%r)" % (i, tok.convert_ids_to_tokens(i)) if isinstance(i, int) else str(i)
    print("Model:", a.model)
    print("Deployment, plain tokenizer call: first token %s; adds a start token: %s"
          % (name(dep["plain"]), dep["plain_adds_start_token"]))
    if "chat" in dep:
        print("Deployment, chat template: first token %s" % name(dep["chat"]))
    if not a.calib:
        return 0
    wins = windows_from_file(a.calib)
    first, left_padded = [], 0
    for ids, mask in wins:
        k = next((j for j, m in enumerate(mask) if m), None)
        if k is None:
            continue
        left_padded += k > 0
        first.append(ids[k])
    n = len(first)
    ref = start if start is not None else tok.bos_token_id
    share = sum(f == ref for f in first) / n if (n and ref is not None) else 0.0
    print("Calibration: %d windows; first real token = %s in %.0f%%; left-padded windows: %d"
          % (n, name(ref), 100 * share, left_padded))
    if start is not None and share < 1.0:
        verdict = "OMIT: deployment always begins with the start token, but %.0f%% of calibration windows do not." \
                  % (100 * (1 - share))
    elif start is None and share > 0.0:
        verdict = "REVERSE: %.0f%% of calibration windows begin with a token that default deployment does not add." \
                  % (100 * share)
    else:
        verdict = "MATCH"
    if left_padded:
        verdict += " WARNING: %d windows are left-padded; position 0 then differs across windows." % left_padded
    print("Verdict:", verdict)
    return 0 if verdict == "MATCH" else 1


if __name__ == "__main__":
    sys.exit(main())
