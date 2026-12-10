s = open("kernel14/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# Experiment M2: the standard GPTQ calibration recipe (128 x 2048 tokens of English C4, 4x the tokens used elsewhere).\n"
     "# Does more English data remove the harm (estimation error) or not (language shift)? Damping 0.01 / 0.1,\n"
     "# Ledoit-Wolf block shrinkage and held-out selection. Sequential GPTQ, 21 languages BPB + WikiText-2.\n" + s)
rep('''    jobs=[["EN", "d", 0.01], ["EN", "d", 0.1], ["EN", "lwtok", 0], ["EN", "lwblk", 0], ["EN", "cv", 0],
          ["BAL21", "d", 0.01], ["BAL21", "lwblk", 0]],''', '''    jobs=[["ENC4", "d", 0.01], ["ENC4", "d", 0.1], ["ENC4", "lwblk", 0], ["ENC4", "cv", 0]],
    c4_n=128, c4_len=2048,''')
rep("n_bele=0, bs=8, eval_bs=16, tok_budget=12000,", "n_bele=0, bs=2, eval_bs=16, tok_budget=12000,")
rep('''    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core])}''',
    '''    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core]),
            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])])}''')
rep('''def load_bele(code):''', '''def c4_texts():
    from datasets import load_dataset
    for ex in load_dataset("allenai/c4", "en", split="train", streaming=True):
        yield unicodedata.normalize("NFC", ex["text"]).strip()


def load_bele(code):''')
rep('''    texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]''',
    '''    windows["c4"], _ = token_windows(tok, c4_texts(), cfg["c4_n"], cfg["c4_len"])
    log(tag, "C4 calibration windows", len(windows["c4"]), "x", len(windows["c4"][0]))
    texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]''')
open("kernel18/run.py", "w", encoding="utf-8").write(s)
print("ok")
