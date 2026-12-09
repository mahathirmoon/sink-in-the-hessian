import sys

s = open("kernel19/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# Experiment E10: sink-aware calibration. Leaving the attention-sink tokens (first tokens of every calibration window,\n"
     "# which carry massive activations) out of the GPTQ calibration statistics. English-only and balanced 21-language\n"
     "# calibration, sequential GPTQ, 21 languages BPB, Belebele, per-position WikiText-2.\n" + s)
s = s.replace("import os", "import os\nos.environ.setdefault(\"PYTORCH_CUDA_ALLOC_CONF\", \"expandable_segments:True\")\nimport os", 1)
rep('''    models=[
        dict(name="unsloth/Llama-3.2-1B", tag="L1B-len512", seq_len=512, n_en=160,
             jobs=[["EN", 0.01, 0], ["EN", 0.1, 0], ["EN", 0.01, 2], ["EN", 0.01, 3]]),
        dict(name="unsloth/Llama-3.2-1B", tag="L1B-len2048", seq_len=2048, n_en=40, bs=4,
             jobs=[["EN", 0.01, 0], ["EN", 0.1, 0]]),
    ],''', '''    models=MODELS,''')
rep('''CFG = dict(''', '''# job kinds: 0 standard, 3 first 4 tokens of every window left out, 4 first token left out,
# 5 tokens whose input norm exceeds 10x the batch median left out (position-free outlier rule)
MODELS = MODELS_HERE
CFG = dict(''')
rep('''    return "%s|%g%s" % (j[0], j[1], {0: "", 1: "|act", 2: "|reference", 3: "|nosink"}[j[2]])''',
    '''    return "%s|%g%s" % (j[0], j[1], {0: "", 1: "|act", 2: "|reference", 3: "|nosink", 4: "|nosink1", 5: "|outlier"}[j[2]])''')
rep('''                            if jobs[j][2] == 3:          # leave the first 4 tokens of every window (attention sinks) out
                                X = X[:, 4:]
                            acc[s].add(X.reshape(-1, X.shape[-1]))''', '''                            if jobs[j][2] == 3:          # leave the first 4 tokens of every window (attention sinks) out
                                X = X[:, 4:]
                            elif jobs[j][2] == 4:
                                X = X[:, 1:]
                            elif jobs[j][2] == 5:
                                nr = X.norm(dim=-1)
                                X = X[nr <= 10 * nr.median()].unsqueeze(0)
                            acc[s].add(X.reshape(-1, X.shape[-1]))''')
# all calibration languages again (D1 used English only)
rep('''    windows = {}
    SL, NE = mc.get("seq_len", cfg["seq_len"]), mc.get("n_en", cfg["n_en"])
    try:
        windows["en"], _ = token_windows(tok, texts_cal["en"], NE, SL)
    except RuntimeError:
        windows["en"], _ = token_windows(tok, wiki_texts("en"), NE, SL)
    cfg = dict(cfg, n_en=NE, bs=mc.get("bs", cfg["bs"]))
    log(tag, "English calibration", len(windows["en"]), "x", len(windows["en"][0]))''', '''    windows = {}
    for l in langs:
        need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])''')
# Belebele on every variant
rep("    bele_scope=[],", "    bele_scope=\"all\",")
rep("n_eval=100, n_eval_extra=60, n_bele=0,", "n_eval=100, n_eval_extra=60, n_bele=100,")
rep('''            if key in cfg["bele_scope"]:''', '''            if cfg["bele_scope"] == "all" or key in cfg["bele_scope"]:''')
open(sys.argv[1], "w", encoding="utf-8").write(s)
print("ok")
