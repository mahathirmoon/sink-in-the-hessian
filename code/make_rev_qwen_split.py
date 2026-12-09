"""Qwen2.5-1.5B-Instruct re-run (25 Nov): fp16 made the eager attention-sink pass overflow (NaN, caught by the smoke
assert), so the model runs in fp32 as all other <=1.7B models did; to fit T4 memory the 4 quantisation settings are
split into 4 kernels of 5 jobs each (x8 engine unchanged)."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
eng = open(os.path.join(HERE, "final_x8.py"), encoding="utf-8").read()
F8 = ["mid", "bos", "bos-1", "midB", "midA0.25"]
for d, qc, tag, extra in [("rev-inst-qwen15-q1-asym", "asym", "Qwen2.5-1.5B-Instruct-x8a", {}),
                          ("rev-inst-qwen15-q2-asymact", "asym_act", "Qwen2.5-1.5B-Instruct-x8c", {}),
                          ("rev-inst-qwen15-q3-sym", "sym", "Qwen2.5-1.5B-Instruct-x8b", dict(rtn_sym=True)),
                          ("rev-inst-qwen15-q4-symact", "sym_act", "Qwen2.5-1.5B-Instruct-x8d", dict(rtn_sym=True))]:
    mc = dict(name="Qwen/Qwen2.5-1.5B-Instruct", half=False, bs=8, gptq_chunk=5, tag=tag,
              jobs=[["EN", 0.01, f, 0, qc] for f in F8], bele_scope=[], translate=True, **extra)
    os.makedirs(SP + d, exist_ok=True)
    src = eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr([mc]))
    assert "MODELS_HERE" not in src
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    kid = "ACCOUNT/gptq-" + d
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                   kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, tag)
