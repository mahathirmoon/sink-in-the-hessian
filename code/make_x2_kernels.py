import json, os
SP = "<LOCAL>"
eng = open(SP + "final_x2.py", encoding="utf-8").read()
J = [["EN", 0.01, "mid", 0, "gptq"], ["C4S", 0.01, "mid", 0, "gptq"], ["C4S", 0.01, "bos", 0, "gptq"]]
for c in ["EN", "BAL21"]:
    for f in ["mid", "bos"]:
        J += [[c, 0.01, f, 0, "sgpt"], [c, 0.0, f, 0, "awq"], [c, 0.0, f, 0, "wanda"]]
def m(name, tag, bs, chunk):
    return [dict(name=name, tag=tag + "-x2", half=False, bs=bs, gptq_chunk=chunk, jobs=J, bele_scope=[]),
            dict(name=name, tag=tag + "-x3c4", half=False, bs=2, gptq_chunk=1, jobs=[["ENC4", 0.01, "mid", 0, "gptq"]],
                 bele_scope=[], baselines=False)]
K = {"x2-smoke-llama1b": ("ACCOUNT/gptq-x2x3-smoke-llama1b", m("unsloth/Llama-3.2-1B", "Llama-3.2-1B", 8, 12), True),
     "x2-smoke-qwen17": ("ACCOUNT/gptq-x2x3-smoke-qwen17", m("Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B", 8, 6)[:1], True),
     "x2-llama1b": ("ACCOUNT/gptq-x2x3-llama1b", m("unsloth/Llama-3.2-1B", "Llama-3.2-1B", 8, 12), False),
     "x2-qwen17": ("ACCOUNT/gptq-x2x3-qwen17", m("Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B", 8, 6), False)}
for d, (kid, models, smoke) in K.items():
    os.makedirs(SP + d, exist_ok=True)
    src = eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr(models)).replace("SMOKE_ONLY = SMOKE_ONLY_HERE", "SMOKE_ONLY = %r" % smoke)
    assert "MODELS_HERE" not in src and "SMOKE_ONLY_HERE" not in src
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                   kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, [(x["tag"], len(x["jobs"])) for x in models], "smoke" if smoke else "FULL")
