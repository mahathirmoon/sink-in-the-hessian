import json, os
SP = "<LOCAL>"
eng = open(SP + "final_x1.py", encoding="utf-8").read()
X1 = [["EN", 0.01, f, 0] for f in ["mid", "bos", "mid-1", "bos-1", "midB", "bosM", "alt"]]
X4 = [["EN", 0.01, "mid", 3], ["EN", 0.01, "mid", 4], ["BAL21", 0.1, "bos", 3], ["BAL21", 0.1, "bos", 4]]
def m(name, tag, half, bs, chunk, x1=True):
    out = [dict(name=name, tag=tag + "-x1", half=half, bs=bs, gptq_chunk=chunk, jobs=X1, bele_scope=[])] if x1 else []
    return out + [dict(name=name, tag=tag + "-x4", half=half, bs=bs, gptq_chunk=chunk, jobs=X4, bele_scope=[])]
K = {"x-small": ("ACCOUNT/gptq-x1x4-qwen06-llama1b",
                 m("Qwen/Qwen3-0.6B-Base", "Qwen3-0.6B", False, 8, 12) + m("unsloth/Llama-3.2-1B", "Llama-3.2-1B", False, 8, 12)),
     "x-qwen17": ("ACCOUNT/gptq-x1x4-qwen3-1-7b", m("Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B", False, 8, 6)),
     "x-gemma2": ("ACCOUNT/gptq-x1x4-gemma2-2b", m("unsloth/gemma-2-2b", "Gemma-2-2B", True, 4, 3))}
for d, (kid, models) in K.items():
    os.makedirs(SP + d, exist_ok=True)
    assert eng.count("MODELS = MODELS_HERE") == 1
    open(SP + d + "/run.py", "w", encoding="utf-8").write(eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr(models)))
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                   kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, [x["tag"] for x in models])
