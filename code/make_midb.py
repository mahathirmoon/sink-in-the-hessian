# midB replication on Llama-3.2-3B (X1 engine, unchanged). Jobs: mid (anchor, must reproduce main grid), midB, bos-1.
import json, os
SP = "<LOCAL>"
eng = open(SP + "final_x1.py", encoding="utf-8").read()
J = [["EN", 0.01, f, 0] for f in ["mid", "midB", "bos-1"]]
models = [dict(name="unsloth/Llama-3.2-3B", tag="Llama-3.2-3B-x1", half=True, bs=4, gptq_chunk=3, jobs=J, bele_scope=[])]
d, kid = "x-midb-llama3b", "ACCOUNT/gptq-x1-midb-llama3b"
os.makedirs(SP + d, exist_ok=True)
assert eng.count("MODELS = MODELS_HERE") == 1
open(SP + d + "/run.py", "w", encoding="utf-8").write(eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr(models)))
json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
               is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
               kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
print(d, kid, models[0]["tag"], [j[2] for j in J])
