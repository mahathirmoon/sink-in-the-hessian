# midB replication on Llama-3.1-8B (stream X1 engine). Jobs: mid (anchor, must reproduce s1), midB, bos-1. No RTN/Belebele.
import json, os
SP = "<LOCAL>"
eng = open(SP + "final_stream_x1.py", encoding="utf-8").read()
M = dict(name="unsloth/Meta-Llama-3.1-8B", tag="Llama-3.1-8B-x1", jobs=[["EN", 0.01, f, 0] for f in ["mid", "midB", "bos-1"]],
         rtn=False, bele_scope=[])
d, kid = "x-midb-llama8b", "ACCOUNT/gptq-x1-midb-llama8b"
os.makedirs(SP + d, exist_ok=True)
assert eng.count("MODEL = MODEL_HERE") == 1
open(SP + d + "/run.py", "w", encoding="utf-8").write(eng.replace("MODEL = MODEL_HERE", "MODEL = " + repr(M)))
json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
               is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
               kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
print(d, kid, M["tag"], [j[2] for j in M["jobs"]])
