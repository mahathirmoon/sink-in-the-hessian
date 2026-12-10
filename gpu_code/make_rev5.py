"""Final held-out cap test (1 Dec 2026).
Recipe and predictions frozen BEFORE pushing in
3_Experiments_and_Analysis/8_Final_Held-out_Cap_Test_1Dec/FROZEN_RECIPE_AND_PREDICTIONS_1Dec2026.md
Formats (start token in every window): bos (full row; anchor, repeats the 29 Nov run) and bosC4 (row norms capped at
min(p99.9, 4 x median)), in two settings (asymmetric, asymmetric + act-order), held-out Wikipedia evaluation on.
  SmolLM2-1.7B      final_x9.py  unchanged (same engine and config as its E18 run)
  Granite-3.3-2B    final_x9g.py (logits_scaling fix, fp32), split by setting as in make_rev4.py"""
import ast, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
x9 = open(os.path.join(HERE, "final_x9.py"), encoding="utf-8").read()
x9g = open(os.path.join(HERE, "final_x9g.py"), encoding="utf-8").read()
F = ["bos", "bosC4"]
J = lambda qcs: [["EN", 0.01, f, 0, q] for q in qcs for f in F]
HL = dict(heldout_wiki=16, heldout_langs=["en", "bn", "hi", "ta", "th", "ru", "zh", "sw"])
SM = dict(name="HuggingFaceTB/SmolLM2-1.7B", half=False, bs=8, gptq_chunk=6)          # as in make_rev2.py
GR = dict(name="ibm-granite/granite-3.3-2b-base", half=False, bs=4, gptq_chunk=2)     # as in make_rev4.py
K = {
    "rev5-cap-smollm2": ("ACCOUNT/gptq-rev5-cap-smollm2", x9, SM, "SmolLM2-1.7B-x9c", ["asym", "asym_act"]),
    "rev5-cap-granite-asym": ("ACCOUNT/gptq-rev5-cap-granite-asym", x9g, GR, "Granite-3.3-2B-x9gc", ["asym"]),
    "rev5-cap-granite-act": ("ACCOUNT/gptq-rev5-cap-granite-act", x9g, GR, "Granite-3.3-2B-x9gd", ["asym_act"]),
}
for d, (kid, eng, base, tag, qcs) in K.items():
    mc = dict(base, tag=tag, jobs=J(qcs), bele_scope=[], **HL)
    src = eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr([mc]))
    assert "MODELS_HERE" not in src
    ast.parse(src)
    os.makedirs(SP + d, exist_ok=True)
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script", is_private=True,
                   enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[],
                   machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, tag, len(mc["jobs"]), "jobs")
