"""Third batch (29 Nov 2026): does the capped sink row also work outside Llama?
Uses final_x9.py unchanged (built by make_rev2.py). Formats with the start token in every window:
bos (full sink row), bos-1 (removed), bosA0.25 (quarter weight), bosC4 (row norms capped at min(p99.9, 4 x median)),
in two settings (asymmetric, asymmetric + act-order), with held-out Wikipedia evaluation.
  C1  Qwen3-1.7B-Base   (a model where keeping the sink is better)          -> ACCOUNT
  C2  OLMo-2-0425-1B    (a model where removal was slightly better, asym)   -> ACCOUNT
bos / bos-1 repeat earlier runs and serve as bit-identical anchors."""
import ast, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
x9 = open(os.path.join(HERE, "final_x9.py"), encoding="utf-8").read()
F = ["bos", "bos-1", "bosA0.25", "bosC4"]
J = lambda fs, qcs: [["EN", 0.01, f, 0, q] for q in qcs for f in fs]
HL = dict(heldout_wiki=16, heldout_langs=["en", "bn", "hi", "ta", "th", "ru", "zh", "sw"])
K = {
    "rev3-cap-qwen17": ("ACCOUNT/gptq-rev3-cap-qwen17", dict(name="Qwen/Qwen3-1.7B-Base", half=False, bs=8, gptq_chunk=6), "Qwen3-1.7B-x9c"),
    "rev3-cap-olmo2": ("ACCOUNT/gptq-rev3-cap-olmo2", dict(name="allenai/OLMo-2-0425-1B", half=False, bs=8, gptq_chunk=12), "OLMo-2-1B-x9c"),
}
for d, (kid, base, tag) in K.items():
    mc = dict(base, tag=tag, jobs=J(F, ["asym", "asym_act"]), bele_scope=[], **HL)
    src = x9.replace("MODELS = MODELS_HERE", "MODELS = " + repr([mc]))
    assert "MODELS_HERE" not in src
    ast.parse(src)
    os.makedirs(SP + d, exist_ok=True)
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script", is_private=True,
                   enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[],
                   machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, tag, len(mc["jobs"]), "jobs")
