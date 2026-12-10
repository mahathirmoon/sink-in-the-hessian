# SparseGPT per-matrix fix (X2s). The first X2 runs pruned q|k|v and gate|up as ONE stacked matrix, so the 50%-per-block
# threshold was shared across matrices (v_proj over-pruned, k_proj under-pruned). IST-DASLab SparseGPT prunes every
# nn.Linear on its own. This generator patches final_x2.py -> final_x2s.py:
#   * sgpt_b runs on each matrix of a site separately (same Hessian: the matrices of a site share their input);
#   * 50% sparsity is asserted and logged PER MATRIX;
#   * the in-run reference check (IST-DASLab code) also runs per matrix.
# GPTQ, Wanda, AWQ and RTN code paths are unchanged (GPTQ rows are independent, so stacking does not change GPTQ).
# Kernels: only the 4 SparseGPT jobs (EN/BAL21 x mid/bos) + the GPTQ EN-mid anchor (must reproduce the main grid bit-exactly).
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
eng = open(os.path.join(HERE, "final_x2.py"), encoding="utf-8").read()


def rep(s, a, b):
    assert s.count(a) == 1, a[:80]
    return s.replace(a, b)


eng = rep(eng, '''                        else:
                            Wp = sgpt_b(Wst, Hc, 0.5, group)
                            for k, j in enumerate(jj):
                                z = float((Wp[k] == 0).float().mean())
                                assert 0.499 <= z <= 0.51, ("sparsegpt sparsity", z)
                                store[j][s] = pack_sparse(Wp[k])
                                if j == j_ref and s in ref:
                                    Cr = ref.pop(s)
                                    R0 = reference_sgpt(Wst, Cr, jobs[j][1])''',
'''                        else:
                            # SparseGPT prunes every nn.Linear on its own (IST-DASLab): per-matrix 50% blocks, shared Hessian
                            mrows = [W[name].shape[0] for name in SITE_MATS[s]]
                            Wp = torch.cat([sgpt_b(Wm, Hc, 0.5, group) for Wm in torch.split(Wst, mrows, 0)], 1)
                            for k, j in enumerate(jj):
                                zs = [float((P == 0).float().mean()) for P in torch.split(Wp[k], mrows, 0)]
                                assert all(0.499 <= z <= 0.51 for z in zs), ("sparsegpt per-matrix sparsity", s, zs)
                                log(tag, phase, "SparseGPT per-matrix sparsity layer", li, "job", j, "site", s,
                                    " ".join("%s=%.4f" % (nm, z) for nm, z in zip(SITE_MATS[s], zs)))
                                store[j][s] = pack_sparse(Wp[k])
                                if j == j_ref and s in ref:
                                    Cr = ref.pop(s)
                                    R0 = torch.cat([reference_sgpt(Wm, Cr, jobs[j][1]) for Wm in torch.split(Wst, mrows, 0)], 0)''')
open(os.path.join(HERE, "final_x2s.py"), "w", encoding="utf-8").write(eng)

J = [["EN", 0.01, "mid", 0, "gptq"]] + [[c, 0.01, f, 0, "sgpt"] for c in ["EN", "BAL21"] for f in ["mid", "bos"]]
K = {"x2s-llama1b": ("ACCOUNT/gptq-x2s-sgpt-llama1b", dict(name="unsloth/Llama-3.2-1B", tag="Llama-3.2-1B-x2s", half=False, bs=8,
                                                              gptq_chunk=12, jobs=J, bele_scope=[], baselines=False)),
     "x2s-qwen17": ("ACCOUNT/gptq-x2s-sgpt-qwen17", dict(name="Qwen/Qwen3-1.7B-Base", tag="Qwen3-1.7B-x2s", half=False, bs=8,
                                                           gptq_chunk=6, jobs=J, bele_scope=[], baselines=False))}
for d, (kid, mc) in K.items():
    os.makedirs(SP + d, exist_ok=True)
    src = eng.replace("MODELS = MODELS_HERE", "MODELS = " + repr([mc])).replace("SMOKE_ONLY = SMOKE_ONLY_HERE", "SMOKE_ONLY = False")
    assert "MODELS_HERE" not in src and "SMOKE_ONLY_HERE" not in src
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                   kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, mc["tag"], [tuple(j) for j in mc["jobs"]])
