"""Run plan for the final pipeline. Each entry = one Kaggle kernel."""
GRID = [["EN", 0.01, "mid", 0], ["EN", 0.1, "mid", 0], ["EN", 0.01, "bos", 0], ["EN", 0.1, "bos", 0],
        ["BAL21", 0.01, "mid", 0], ["BAL21", 0.1, "mid", 0], ["BAL21", 0.01, "bos", 0], ["BAL21", 0.1, "bos", 0],
        ["EN", 0.01, "mid", 1], ["EN", 0.01, "mid", 2], ["BAL21", 0.1, "bos", 1], ["BAL21", 0.1, "bos", 2]]
C4 = [["ENC4", 0.01, "bos", 0]]
KEY = ["base", "rtn", "gptq|EN|0.01|mid|d0", "gptq|EN|0.1|bos|d0", "gptq|BAL21|0.1|bos|d0"]


def res(name, tag, half, bs, chunk, bele):
    # the 12-cell grid in two halves (6 jobs each) to keep RAM and disk small; RTN and the base model are re-evaluated in each
    return [dict(name=name, tag=tag + "-A", half=half, bs=bs, gptq_chunk=chunk, jobs=GRID[:6], bele_scope=KEY if bele else []),
            dict(name=name, tag=tag + "-B", half=half, bs=bs, gptq_chunk=chunk, jobs=GRID[6:], bele_scope=KEY[:2] + KEY[4:] if bele else []),
            dict(name=name, tag=tag + "-c4", half=half, bs=2, gptq_chunk=1, jobs=C4, bele_scope=[])]


RESIDENT = {
    "fin-r1-small": res("Qwen/Qwen3-0.6B-Base", "Qwen3-0.6B", False, 8, 12, False) + res("unsloth/Llama-3.2-1B", "Llama-3.2-1B", False, 8, 12, False),
    "fin-r2-qwen17": res("Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B", False, 8, 6, False),
    "fin-r3-gemma2": res("unsloth/gemma-2-2b", "Gemma-2-2B", True, 4, 3, False),
    "fin-r4-llama3b": res("unsloth/Llama-3.2-3B", "Llama-3.2-3B", True, 4, 3, True),
    "fin-r5-qwen4b": res("Qwen/Qwen3-4B-Base", "Qwen3-4B", True, 4, 3, True),
}
EN4, BAL4, SEEDS = GRID[0:4], GRID[4:8], GRID[8:12]
STREAM = {
    "fin-s1-llama8b-en": dict(name="unsloth/Meta-Llama-3.1-8B", tag="Llama-3.1-8B-A", jobs=EN4, rtn=True, bele_scope=KEY),
    "fin-s2-llama8b-bal": dict(name="unsloth/Meta-Llama-3.1-8B", tag="Llama-3.1-8B-B", jobs=BAL4, rtn=False, bele_scope=["gptq|BAL21|0.1|bos|d0"]),
    "fin-s3-llama8b-seeds": dict(name="unsloth/Meta-Llama-3.1-8B", tag="Llama-3.1-8B-C", jobs=SEEDS, rtn=False, bele_scope=[]),
    "fin-s4-mistral-en": dict(name="mistralai/Mistral-7B-v0.1", tag="Mistral-7B-A", jobs=EN4, rtn=True, bele_scope=KEY),
    "fin-s5-mistral-bal": dict(name="mistralai/Mistral-7B-v0.1", tag="Mistral-7B-B", jobs=BAL4, rtn=False, bele_scope=["gptq|BAL21|0.1|bos|d0"]),
    "fin-s6-mistral-seeds": dict(name="mistralai/Mistral-7B-v0.1", tag="Mistral-7B-C", jobs=SEEDS, rtn=False, bele_scope=[]),
    "fin-s7-llama8b-inst": dict(name="unsloth/Meta-Llama-3.1-8B-Instruct", gptq="hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4",
                                tag="Llama-3.1-8B-Instruct", jobs=[["EN", 0.01, "mid", 0], ["BAL21", 0.1, "bos", 0]], rtn=True,
                                bele_scope=["base", "released", "rtn", "gptq|EN|0.01|mid|d0", "gptq|BAL21|0.1|bos|d0"], translate=True),
    "fin-s8-qwen25-inst": dict(name="Qwen/Qwen2.5-7B-Instruct", gptq="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
                               tag="Qwen2.5-7B-Instruct", jobs=[["EN", 0.01, "mid", 0], ["BAL21", 0.1, "bos", 0]], rtn=True,
                               bele_scope=["base", "released", "rtn", "gptq|EN|0.01|mid|d0", "gptq|BAL21|0.1|bos|d0"], translate=True),
}
