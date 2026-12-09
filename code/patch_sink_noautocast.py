"""25 Nov: Qwen2.5 (start-token norm ~4000) overflowed in the attention-sink diagnostic because that pass ran under fp16
autocast even for fp32 models. The sink pass now runs without autocast (fp32 for fp32 models; fp16 models use the
fp32 eager wrapper of patch_sink_fp32.py). The normal evaluation is untouched."""
import sys
OLD = '''            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                model.model(input_ids=inp, attention_mask=att, use_cache=False)'''
NEW = '''            with torch.autocast("cuda", dtype=torch.float16, enabled=False):   # sink pass without autocast (overflow)
                model.model(input_ids=inp, attention_mask=att, use_cache=False)'''
for f in sys.argv[1:]:
    s = open(f, encoding="utf-8").read()
    assert s.count(OLD) == 1, (f, s.count(OLD))
    open(f, "w", encoding="utf-8").write(s.replace(OLD, NEW))
    print("patched", f)
