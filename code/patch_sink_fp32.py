"""25 Nov: for fp16 models the eager attention used only by the attention-sink diagnostic (d4) computes q.k^T in fp16,
which overflowed to NaN on Qwen2.5 (start-token norm ~4000). This wraps the model module's eager_attention_forward so
that pass runs in fp32 (the normal evaluation uses sdpa and is untouched). Applied to the given run.py files."""
import sys
OLD = '''        cfgs = _x6_cfgs()
        impl0 = [c._attn_implementation for c in cfgs]
        nL = len(layers)'''
NEW = '''        cfgs = _x6_cfgs()
        if half:                                    # fp16 model: run the eager sink pass in fp32 (q.k^T overflow)
            _m = sys.modules[type(layers[0].self_attn).__module__]
            if hasattr(_m, "eager_attention_forward") and not getattr(_m, "_x6_fp32", False):
                _orig_eager = _m.eager_attention_forward

                def _eager32(module, query, key, value, *a, **kw):
                    o, w = _orig_eager(module, query.float(), key.float(), value.float(), *a, **kw)
                    return o.to(query.dtype), w
                _m.eager_attention_forward = _eager32
                _m._x6_fp32 = True
                log(tag, "X6: eager attention of the sink pass runs in fp32 (half model)")
        impl0 = [c._attn_implementation for c in cfgs]
        nL = len(layers)'''
for f in sys.argv[1:]:
    s = open(f, encoding="utf-8").read()
    assert s.count(OLD) == 1, f
    s = s.replace(OLD, NEW)
    assert "import os, sys" in s
    open(f, "w", encoding="utf-8").write(s)
    print("patched", f)
