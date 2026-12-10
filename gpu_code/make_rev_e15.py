"""E15: the real GPTQModel toolkit end-to-end (reviewer response, 25 Nov 2026).
run.py = final_resident.py (data, FLORES passages, eval_nll, rtn: unchanged) with main() replaced:
  for Llama-3.2-1B and Llama-3.2-1B-Instruct: base, our RTN, and GPTQModel quantisations
  {asym no act-order, asym desc_act} x {calibration: start token ditched (mid), start token (bos)} x exclude_attention_sinks {off, on}
  on the same 160 English Wikipedia windows (sample set 0) as every other experiment; evaluated with the same FLORES BPB code."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
src = open(os.path.join(HERE, "final", "final_resident.py"), encoding="utf-8").read()
assert src.count("MODELS = MODELS_HERE") == 1 and src.count('if __name__ == "__main__":\n    main()') == 1
src = src.replace("MODELS = MODELS_HERE", "MODELS = []")
src = src.replace('if __name__ == "__main__":\n    main()', r'''
# =============================================================================== E15 (GPTQModel end-to-end)
def install_gptqmodel():
    t = time.time()
    env = dict(os.environ, BUILD_CUDA_EXT="0", GPTQMODEL_BUILD_CUDA_EXT="0")
    for spec in (["gptqmodel"], ["git+https://github.com/ModelCloud/GPTQModel.git"]):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "--no-build-isolation"] + spec, env=env,
                           capture_output=True, text=True)
        log("pip", spec, "rc", r.returncode, "|", (r.stdout + r.stderr)[-600:].replace("\n", " "))
        try:
            import importlib, dataclasses
            for m in [k for k in list(sys.modules) if k.startswith("gptqmodel")]:
                del sys.modules[m]
            gm = importlib.import_module("gptqmodel")
            try:
                from gptqmodel.quantization.config import GPTQConfig as qc
            except Exception:
                qc = gm.QuantizeConfig
            gm.E15_QC = qc
            fields = {f.name for f in dataclasses.fields(qc)}
            log("gptqmodel", getattr(gm, "__version__", "?"), "has exclude_attention_sinks:", "exclude_attention_sinks" in fields,
                "| fields", sorted(fields)[:60], "| install s", round(time.time() - t))
            cc = getattr(gm, "CalibrationConfig", None)
            gm.E15_CC = cc if cc is not None and "exclude_attention_sinks" in {f.name for f in dataclasses.fields(cc)} else None
            log("CalibrationConfig with exclude_attention_sinks:", gm.E15_CC is not None)
            if gm.E15_CC is not None or "exclude_attention_sinks" in fields:
                return gm, fields
        except Exception as e:
            log("import failed", repr(e)[:400])
    raise RuntimeError("no GPTQModel with exclude_attention_sinks")


def ensure_torch():
    """GPTQModel refuses torch < 2.13 (CVE-2025-3000). Upgrade torch once and restart this script in a fresh process."""
    from packaging import version
    if version.parse(torch.__version__.split("+")[0]) >= version.parse("2.13.0"):
        return
    if os.environ.get("E15_TORCH_UPGRADED") == "1":
        raise RuntimeError("torch still < 2.13 after upgrade: " + torch.__version__)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "torch>=2.13", "torchvision", "torchaudio", "transformers", "accelerate"],
                       capture_output=True, text=True)
    log("torch upgrade rc", r.returncode, (r.stdout + r.stderr)[-500:].replace(chr(10), " "))
    os.environ["E15_TORCH_UPGRADED"] = "1"
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable] + sys.argv)


def e15_main():
    ensure_torch()
    t_start = time.time()
    cfg = dict(CFG)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    dev = "cuda"
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "transformers", transformers.__version__)
    gm, fields = install_gptqmodel()
    core = cfg["core"]
    NAMES = [("unsloth/Llama-3.2-1B", "Llama-3.2-1B"), ("unsloth/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct")]
    tok = AutoTokenizer.from_pretrained(NAMES[0][0])
    texts_cal, passages, extra = {}, {}, []
    for l in core + cfg["extra"]:               # same data preparation and passage selection as the main grid
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * 3
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])
            p, q = load_bele(cfg["bele"][l])
        except Exception as e:
            if l in core:
                raise
            log("dropping language", l, repr(e)[:200])
            continue
        texts_cal[l], passages[l] = used, p
        if l not in core:
            extra.append(l)
    langs = core + extra
    common = sorted(set.intersection(*[set(passages[l]) for l in langs]))
    random.Random(0).shuffle(common)
    links = common[:cfg["n_eval"]]
    smoke = os.environ.get("E15_SMOKE") == "1"
    for name, mtag in NAMES:
        tok = AutoTokenizer.from_pretrained(name)
        start_id = tok.bos_token_id
        assert start_id == 128000, start_id
        mid = token_windows(tok, texts_cal["en"], cfg["n_en"], cfg["seq_len"])[0]
        bos = [[start_id] + w[:-1] for w in mid]
        texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]
                 for l in langs}
        enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
        if smoke:
            enc = {l: enc[l][:3] for l in core}
            mid, bos = mid[:8], bos[:8]
        nbytes = {l: [len(t.encode("utf-8")) for t in texts[l]] for l in langs}
        res = dict(model=name, langs=list(enc), bytes=nbytes, calib_first_ids={"mid": mid[0][:4], "bos": bos[0][:4]},
                   gptqmodel_version=getattr(gm, "__version__", "?"), nll_bits={}, timing={}, partial=True, quant={})
        out = "results_%s-x9.json" % mtag

        def evaluate(model, key):
            t = time.time()
            r = eval_nll(model, enc, start_id, dev, cfg, amp=True)
            assert all(np.isfinite(r[l]).all() for l in r), key
            res["nll_bits"][key] = {l: r[l].tolist() for l in r}
            if key != "base":
                D = [100 * (sum(res["nll_bits"][key][l]) / sum(res["nll_bits"]["base"][l]) - 1) for l in r]
                log(mtag, "%-40s mean D %.2f | bn %.2f | %ds" % (key, np.mean(D), D[list(r).index("bn")], time.time() - t))
            res["timing"][key] = time.time() - t
            json.dump(res, open(out, "w"))

        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
        evaluate(m, "base")
        with torch.no_grad():
            for layer in m.model.layers:
                for mod in layer.modules():
                    if isinstance(mod, nn.Linear):
                        mod.weight.data.copy_(rtn(mod.weight.data.float(), 4, 128, sym=False).to(mod.weight.dtype))
        evaluate(m, "rtn")
        del m; gc.collect(); torch.cuda.empty_cache()
        settings = [("asym", dict(desc_act=False)), ("asym_act", dict(desc_act=True))]
        for sname, sk in settings:
            for cname, cal in (("mid", mid), ("bos", bos)):
                for excl in (False, True):
                    key = "gptqmodel|%s|%s|%s" % (sname, cname, "exclude" if excl else "keep")
                    kw = dict(bits=4, group_size=128, sym=False, damp_percent=0.01, **sk)
                    if gm.E15_CC is None:
                        kw["exclude_attention_sinks"] = excl
                    kw = {k_: v_ for k_, v_ in kw.items() if k_ in fields}
                    if "act_group_aware" in fields:
                        kw["act_group_aware"] = False
                    t = time.time()
                    qc = gm.E15_QC(**kw)
                    qm = gm.GPTQModel.load(name, quantize_config=qc)
                    calib = [dict(input_ids=w, attention_mask=[1] * len(w)) for w in cal]
                    if gm.E15_CC is not None:
                        qm.quantize(gm.E15_CC(dataset=calib, batch_size=4, exclude_attention_sinks=excl))
                    else:
                        qm.quantize(calib, batch_size=4)
                    d = "/tmp/q_%s_%d" % (mtag, len(res["nll_bits"]))
                    qm.save(d)
                    del qm; gc.collect(); torch.cuda.empty_cache()
                    res["quant"][key] = dict(config=kw, seconds=time.time() - t)
                    lm = gm.GPTQModel.load(d, backend=gm.BACKEND.TORCH)
                    model = getattr(lm, "model", lm)
                    evaluate(model, key)
                    del lm, model; gc.collect(); torch.cuda.empty_cache()
                    shutil.rmtree(d, ignore_errors=True)
                    if smoke:
                        break
                if smoke:
                    break
            if smoke:
                break
        res["partial"] = False
        json.dump(res, open(out, "w"))
        log(mtag, "DONE", round(time.time() - t_start), "s")
        if smoke:
            break
    log("ALL DONE", round(time.time() - t_start), "s")


if __name__ == "__main__":
    e15_main()
''')
for d, kid, smoke in (("rev-gptqmodel-smoke", "ACCOUNT/gptq-rev-gptqmodel-smoke", True), ("rev-gptqmodel-e2e", "ACCOUNT/gptq-rev-gptqmodel-end-to-end", False)):
    os.makedirs(SP + d, exist_ok=True)
    s = src.replace('if __name__ == "__main__":\n    e15_main()', 'if __name__ == "__main__":\n    os.environ["E15_SMOKE"] = "%d"\n    e15_main()' % smoke)
    open(SP + d + "/run.py", "w", encoding="utf-8").write(s)
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script",
                   is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                   kernel_sources=[], machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid)
