#!/usr/bin/env python3
"""Rebuild every analysis output, table and figure of the paper from the raw results (CPU only, a few minutes).

    python reproduce.py               re-run all steps in a scratch copy and compare every output with the committed file
    python reproduce.py --quick       the same, without the slow numerical check of Proposition 1 (about 80 s)
    python reproduce.py --only make_paper_figures.py analysis_gptqmodel_conflict.py
                                      re-run some steps (and the steps they need)
    python reproduce.py --list        list the steps, what each one writes and where the paper uses it
    python reproduce.py --in-place    run inside the repository and overwrite the committed outputs (then: git diff)
    python reproduce.py --jobs 1      one step at a time (default: up to 4 steps in parallel)

Nothing in the repository changes unless you pass --in-place. The exit code is 0 when every output matches.

How an output is compared with the committed file:
    identical        the same bytes
    identical text   the same text; only the line-ending style differs (Windows vs Linux/macOS)
    same numbers     JSON/CSV whose numbers agree to 1e-9 (relative); the last digit of a float can change with the
                     numpy/scipy version or the CPU, while every rounded number in the .txt outputs stays identical
    same pixels      a PNG whose bytes differ but whose decoded image is identical
    claims hold      the numerical check of Proposition 1 measures float64 rounding error, which depends on the numpy/BLAS
                     build; its output is checked against the claims the paper makes (errors below 1e-8 up to
                     condition number 1e6, 18 sweeps within 3.4e-6, kappa_q never increasing, no violations)
    other setup      a figure that differs because this machine lacks the setup the committed figures were drawn with
                     (matplotlib 3.11.1 and the Times New Roman font; without the font matplotlib falls back to DejaVu
                     Serif). The numbers a figure draws come from outputs that are checked above, so this is a warning,
                     not a failure
    DIFFERENT        anything else (the scratch copy is kept so you can compare, e.g. with git diff --no-index)
"""
import argparse, concurrent.futures as cf, csv, io, json, math, os, platform, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
EXP = "experiments_and_analysis"
STEPS = []   # filled below, in an order that respects every dependency


def step(script, outputs, needs=(), stdout=None, paper="", slow=False):
    STEPS.append(dict(script=script, outputs=list(outputs), needs=list(needs), stdout=stdout, paper=paper, slow=slow))


# ---- the pipeline. Paths are relative to experiments_and_analysis/. "needs" = steps whose output the script reads.
step("analyze_final.py", ["final_summary.json"],
     paper="Table 5 (languages worse/better than RTN); input of analyze_stats.py")
step("analyze_stats.py", ["stats_final.json"], ["analyze_final.py"],
     paper="Table 5 significance marks; Appendix C 'What did not work' (rho = -0.38). Imported by most analyze_*.py")
step("analyze_x1x4.py", ["x1x4_analysis.json"], ["analyze_stats.py"],
     paper="2x2 row/context design (Section 5, Appendix D); Table 9 Qwen3-1.7B; Appendix C 'A newline as the first token'")
step("analyze_x2x3.py", ["x2x3_analysis.json"], ["analyze_stats.py"],
     paper="SparseGPT, Wanda, AWQ (at most 1.87 points); GPTQ paper's C4 recipe (Section 5)")
step("analyze_x6.py", ["x6_analysis.json"], ["analyze_stats.py"],
     paper="Table 2a (Llama-3.2-1B row); Lemma 1 premise (max difference 0.0)")
step("analyze_x7.py", ["x7_analysis.json"], ["analyze_stats.py"], paper="Table 9 (Llama-3.2-1B rows)")
step("analyze_midb.py", ["midb_analysis.json"], ["analyze_stats.py"], paper="Table 9 (Llama-3.2-3B asymmetric delete/added)")
step("analyze_robust.py", ["robust_cluster.json"], ["analyze_stats.py"],
     paper="Appendix E: cluster resampling changes 1 of 98 significance calls")
step("analyze_extra.py", ["extra_analysis.json"], ["analyze_stats.py"],
     paper="Appendix C 'Each model under its own default'; 'What did not work' (rho = -0.07)")
step("analyze_x5.py", ["5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike/x5_analysis.json"],
     ["analyze_stats.py"], paper="failed idea, not in the paper")
step("analyze_bele.py", ["bele_ci.json"], ["analyze_stats.py"], paper="not in the paper (older Belebele contrasts)")
step("analyze_bele_lang.py", ["bele_lang.json"], ["analyze_stats.py"], paper="not in the paper (Belebele per language)")
step("make_master_csv.py", ["master_results.csv"], ["analyze_stats.py"],
     paper="one row per (model, variant): C4-recipe perplexity, Appendix C paragraphs; input of the draw-noise step")
step("analysis_calibration_draw_noise.py", ["analysis_calibration_draw_noise.txt"], ["make_master_csv.py"],
     paper="Section 4 calibration-draw SDs; dagger marks in Tables 2b and 3")
step("analysis_damping_controlled_start_token.py",
     ["analysis_damping_controlled_start_token.txt", "analysis_damping_controlled_start_token.json"],
     paper="Table 2b (32 entries); damping substitutes for the row (P3)")
step("analysis_sink_benefit_vs_saturation_cost.py",
     ["analysis_sink_benefit_vs_saturation_cost.txt", "analysis_sink_benefit_vs_saturation_cost.json"],
     paper="Table 9 (all 20 settings); keep beats omit in 17 of 20")
step("analysis_evaluation_protocol_ranking.py",
     ["analysis_evaluation_protocol_ranking.txt", "analysis_evaluation_protocol_ranking.json"],
     paper="RQ2 headline (13/13, 0/13, 28/29, 8/29); Table 3; Table 10; Figure 1 step 3")
step("analysis_choose_sink_row_by_WikiText_perplexity.py",
     ["analysis_choose_sink_row_by_WikiText_perplexity.txt", "analysis_choose_sink_row_by_WikiText_perplexity.json"],
     paper="'Deletion usually hurts' counts (Section 6); keep-or-delete rule (Table 11)")
step("analysis_gptqmodel_conflict.py", ["analysis_gptqmodel_conflict.txt", "analysis_gptqmodel_conflict.json"],
     paper="Table 4 (toolkit conflict); Appendix C 'Textbook anchors'; Appendix D 'Toolkit conflict'")
step("analysis_sink_direction_check.py", ["analysis_sink_direction_check.txt", "analysis_sink_direction_check.json"],
     paper="Section 6 'Why the ranking reverses'; Appendix D details")
step("analysis_first_token_mixed_chat.py", ["analysis_first_token_mixed_chat.txt", "analysis_first_token_mixed_chat.json"],
     paper="other first tokens, mixed calibration, chat templates (Sections 5, 6, 8; Tables 13, 14)")
step("analysis_cap_heldout_translation_coverage.py",
     ["analysis_cap_heldout_translation_coverage.txt", "analysis_cap_heldout_translation_coverage.json"],
     paper="held-out families and capped row (Table 11); translation test; n*kappa; coverage score (Table 12)")
step("analysis_final_heldout_cap.py", ["analysis_final_heldout_cap.txt", "analysis_final_heldout_cap.json"],
     paper="Table 11 frozen predictions (i)-(iii); Granite act-order 83.62 vs 8.49")
step("analysis_start_token_effect_by_script.py",
     ["analysis_start_token_effect_by_script.txt", "analysis_start_token_effect_by_script.json"],
     paper="RQ3: per-language benefit, script gap, Bangla rank, tokens per byte; data of Figures 4 and 5")
step("analysis_script_gap_test.py", ["analysis_script_gap_test.txt", "analysis_script_gap_test.json"],
     paper="RQ3 script gap +4.11 vs +1.72 (p = 0.001) and Qwen +1.95 vs -1.14 (p = 0.0003)")
step("analysis_belebele_start_token_alone.py", ["analysis_belebele_start_token_alone.json"], ["analyze_stats.py"],
     stdout="analysis_belebele_start_token_alone.txt", paper="RQ3 Belebele (+5.6 and +5.1 points, Bangla +9.0 and +7.0)")
step("recheck_independent.py", ["recheck_independent.txt"],
     paper="independent recomputation of 105 headline numbers (last line: SUMMARY: 105 checks, 0 FAIL)")
step("make_table_first_token_mixed_chat.py", ["paper_tables/tab_first_token_mixed_chat.tex"],
     ["analysis_first_token_mixed_chat.py"], paper="Tables 13 and 14 (LaTeX, byte-identical to the paper)")
step("make_table_per_language_flores.py", ["paper_tables/tab_per_language_flores.tex"],
     paper="Table 15 (LaTeX, byte-identical to the paper)")
step("make_paper_figures.py",
     ["paper_figures/%s.%s" % (f, x) for f in ("fig_glance", "fig_hero", "fig_verdict", "fig_dissociation",
                                                "fig_per_language") for x in ("pdf", "png")],
     ["analysis_evaluation_protocol_ranking.py", "analysis_start_token_effect_by_script.py"],
     paper="Figures 1-5")
step("theory_check/verify_proposition_numerically.py", [], stdout="theory_check/verify_proposition_numerically_output.txt",
     paper="Appendix A numerical check of Proposition 1 (1,050 instances; 18 GPTQ sweeps to 3.4e-6)", slow=True)


def theory_claims(text):
    """The theory check measures float64 rounding error, whose size depends on the numpy/BLAS build, so its output is
    not compared byte by byte. Instead, the claims the paper makes from it are checked (Section 3 and Appendix A)."""
    import re
    lines = text.replace("\r\n", "\n").split("\n")
    probs = []
    t1 = {l[:30].strip(): float(l.split()[-4]) for l in lines if re.match(r"(wishart|rank-deficient|cond 1e-)", l)}
    if "total 1050 cases" not in text:
        probs.append("Test 1 does not report 1050 cases")
    for k in ("wishart", "rank-deficient + 1% damping", "cond 1e-6"):       # condition number up to 1e6
        if not t1.get(k, 1) < 1e-8:
            probs.append("Test 1 %s: formula error %s is not below 1e-8" % (k, t1.get(k)))
    sweeps = [l for l in lines if "max rel err over all" in l]
    errs = [float(re.search(r"steps ([0-9.e+-]+);", l).group(1)) for l in sweeps]
    if len(sweeps) != 18:
        probs.append("Test 4 has %d sweeps, not 18" % len(sweeps))
    if not errs or max(errs) > 3.4e-6:
        probs.append("Test 4: largest per-step error %s exceeds 3.4e-6" % (max(errs) if errs else None))
    if not all(l.rstrip().endswith("nonincreasing: True") for l in sweeps):
        probs.append("Test 4: kappa_q increased along a sweep")
    if "violations: {'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0}" not in text:
        probs.append("Test 6 reports violations")
    return probs, "18 sweeps, largest error %.1e (paper: 3.4e-6)" % max(errs) if errs else ""


CHECKS = {"theory_check/verify_proposition_numerically_output.txt": theory_claims}

TEXT = (".txt", ".json", ".csv", ".tex", ".md")
GOOD = ("identical", "identical text", "same numbers", "same pixels", "claims hold", "other setup")
FIG_MPL = "3.11.1"   # matplotlib version the committed figures were drawn with


def figure_setup_differs():
    """Reason why figures cannot be expected to match byte for byte here, or '' if this is the reference setup."""
    try:
        import matplotlib
        from matplotlib import font_manager
    except ImportError:
        return "matplotlib missing"
    why = []
    if matplotlib.__version__ != FIG_MPL:
        why.append("matplotlib %s, not %s" % (matplotlib.__version__, FIG_MPL))
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except Exception:
        why.append("Times New Roman not installed")
    return ", ".join(why)


# ---------------------------------------------------------------- comparison
def close(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def cell(x):
    try:
        return float(x)
    except ValueError:
        return x


def compare(path, old, new):
    if old == new:
        return "identical", ""
    if path in CHECKS:
        probs, note = CHECKS[path](new.decode("utf-8", "replace"))
        return ("CLAIMS FAIL", "; ".join(probs)) if probs else ("claims hold", note)
    ext = os.path.splitext(path)[1]
    if ext in TEXT:
        o, n = old.replace(b"\r\n", b"\n"), new.replace(b"\r\n", b"\n")
        if o == n:
            return "identical text", ""
        try:
            if ext == ".json" and close(json.loads(o), json.loads(n)):
                return "same numbers", ""
            if ext == ".csv":
                ro = list(csv.reader(io.StringIO(o.decode("utf-8")))); rn = list(csv.reader(io.StringIO(n.decode("utf-8"))))
                if close([[cell(c) for c in r] for r in ro], [[cell(c) for c in r] for r in rn]):
                    return "same numbers", ""
        except ValueError:
            pass
    if ext == ".png":
        try:
            import matplotlib.image as mpimg
            if (mpimg.imread(io.BytesIO(old)) == mpimg.imread(io.BytesIO(new))).all():
                return "same pixels", ""
        except Exception:
            pass
    if ext in (".pdf", ".png") and path.startswith("paper_figures/"):
        why = figure_setup_differs()
        if why:
            return "other setup", why
    return "DIFFERENT", "compare it with the committed file, e.g. with git diff --no-index"


# ---------------------------------------------------------------- running
def selected(only, quick):
    by = {s["script"]: s for s in STEPS}
    if only:
        want, todo = set(), [os.path.normpath(o).replace("\\", "/").split(EXP + "/")[-1] for o in only]
        for t in todo:
            if t not in by:
                sys.exit("unknown step %r; see --list" % t)
        while todo:
            t = todo.pop()
            if t not in want:
                want.add(t); todo += by[t]["needs"]
        return [s for s in STEPS if s["script"] in want]
    return [s for s in STEPS if not (quick and s["slow"])]


def run_step(s, exp_dir):
    d = os.path.join(exp_dir, os.path.dirname(s["script"]))
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-B", os.path.basename(s["script"])], cwd=d, capture_output=True)
    if s["stdout"] and r.returncode == 0:
        with open(os.path.join(exp_dir, s["stdout"]), "wb") as f:
            f.write(r.stdout)
    return r, time.time() - t


def versions():
    out = ["Python %s (%s)" % (platform.python_version(), platform.system())]
    for m in ("numpy", "scipy", "matplotlib", "mpmath"):
        try:
            out.append("%s %s" % (m, __import__(m).__version__))
        except ImportError:
            out.append("%s MISSING" % m)
    return ", ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="STEP", help="run these steps (script names) and the steps they need")
    ap.add_argument("--quick", action="store_true", help="skip the slow numerical check of Proposition 1")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--in-place", action="store_true", help="run in the repository and overwrite committed outputs")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="steps run in parallel (default 4)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch copy (its path is printed)")
    a = ap.parse_args()

    if a.list:
        for s in STEPS:
            print("%s%s" % (s["script"], "  (slow, skipped by --quick)" if s["slow"] else ""))
            print("    paper:   %s" % s["paper"])
            outs = s["outputs"] + ([s["stdout"] + " (screen output)"] if s["stdout"] else [])
            print("    writes:  %s" % ", ".join(outs))
            if s["needs"]:
                print("    needs:   %s" % ", ".join(s["needs"]))
        return 0

    steps = selected(a.only, a.quick)
    print(versions())
    print("tested with: Python 3.12.10, numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.1, mpmath 1.3.0 (requirements.txt)\n")

    if a.in_place:
        work, exp_dir = None, os.path.join(ROOT, EXP)
    else:
        work = tempfile.mkdtemp(prefix="sink_reproduce_")
        print("copying the repository to a scratch folder ...", flush=True)
        shutil.copytree(ROOT, os.path.join(work, "repo"), ignore=shutil.ignore_patterns(".git", "__pycache__"))
        exp_dir = os.path.join(work, "repo", EXP)

    committed = {}
    for s in steps:
        for o in s["outputs"] + ([s["stdout"]] if s["stdout"] else []):
            p = os.path.join(ROOT, EXP, o)
            committed[o] = open(p, "rb").read() if os.path.exists(p) else None

    print("running %d steps (%d in parallel) ...\n" % (len(steps), a.jobs), flush=True)
    t0, done, failed, results = time.time(), set(), set(), {}
    pending = list(steps)
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        running = {}
        while pending or running:
            for s in list(pending):
                if any(n in failed for n in s["needs"]):
                    pending.remove(s); failed.add(s["script"]); results[s["script"]] = ("skipped", None, 0)
                    print("  SKIP  %-52s a step it needs failed" % s["script"], flush=True)
                elif all(n in done or n not in [x["script"] for x in steps] for n in s["needs"]) and len(running) < a.jobs:
                    pending.remove(s); running[pool.submit(run_step, s, exp_dir)] = s
            if not running:
                continue
            fin, _ = cf.wait(running, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                s = running.pop(f); r, dt = f.result()
                if r.returncode == 0:
                    done.add(s["script"]); results[s["script"]] = ("ok", r, dt)
                    print("  ok    %-52s %5.1f s" % (s["script"], dt), flush=True)
                else:
                    failed.add(s["script"]); results[s["script"]] = ("error", r, dt)
                    err = r.stderr.decode("utf-8", "replace").strip().splitlines()
                    print("  ERROR %-52s %s" % (s["script"], err[-1] if err else "exit code %d" % r.returncode), flush=True)

    print("\ncomparing outputs with the committed files ...\n")
    tally, bad = {}, []
    for s in steps:
        if results[s["script"]][0] != "ok":
            continue
        for o in s["outputs"] + ([s["stdout"]] if s["stdout"] else []):
            p = os.path.join(exp_dir, o)
            if not os.path.exists(p):
                v, note = "MISSING", ""
            elif committed[o] is None:
                v, note = "NEW (not committed)", ""
            else:
                v, note = compare(o, committed[o], open(p, "rb").read())
            tally[v] = tally.get(v, 0) + 1
            if v not in GOOD:
                bad.append((o, v))
            print("  %-15s %s%s" % (v, o, "   [%s]" % note if note else ""))

    n_err = sum(1 for v in results.values() if v[0] != "ok")
    print("\nSUMMARY: %d steps, %d failed; %d outputs: %s  (%.0f s)" % (
        len(steps), n_err, sum(tally.values()), ", ".join("%d %s" % (n, k) for k, n in sorted(tally.items())),
        time.time() - t0))
    if not a.in_place:
        if a.keep or bad or n_err:
            print("scratch copy kept for inspection:", os.path.join(work, "repo"))
        else:
            shutil.rmtree(work, ignore_errors=True)
    for scr, (st, r, _) in results.items():
        if st == "error":
            print("\n---- %s (last lines of its error output)" % scr)
            print("\n".join(r.stderr.decode("utf-8", "replace").strip().splitlines()[-8:]))
    if tally.get("other setup"):
        print("Figures: %d files were redrawn under a different setup (%s), so they cannot match byte for byte;"
              " the numbers they draw are checked by the other steps." % (tally["other setup"], figure_setup_differs()))
    if not bad and not n_err:
        print("All outputs match the committed files.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
