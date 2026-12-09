# Same X1 surgery as make_x1.py, applied to the streaming engine (7-8B). Only differences: the stream engine's
# job-building lines (no C4 offset rule, no comments) and its header. The weighted accumulation and premise check are
# the identical code (the calibration loop is byte-identical in both engines).
src = open("<LOCAL>", encoding="utf-8").read()
subs = [('"final_resident.py"', '"final_stream.py"'), ('"final_x1.py"', '"final_stream_x1.py"'),
        ('# FINAL PIPELINE (resident engine).', '# FINAL PIPELINE (streaming engine, 7-8B).'),
        ('X1/X4 on the FINAL PIPELINE (resident engine)', 'X1 on the FINAL PIPELINE (streaming engine)'),
        ('is the final resident engine unchanged', 'is the final streaming engine unchanged'),
        ('''            off = 0 if l == "c4" else (b - a) * dr               # draw k = the k-th disjoint block of windows
            ws = windows[l][a + off:b + off]
            if jb[2] == "bos":                       # start every calibration window with the start token, as at inference
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws''', '''            off = (b - a) * dr
            ws = windows[l][a + off:b + off]
            if jb[2] == "bos":
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws'''),
        ('''            off = 0 if l == "c4" else (b - a) * dr               # draw k = the k-th disjoint block of windows
            mid_ws''', '''            off = (b - a) * dr                                  # draw k = the k-th disjoint block of windows
            mid_ws''')]
for a, b in subs:
    n = 2 if a.startswith('# FINAL PIPELINE (resident') else 1
    assert src.count(a) == n, a[:80]
    src = src.replace(a, b)
exec(compile(src, "make_x1_stream", "exec"))
