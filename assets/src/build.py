"""Writes the figure HTML files from analysis/results.json (so every number in the images is the measured one).

    python analysis/bench.py && python assets/src/build.py && python assets/src/render.py
"""
import json
import math
import pathlib

HERE = pathlib.Path(__file__).parent
R = json.loads((HERE.parents[1] / "analysis" / "results.json").read_text())
TR, GR, KI = R["transitions"], R["grades"], R["kinetic_type"]
C_T, C_G, C_K = "var(--haiku)", "var(--sonnet)", "var(--opus)"
META = f"1920x1080 · median of {R['runs']} · Ryzen 9 7950X3D · numpy {R['numpy']}, OpenCV {R['opencv']}"

CSS = """<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="common.css"><style>
.frame{width:%dpx;height:%dpx;padding:%dpx %dpx}
h2{font:700 %dpx/1.1 Inter;letter-spacing:-.025em;margin:12px 0 8px}
.lead{font:400 %dpx Inter;color:var(--text-secondary)}
.chart{position:relative;margin:%dpx %dpx 0 %dpx}
.row{position:relative;height:%dpx;display:flex;align-items:center}
.row .l{position:absolute;right:calc(100%% + 16px);white-space:nowrap;font:500 %dpx 'JetBrains Mono';color:var(--text-secondary)}
.row .b{height:%dpx;border-radius:4px}
.row .v{margin-left:12px;font:700 %dpx 'JetBrains Mono';color:var(--text-primary);white-space:nowrap}
.mark{position:absolute;top:-6px;bottom:0;border-left:2px dashed var(--text-tertiary)}
.mark span{position:absolute;top:-22px;left:6px;font:500 13px 'JetBrains Mono';color:var(--text-tertiary);white-space:nowrap}
.foot{position:absolute;left:%dpx;bottom:%dpx}
</style></head><body><div class="frame">"""


def fig(name, w, h, eyebrow, title, lead, rows, lo, hi, log=False, marks=(), fs=20, rowh=44, pad=(48, 56), lw=230, rw=120, foot=META):
    """rows: [(label, value, color, optional low value)]. Bars grow from the left; log scale if log."""
    pos = (lambda v: (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))) if log else (lambda v: v / hi)
    area = w - 2 * pad[1] - lw - rw
    out = CSS % (w, h, pad[0], pad[1], fs + 16, fs - 2, 44 if marks else 30, rw, lw, rowh, fs - 4, int(rowh * .56), fs - 2, pad[1], 24)
    out += f'<div class="eyebrow">{eyebrow}</div><h2>{title}</h2><div class="lead">{lead}</div><div class="chart" style="width:{area}px">'
    for v_mark, text in marks:
        out += f'<div class="mark" style="left:{pos(v_mark) * 100:.2f}%"><span>{text}</span></div>'
    for label, v, col, *lowv in rows:
        bar = f'<div class="b" style="width:{max(pos(v) * 100, .4):.2f}%;background:{col}"></div>'
        if lowv:   # range: a dim bar up to the max with the solid part up to the min
            bar = (f'<div style="position:relative;width:{pos(v) * 100:.2f}%"><div class="b" style="width:100%;background:{col};opacity:.35"></div>'
                   f'<div class="b" style="position:absolute;left:0;top:0;width:{pos(lowv[0]) / pos(v) * 100:.2f}%;background:{col}"></div></div>')
        text = f"{lowv[0]:g}–{v:g} s" if lowv else (f"{v:g} ms" if v < 1000 else f"{v / 1000:.2f} s")
        out += f'<div class="row"><span class="l">{label}</span>{bar}<span class="v">{text}</span></div>'
    out += f'</div><div class="foot">{foot}</div></div></body></html>'
    (HERE / f"{name}.html").write_text(out, encoding="utf-8")


def srt(d, col):
    return [(k, v, col) for k, v in sorted(d.items(), key=lambda kv: kv[1])]


# all 20 measurements, log scale: the main figure
allrows = [(f"transitions.{k}", v, C_T) for k, v in sorted(TR.items(), key=lambda kv: kv[1])] + \
          [(f"grade.{k}", v, C_G) for k, v in sorted(GR.items(), key=lambda kv: kv[1])] + \
          [(f"kinetic.{k}", v, C_K) for k, v in sorted(KI.items(), key=lambda kv: kv[1])]
allrows.sort(key=lambda r: r[1])
fig("results", 1280, 720, "MEASURED · ms per frame at 1920x1080, log scale", "20 effects, from 1 ms to 0.6 s per frame",
    "Dashed: 16.7 ms (60 fps) and 33.3 ms (30 fps). Transitions are cheap; grades and per-letter text are where the time goes.", allrows, 0.8, 1000, log=True,
    marks=[(1000 / 60, "60 fps"), (1000 / 30, "30 fps")], fs=17, rowh=24, lw=250, rw=100)
fig("fig1", 960, 660, "FIG. 1 · transitions", "10 transitions, all under 60 ms", "ms per 1080p frame at p = 0.5. Dashed: 16.7 ms (60 fps), 33.3 ms (30 fps).",
    srt(TR, C_T), 0, 65, marks=[(1000 / 60, "60 fps"), (1000 / 30, "30 fps")], fs=20, rowh=40, lw=190, rw=110)
fig("fig2", 960, 660, "FIG. 2 · color grades", "A full look costs about half a second", "grade.apply, float32 BGR, ms per 1080p frame.",
    srt(GR, C_G), 0, 700, fs=20, rowh=56, lw=190, rw=110)
fig("fig3", 960, 660, "FIG. 3 · kinetic type", "Per-letter text: 0.1 to 0.4 s a frame", "render_text + over, one 9-letter line, 7 modes.",
    srt(KI, C_K), 0, 450, fs=20, rowh=44, lw=190, rw=110)
# time to render 1 s of 30 fps video = 30 x ms
rng = lambda d: (round(30 * min(d.values()) / 1000, 2), round(30 * max(d.values()) / 1000, 2))
fig("fig4", 960, 660, "FIG. 4 · render time for 1 s of 30 fps video", "Grading dominates a render", "computed: 30 frames x measured ms (solid = fastest, faded = slowest in each module).",
    [("transitions", rng(TR)[1], C_T, rng(TR)[0]), ("kinetic type", rng(KI)[1], C_K, rng(KI)[0]), ("color grade", rng(GR)[1], C_G, rng(GR)[0])],
    0, 20, fs=20, rowh=80, lw=190, rw=150)

tmed, tmax = R["median_transition_ms"], R["max_transition_ms"]
slow = max(TR, key=TR.get)
hero = f"""<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="common.css">
<style>
.frame{{width:1280px;height:640px;padding:64px 72px;display:grid;grid-template-columns:1.25fr 1fr;gap:56px;align-items:center}}
h1{{white-space:nowrap;font:800 52px/1.06 Inter;letter-spacing:-.035em;margin:22px 0 20px}}
h1 em{{font-style:normal;background:linear-gradient(90deg,var(--haiku),var(--opus));-webkit-background-clip:text;color:transparent}}
p.sub{{font:400 21px/1.45 Inter;color:var(--text-secondary);max-width:560px}}
.chips{{display:flex;flex-wrap:wrap;gap:10px;margin-top:34px}}
.stat{{padding:36px 36px 30px;position:relative}}
.stat .big{{font:700 92px/1 'JetBrains Mono';letter-spacing:-.04em;margin:14px 0 10px}}
.stat .lbl{{font:500 18px/1.4 Inter}}
.stat .note{{font:400 14px/1.5 Inter;color:var(--text-secondary);margin-top:14px}}
.bars{{margin-top:22px;display:grid;gap:10px}}
.bar{{height:14px;border-radius:4px}}
.rw{{display:flex;justify-content:space-between;font:500 13px 'JetBrains Mono';color:var(--text-secondary);margin-bottom:5px}}
.rw b{{color:var(--text-primary);font-weight:500}}
.badge{{position:absolute;top:22px;right:22px;font:600 12px 'JetBrains Mono';color:#0b0c0e;background:var(--haiku);padding:5px 9px;border-radius:6px}}
</style></head><body><div class="frame">
<div>
  <div class="eyebrow">pip install numpy-vfx · import npvfx</div>
  <h1>10 video transitions.<br>Every one under <em>{math.ceil(tmax / 10) * 10} ms</em><br>per 1080p frame.</h1>
  <p class="sub">Transitions, easing, kinetic type and color grading on plain numpy / OpenCV frames. No engine, no GPU. Measured on one CPU.</p>
  <div class="chips">
    <span class="chip"><span class="dot" style="background:var(--haiku)"></span>transitions</span>
    <span class="chip"><span class="dot" style="background:var(--opus)"></span>kinetic_type</span>
    <span class="chip"><span class="dot" style="background:var(--sonnet)"></span>grade</span>
    <span class="chip"><span class="dot" style="background:var(--fable)"></span>motion</span>
  </div>
</div>
<div class="card stat">
  <span class="badge">MEASURED</span>
  <div class="eyebrow">{R['resolution']} · median of {R['runs']} calls</div>
  <div class="big">{tmed:g} ms</div>
  <div class="lbl">median transition, per 1080p frame</div>
  <div class="bars">
    <div><div class="rw"><span>slowest: {slow}</span><b>{tmax:g} ms</b></div><div class="bar" style="background:var(--haiku);width:100%"></div></div>
    <div><div class="rw"><span>median of the 10</span><b>{tmed:g} ms</b></div><div class="bar" style="background:var(--haiku);width:{tmed / tmax * 100:.1f}%"></div></div>
    <div><div class="rw"><span>fastest: {min(TR, key=TR.get)}</span><b>{min(TR.values()):g} ms</b></div><div class="bar" style="background:var(--haiku);width:{max(min(TR.values()) / tmax * 100, .5):.1f}%"></div></div>
  </div>
  <div class="note">Reproduce: <span class="mono" style="color:var(--text-primary)">python analysis/bench.py</span></div>
</div>
</div></body></html>"""
(HERE / "hero.html").write_text(hero, encoding="utf-8")
print("wrote html for hero results fig1-4")
