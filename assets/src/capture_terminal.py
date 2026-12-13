"""Runs the commands shown in terminal.gif for real and stores command + output in terminal_data.js."""
import json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CMDS = ["python analysis/bench.py", "python -m pytest -q"]

L = []
for c in CMDS:
    r = subprocess.run(c.replace("python", sys.executable, 1), shell=True, cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    print(c, "->", r.returncode)
    L += [["cmd", c], ["out", out.replace("&", "&amp;").replace("<", "&lt;")]]
(pathlib.Path(__file__).parent / "terminal_data.js").write_text("const L=" + json.dumps(L) + ";\n", encoding="utf-8")
