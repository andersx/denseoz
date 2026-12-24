#!/usr/bin/env python3
"""Write the speed table of README.md from bench/results.csv."""
import csv, pathlib

here = pathlib.Path(__file__).parent
rows = [r for r in csv.DictReader(open(here / "results.csv")) if r["tflops"]]
assert not any(r["note"] for r in rows), "some timings were taken while the GPU was shared"
v = {(r["routine"], int(r["n"]), r["method"]): float(r["tflops"]) for r in rows}
names = dict(symm="DsymmOz", syr2k="Dsyr2kOz", trmm="DtrmmOz", potrf="DpotrfOz", potrs="DpotrsOz", trtri="DtrtriOz", potri="DpotriOz")
out = ["| Function | n | Native | NVIDIA emulated | DenseOz automatic | DenseOz 55 bits |", "|---|---|---|---|---|---|"]
f = lambda x: "–" if not x else f"{x:.2f}" if x < 1 else f"{x:.1f}"
for r, name in names.items():
    for n in (4096, 16384, 24576):
        c = [v.get((r, n, m)) for m in ("native", "nvidia", "0", "55")]
        out.append(f"| `{name}` | {n:,} | {f(c[0])} | {f(c[1])} | {f(c[2])} | {f(c[3])} |")
p = here.parent / "README.md"
s = p.read_text()
a, b = "<!-- table: python3 bench/table.py -->\n", "<!-- end -->"
i, j = s.index(a) + len(a), s.index(b)
p.write_text(s[:i] + "\n".join(out) + "\n" + s[j:])
print("\n".join(out))
