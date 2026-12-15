"""Score the phenology-sensitivity arms against the paper's final design and write phenology_sensitivity_summary.json for Table S14.

    python scripts/revision/score_phenology_sensitivity.py        (from the repository root, after phenology_sensitivity.py)

Uses the repository's own scripts: paired_ap_ci.py (AP of the blend at m = 1) and evaluate_meta_protocol.py with --multipliers 1
(operating points cross-fitted over the 98 decode settings with m = 1), for the paper's caches as well as for every variant.
With --parse-only it rebuilds the summary from the two logs without scoring again.
"""
import json
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

LOGS = Path("logs/revision")
PAPER = "artifacts/pruned_proba_cache_noexpens"
VARIANTS = ("mow_loose", "mow_strict", "late15", "early15", "clearmask")
CI = r"\[[^\]]+\]"
PARSE = "--parse-only" in sys.argv


def dirs(base):
    return ",".join([base, base + "_seed1", base + "_seed2"])


def run(cmd):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    return r.stdout


out = {v: {} for v in ("paper",) + VARIANTS}
log = []
if PARSE:
    parts = re.split(r"(?=^seed +42:)", (LOGS / "phenology_sensitivity_ap_ci.log").read_text(encoding="utf-8"), flags=re.M)[1:]
    logged = dict(zip(VARIANTS, parts, strict=True))
    assert all(f"proba_{v}=" in t for v, t in logged.items())
for v in VARIANTS:
    t = logged[v] if PARSE else run(["scripts/meta/paired_ap_ci.py", f"artifacts/phenology_sensitivity/proba_{v}", PAPER])
    log.append(t)
    for s, new, old, d in re.findall(rf"^seed\s+(\d+): AP \S+=([\d.]+) \S+=([\d.]+) diff=(\S+ {CI})", t, re.M):
        out[v][s] = [new, d]
        out["paper"].setdefault(s, [old, "–"])
if not PARSE:
    (LOGS / "phenology_sensitivity_ap_ci.log").write_text("".join(log), encoding="utf-8")

cmd = ["scripts/meta/evaluate_meta_protocol.py", "--multipliers", "1", "--output-log", str(LOGS / "phenology_sensitivity_protocol.log"), "--output-json", str(LOGS / "phenology_sensitivity_protocol.json"), "--arm", f"paper={dirs(PAPER)}"]
for v in VARIANTS:
    cmd += ["--arm", f"{v}={dirs(f'artifacts/phenology_sensitivity/proba_{v}')}", "--pair", f"{v}:paper"]
if not PARSE:
    run(cmd)
t = (LOGS / "phenology_sensitivity_protocol.log").read_text(encoding="utf-8")
r1 = lambda x: str(Decimal(x).quantize(Decimal("0.1"), ROUND_HALF_UP))  # half up, as in the other tables
rule = lambda name: t.split(f"=== Rule: {name}")[1].split("=== Rule")[0]
a, o = rule("accuracy_first"), rule("orchard_first")
row = lambda part, v, s: re.search(rf"^{v}/seed{s}\s+\|[^|]+\|\s+([\d.]+) {CI}\s+([\d.]+) {CI}\s+([\d.]+)", part, re.M)
for v in out:
    for s in out[v]:
        x, y = row(a, v, s), row(o, v, s)
        d = re.search(rf"{v}/seed{s} - paper/seed{s}: accuracy \S+ {CI} P\S+ \| orchard_recall (\S+ {CI})", o)
        out[v][s] += [f"{x[1]} / {r1(x[2])} / {r1(x[3])}", r1(y[2]), d[1] if d else "–"]
assert all(len(out[v]) == 3 and all(len(r) == 5 for r in out[v].values()) for v in out), out
(LOGS / "phenology_sensitivity_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for v in out:
    for s, r in out[v].items():
        print(f"{v:10s} {s:>2s}", " | ".join(r))
