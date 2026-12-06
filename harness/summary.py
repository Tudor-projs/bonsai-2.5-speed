r"""Summary of a milloop run: python summary.py [tag] -> runs\<tag>\summary.txt (also printed). Measured numbers only."""
import json, sys
from pathlib import Path
D = Path(__file__).resolve().parent; tag = sys.argv[1] if len(sys.argv) > 1 else "main"; R = D / "runs" / tag
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []
out = []; P = lambda s="": out.append(s)
modes = [m for m in ("base", "harness", "harness_ac", "nvidia") if (R / m).exists()]
rows = {}
for m in modes:
    T, Sx = jl(R / m / "turns.jsonl"), jl(R / m / "steps.jsonl"); F = json.load(open(R / m / "final.json")) if (R / m / "final.json").exists() else None
    pn = sum(t.get("prompt_n") or 0 for t in T); pms = sum(t.get("prompt_ms") or 0 for t in T); dn = sum(t.get("predicted_n") or 0 for t in T); dms = sum(t.get("predicted_ms") or 0 for t in T)
    rows[m] = dict(T=T, S=Sx, F=F, reqs=len(Sx), full=sum(s["pass"] == s["n"] for s in Sx), chk=sum(s["pass"] for s in Sx), n=sum(s["n"] for s in Sx),
                   secs=sum(s["seconds"] for s in Sx), turns=len(T), pn=pn, dn=dn, rs=pn / max(pms / 1000, 1e-9), wsp=dn / max(dms / 1000, 1e-9),
                   peak=max([t.get("prompt_tokens") or 0 for t in T] or [0]), avgctx=sum(t.get("prompt_tokens") or 0 for t in T) / max(len(T), 1),
                   comp=sum(1 for t in T if t.get("compaction")), drop=sum(t.get("dropped") or 0 for t in T), out=sum(1 for s in Sx if not s["finished"]))
P(f"milloop {tag}: 1M-token project scenario, Bonsai 2.5 27B with helper, greedy, thinking off; server per mode: harness + nvidia = daily launcher (64k), base = 128k + 8-bit KV (needed for the window)")
P(); P("| | " + " | ".join(modes) + " |"); P("|---|" + "---|" * len(modes))
def row(name, f): P(f"| {name} | " + " | ".join(f(rows[m]) for m in modes) + " |")
row("requests run", lambda r: str(r["reqs"])); row("requests fully right (all checks)", lambda r: f"{r['full']}/{r['reqs']}")
row("checks passed (per request)", lambda r: f"{r['chk']}/{r['n']}"); row("final project state", lambda r: f"{r['F']['pass']}/{r['F']['n']}" if r["F"] else "-")
row("total time", lambda r: f"{r['secs'] / 60:.0f} min"); row("actions", lambda r: str(r["turns"])); row("ran out of actions", lambda r: str(r["out"])); row("repeats caught / still blocked", lambda r: f"{sum(1 for t in r['T'] if t.get('retries'))} / {sum(1 for t in r['T'] if t.get('action') == 'repeat-blocked')}")
row("tokens read (processed, after cache)", lambda r: f"{r['pn'] / 1e6:.2f} M"); row("tokens written", lambda r: f"{r['dn'] / 1000:.0f}k")
row("reading speed", lambda r: f"{r['rs']:.0f} tok/s"); row("writing speed", lambda r: f"{r['wsp']:.0f} tok/s")
row("context: average / peak", lambda r: f"{r['avgctx'] / 1000:.1f}k / {r['peak'] / 1000:.1f}k"); row("handoffs / dropped messages", lambda r: f"{r['comp']} / {r['drop']}")
P(); P("Per request (checks passed, minutes):"); P("| request | kind | " + " | ".join(modes) + " |"); P("|---|---|" + "---|" * len(modes))
ids = sorted({s["step"] for m in modes for s in rows[m]["S"]})
for i in ids:
    cells = []; kind = ""
    for m in modes:
        s = next((x for x in rows[m]["S"] if x["step"] == i), None); kind = s["kind"] if s else kind
        cells.append(f"{s['pass']}/{s['n']}, {s['seconds'] / 60:.1f} min" + ("" if s["finished"] else " (out of actions)") if s else "-")
    P(f"| {i} | {kind} | " + " | ".join(cells) + " |")
P(); P("Writing speed by context size (all actions, tok/s):"); B = [(0, 8e3), (8e3, 16e3), (16e3, 32e3), (32e3, 64e3), (64e3, 96e3), (96e3, 1.4e5)]
P("| context | " + " | ".join(modes) + " |"); P("|---|" + "---|" * len(modes))
for lo, hi in B:
    cells = []
    for m in modes:
        ts = [t for t in rows[m]["T"] if lo <= (t.get("prompt_tokens") or 0) < hi and (t.get("predicted_ms") or 0) > 0]
        cells.append(f"{sum(t['predicted_n'] for t in ts) / (sum(t['predicted_ms'] for t in ts) / 1000):.0f} ({len(ts)})" if ts else "-")
    P(f"| {lo / 1000:.0f}-{hi / 1000:.0f}k | " + " | ".join(cells) + " |")
P(); P("Failed checks per mode (request: check):")
for m in modes:
    fl = [f"{s['step']}: {c['name']}" for s in rows[m]["S"] for c in s["checks"] if not c["ok"]]
    P(f"  {m}: " + ("; ".join(fl[:40]) if fl else "none"))
txt = "\n".join(out); (R / "summary.txt").write_text(txt, encoding="utf-8"); print(txt)
