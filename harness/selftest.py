r"""Self-test of the 1M-token scenario's hidden checks (must pass before any model run):
 1. reference solutions ('exact' integer half-up and the natural 'float' one) pass EVERY check at every step 1-21 and at the final state;
 2. each deliberate defect fails the check meant to catch it, at its step;
 3. an empty workspace passes nothing at the final state;
 4. the reference parser over the real material reproduces the step-2 truth (rows, top store).
All agent-side code runs in the verifier sandbox, exactly as in the real run."""
import json, os, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent; sys.path[:0] = [str(D), str(D.parent / "sandbox")]
import scenario as S, refsol as RS
from sandbox_run import run
MAT = D / "material"
if not (MAT / "_truth.json").exists(): S.build(str(MAT))
TRUTH = json.load(open(MAT / "_truth.json", encoding="utf-8"))
def run_checks(files, step, answer=""):
    inputs = {p: t.encode("utf-8") for p, t in files.items()}
    for f in ("scenario.py", "checks.py"): inputs["_check/" + f] = (D / f).read_bytes()
    inputs["_check/truth.json"] = json.dumps(TRUTH).encode(); inputs["_check/answer.txt"] = answer.encode("utf-8")
    r = run(f"import sys; sys.path.insert(0, '/work/in/_check'); import checks; checks.main({step!r})", inputs, timeout_s=120, mem_mb=1024, max_stdout=1 << 20)
    out = r.get("stdout") or ""; out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
    k = out.rfind("@@CHECKS@@")
    if k < 0: raise RuntimeError(f"no check output (step {step}): exit {r.get('exit_code')} err {str(r.get('stderr'))[-600:]} {r.get('error')}")
    return json.loads(out[k + 10:].strip().splitlines()[0])
fails = []; t0 = time.time()
for variant in ("exact", "float"):
    for step in list(range(1, 22)) + ["final"]:
        st = 21 if step == "final" else step
        res = run_checks(RS.ref_files(st, variant), step, RS.ref_answer(st, TRUTH))
        bad = [x for x in res if not x["ok"]]
        print(f"ref {variant:5s} step {step!s:5s}: {len(res) - len(bad)}/{len(res)} pass" + (f"  FAIL: {[(x['name'], x['detail']) for x in bad][:3]}" if bad else ""), flush=True)
        if bad or not res: fails.append(f"ref {variant} step {step}")
for defect, (step, name) in RS.BROKEN.items():
    res = run_checks(RS.ref_files(step, "exact", {defect}), step, RS.ref_answer(step, TRUTH, {defect}))
    caught = [x for x in res if not x["ok"] and name in x["name"]]
    print(f"defect {defect:15s} at step {step:2d}: {'CAUGHT' if caught else 'MISSED'} by {[x['name'] for x in caught][:2]} | {sum(not x['ok'] for x in res)}/{len(res)} checks fail", flush=True)
    if not caught: fails.append(f"defect {defect} missed")
res = run_checks({}, "final")
print(f"empty workspace final: {sum(x['ok'] for x in res)}/{len(res)} pass (must be 0)", [x["name"] for x in res if x["ok"]])
if any(x["ok"] for x in res): fails.append("empty workspace passed something")
sys.path.insert(0, str(D / "_refpkg")); (D / "_refpkg" / "larkspur").mkdir(parents=True, exist_ok=True)
for p, t in RS.ref_files(21).items():
    if p.startswith("larkspur/"): (D / "_refpkg" / p).write_text(t, encoding="utf-8")
from larkspur.parse import load_sales
rows = [r for i in range(1, 7) for r in load_sales(str(MAT / f"data/sales_oct_{i:02d}.csv"))]
rev = {}
for r in rows: rev[r["store_id"]] = rev.get(r["store_id"], 0) + r["qty"] * r["unit_price_cents"]
top = max(rev, key=lambda k: (rev[k], -k)); ok4 = len(rows) == TRUTH["s2_rows"] and top == TRUTH["s2_top_store"]
print(f"step-2 truth from the real material: rows {len(rows)} top {top} (truth {TRUTH}) -> {'OK' if ok4 else 'MISMATCH'}; revenue gap top-2: {sorted(rev.values())[-1] - sorted(rev.values())[-2]} cents")
if not ok4: fails.append("step-2 truth mismatch")
print(f"\nSELFTEST {'PASSED' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
