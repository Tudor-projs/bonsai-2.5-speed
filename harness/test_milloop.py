r"""Model-free tests of milloop.py: tools, path safety, harness clipping, base truncation, checks wiring. Run on the desktop (sandbox needed, no GPU)."""
import json, shutil, sys, tempfile
from pathlib import Path
sys.argv = ["milloop.py", "--tag", "unittest"]
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D))
import milloop as M, refsol as RS
ok_all = []
def T(name, cond, info=""):
    ok_all.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{str(info)[:200]}]" if not cond or info else ""))
ws = Path(tempfile.mkdtemp()) / "ws"; ws.mkdir()
for f in M.S.STEPS[0]["files"] + ["docs/meeting_1.txt"]:
    (ws / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(M.MAT / f, ws / f)
st = {"plan": "", "notes": []}
r = M.tool("base", ws, {"action": "list", "path": ""}, st); T("list shows material with token sizes", "data/sales_oct_01.csv" in r and "20,589 tokens" in r, r.splitlines()[0])
r = M.tool("base", ws, {"action": "read", "path": "docs/brief.md", "offset": 1, "limit": 3}, st); T("read 3 lines", r.startswith("docs/brief.md lines 1-3 of") and r.count("\n") == 3, r[:80])
r = M.tool("harness", ws, {"action": "read", "path": "data/sales_oct_01.csv", "limit": 400}, st); T("harness read capped at 6000 chars", "cut at 6000" in r and len(r) < 6200, len(r))
r = M.tool("base", ws, {"action": "read", "path": "data/sales_oct_01.csv", "offset": 799, "limit": 400}, st); T("read near the end", "lines 799-801 of 801" in r, r[:60])
r = M.tool("base", ws, {"action": "search", "pattern": "sqlite", "path": "docs"}, st); T("search finds the meeting decision", "docs/meeting_1.txt:" in r and "SQLite" in r, r[:120])
r = M.tool("base", ws, {"action": "search", "pattern": "([", "path": ""}, st); T("bad regex falls back to literal", "matching lines" in r, r[:60])
r = M.tool("base", ws, {"action": "write", "path": "larkspur/__init__.py", "content": "__version__ = '0.1.0'\nX = 1\nX = 1\n"}, st); T("write allowed path", r.startswith("wrote larkspur/__init__.py"), r)
r = M.tool("base", ws, {"action": "write", "path": "data/hack.csv", "content": "x"}, st); T("write to material refused", "read-only" in r, r)
r = M.tool("base", ws, {"action": "write", "path": "../escape.py", "content": "x"}, st); T("path escape refused", "outside the project" in r, r)
r = M.tool("base", ws, {"action": "read", "path": "_check/truth.json"}, st); T("_check hidden", "outside the project" in r, r)
r = M.tool("base", ws, {"action": "edit", "path": "larkspur/__init__.py", "old": "X = 1", "new": "X = 2"}, st); T("edit refuses ambiguous old text", "occurs 2 times" in r, r)
r = M.tool("base", ws, {"action": "edit", "path": "larkspur/__init__.py", "old": "'0.1.0'", "new": "'0.1.1'"}, st); T("edit once", r == "edited larkspur/__init__.py" and "0.1.1" in (ws / "larkspur/__init__.py").read_text(), r)
r = M.tool("base", ws, {"action": "run", "code": "import larkspur, os\nprint(larkspur.__version__, len(open('data/sales_oct_01.csv').read().splitlines()), sorted(os.listdir('.'))[:3])"}, st)
T("run sees the project and the package", "exit code 0" in r and "0.1.1 801" in r, r.replace("\n", " | ")[:200])
r = M.tool("base", ws, {"action": "run", "code": "open('larkspur/x.py', 'w').write('1')"}, st); T("run is read-only", "exit code 1" in r and ("Read-only" in r or "Permission" in r or "Errno" in r), r.replace("\n", " | ")[:200])
r = M.tool("base", ws, {"action": "run", "code": "import time\ntime.sleep(70)"}, st); T("run time limit", "60 s time limit" in r or "timed" in r.lower() or "killed" in r.lower(), r.replace("\n", " | ")[:160])
r = M.tool("harness", ws, {"action": "note", "text": "SQLite decided"}, st); r2 = M.tool("harness", ws, {"action": "plan", "text": "1. parse"}, st)
T("harness plan/note stored", st["notes"] == ["SQLite decided"] and st["plan"] == "1. parse", (st, r, r2))
T("base note is just ok", M.tool("base", ws, {"action": "note", "text": "x"}, {"plan": "", "notes": []}) == "ok")
hs = {"plan": "p", "notes": [f"n{i}" for i in range(6)], "hist": [f"[1.{i}] entry {i} " + "x" * 400 for i in range(20)]}
u = M.harness_prompt(ws, hs, M.S.STEPS[0]); H = u.split("HISTORY")[1]
T("harness: last 12 history entries full, older clipped to 160", all(len(l) <= 160 for l in H.splitlines()[1:9]) and H.count("x" * 400) == 12, [len(l) for l in H.splitlines()[1:10]])
T("harness: latest 4 notes only", "- n5" in u and "- n2" in u and "- n1" not in u)
T("harness: brief + request + files present", "PROJECT BRIEF" in u and "CURRENT REQUEST (request 1" in u and "PROJECT FILES" in u)
tok = lambda s: len(s)
msgs = [{"role": "user", "content": "o" * 300}, {"role": "assistant", "content": "a" * 100}, {"role": "user", "content": "P" * 400}] + [{"role": r, "content": r[0] * 100} for r in ("assistant", "user") * 3]
m2, pr, dr, n = M.base_fit(msgs, 2, 50, 1000, tok)
T("base_fit drops oldest, keeps the current request and the latest exchange", m2[pr]["content"] == "P" * 400 and dr > 0 and n <= 1000 and m2[-1] == msgs[-1] and m2[-2] == msgs[-2], (pr, dr, n, [m["content"][0] for m in m2]))
m3, pr3, dr3, n3 = M.base_fit(msgs[:3], 2, 50, 5000, tok); T("base_fit no-op under budget", dr3 == 0 and m3 == msgs[:3])
for p, t in RS.ref_files(1).items(): (ws / p).parent.mkdir(parents=True, exist_ok=True); (ws / p).write_text(t, encoding="utf-8")
res = M.run_checks(ws, 1); T("checks wiring: ref state at request 1 passes", all(x["ok"] for x in res) and len(res) == 3, res)
res = M.run_checks(ws, 2, "rows=4800; top_store=3"); T("checks wiring: answer passes", all(x["ok"] for x in res), res)
res = M.run_checks(ws, 2, "rows=4700; top_store=3"); T("checks wiring: wrong answer fails", not all(x["ok"] for x in res), res)

# --- harness_ac v2 (append-only conversation + rebuild every 8 actions, 12-06)
M.ntok = lambda s: len(s) // 3
sysm = M.system_for("harness_ac")
sa = {"plan": "", "notes": [], "hist": [f"[1.{i}] old entry {i} " + "q" * 300 for i in range(20)]}
m1 = M.harness_ac_messages(ws, sa, M.S.STEPS[2], sysm)
T("ac: first turn = rebuild = exactly the original harness prompt", len(m1) == 2 and m1[1]["content"] == M.harness_prompt(ws, sa, M.S.STEPS[2]) and sa["since_rebuild"] == 0)
prev = m1; ok_prefix = []
for k in range(1, 8):
    sa["conv"].append({"role": "assistant", "content": f'{{"thought": "t", "action": "read", "path": "x{k}"}}'}); sa["since_rebuild"] += 1; sa["pending"] = f"result {k}"
    if k == 3: sa["plan"] = "new plan"
    if k == 5: sa["notes"].append("keep #D9A441")
    mk = M.harness_ac_messages(ws, sa, M.S.STEPS[2], sysm)
    ok_prefix.append(mk[:len(prev)] == prev and mk[len(prev)]["role"] == "assistant" and len(mk) == len(prev) + 2); prev = mk
T("ac: between rebuilds every prompt = previous prompt + reply + one new user message (append-only)", all(ok_prefix), ok_prefix)
T("ac: plan shown only when it changed", "YOUR PLAN:\nnew plan" in prev[2 + 2 * 2 + 1]["content"] and "YOUR PLAN" not in prev[-1]["content"], [m["content"][:40] for m in prev[3::2]])
T("ac: notes shown when one is added", any("keep #D9A441" in m["content"] for m in prev if m["role"] == "user" and m is not prev[1]))
T("ac: results delivered", prev[-1]["content"].startswith("RESULT:\nresult 7"))
sa["conv"].append({"role": "assistant", "content": "{}"}); sa["since_rebuild"] += 1; sa["pending"] = "result 8"
m9 = M.harness_ac_messages(ws, sa, M.S.STEPS[2], sysm)
T("ac: rebuild after 8 actions (back to one harness prompt)", len(m9) == 2 and sa["since_rebuild"] == 0 and sa["rebuilds"] == 2)
sa["conv"].append({"role": "assistant", "content": '{"action": "done"}'}); sa["since_rebuild"] += 1; sa["pending"] = None
m10 = M.harness_ac_messages(ws, sa, M.S.STEPS[3], sysm)
T("ac: a new request arrives as an appended CURRENT REQUEST message", len(m10) == 4 and m10[-1]["content"].startswith("CURRENT REQUEST (request 4"), m10[-1]["content"][:60])
big = {"plan": "", "notes": [], "hist": [], "conv": [{"role": "user", "content": "x" * 130000}, {"role": "assistant", "content": "{}"}], "since_rebuild": 1, "shown": {"req": 3, "plan": "", "nn": 0}, "pending": "r"}
mb = M.harness_ac_messages(ws, big, M.S.STEPS[2], sysm); T("ac: rebuild when the conversation passes 40k tokens", len(mb) == 2 and big["since_rebuild"] == 0)
st1 = {"plan": "", "notes": [], "hist": []}
r = M.tool("harness_ac", ws, {"action": "note", "text": "keep #D9A441"}, st1); T("ac: notes stored like harness", st1["notes"] == ["keep #D9A441"] and r == "note saved")
T("ac: harness caps + harness system prompt", M.CAPS["harness_ac"] == M.CAPS["harness"] and M.system_for("harness_ac") == M.system_for("harness"))
# --- repeat guard (12-07)
g = {"last_key": M.action_key({"thought": "a", "action": "search", "pattern": "x", "path": "docs"})}
T("guard: same action (other thought, other key order) is a repeat", M.is_repeat(g, {"thought": "zz", "action": "search", "path": "docs", "pattern": "x"}))
T("guard: a different action is not", not M.is_repeat(g, {"thought": "a", "action": "search", "pattern": "y", "path": "docs"}))
T("guard: parse_action", M.parse_action('{"action": "list"}') == {"action": "list"} and M.parse_action("[1]") is None and M.parse_action("{bad") is None)
T("guard: warning names the repeated action", "search" in M.REPEAT_NOTE.format(act=M.action_line({"thought": "t", "action": "search", "pattern": "x"})))
print(f"\nTESTS {'PASSED' if all(ok_all) else 'FAILED'}: {sum(ok_all)}/{len(ok_all)}")
shutil.rmtree(ws.parent, ignore_errors=True); shutil.rmtree(D / "runs" / "unittest", ignore_errors=True)
