r"""milloop - the 1M-token project scenario (2026-12-06): compares context policies on a long, realistic multi-step project. scenario.py = 21 requests, ~985k tokens of material arriving step by step; checks.py = hidden checks (selftest.py).
Model: Bonsai 2.5 27B through its daily launcher (serve_b25_fast_q8fa8.cmd: helper r16 + trees), context 131072 with 8-bit KV (the same settings as
the 128k coding runs), greedy, thinking off (as our harness runs), one JSON action per turn (response_format json_schema).
Same tools, same per-request action budget and same checks in every mode; only the context policy differs:
  base     plain chat: each request's attached files are PASTED into the conversation (smallest first; an attachment block bigger than 60% of
           the window is cut, as chat apps cut uploads); full history; when the prompt would pass the window (131072 - reply room) the oldest
           messages are dropped ("truncate middle": system prompt and the current request are kept) until it is under 75% of the window.
  harness  our harness's context rules (harness3 SUPERVISED): the prompt is rebuilt every turn = brief + current request + file list + plan +
           latest 4 notes + history; history older than the last 12 entries clipped to 160 chars; tool output capped as in harness2
           (program output 2000/1500 chars, documents 6000). Files are read with the tools.
  nvidia   the paper's EoCC handoff loop (arXiv 2611.05306, open-model setting 32K/24K): a normal conversation, files read with the tools; when
           the prompt passes 24k tokens the model gets the paper's compaction prompt (Appendix G.2, mini-agent), writes a recap (<= 8k
           tokens) and the conversation restarts from system + brief + recap + current request.
Out: runs\<tag>\<mode>\ (ws = the project folder, state.json, turns.jsonl, steps.jsonl, final.json), runs\<tag>\progress.log (heartbeat 10 s), live.log.
PAUSE file in this folder -> stops after the current turn (exit 3); rerun the same command to resume (state saved after every turn).
usage: milloop.py [--modes harness,nvidia,base] [--tag main] [--steps 1-21] [--turns 30]"""
import argparse, json, os, re, shutil, subprocess, sys, threading, time, traceback, urllib.request
from pathlib import Path
D = Path(__file__).resolve().parent; sys.path[:0] = [str(D), str(D.parent / "sandbox")]
import scenario as S
from sandbox_run import run as sbx
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="harness,nvidia,base"); ap.add_argument("--tag", default="main"); ap.add_argument("--steps", default="1-21")
ap.add_argument("--turns", type=int, default=30); ap.add_argument("--port", type=int, default=8243)
ap.add_argument("--ctx", default="harness:65536,harness_ac:65536,nvidia:65536,base:131072", help="server context per mode; above 65536 the KV cache is 8-bit (needed to fit the helper)")
ap.add_argument("--repeat-guard", action="store_true", help="block an action identical to the previous one (same request)"); ap.add_argument("--max-tokens", type=int, default=8192); ap.add_argument("--thr", type=int, default=24000); ap.add_argument("--limit", type=int, default=32000)
A = ap.parse_args()
CTX = {k: int(v) for k, v in (x.split(":") for x in A.ctx.split(","))}
_a, _b = (A.steps.split("-") + [A.steps])[:2]; STEPS = [s for s in S.STEPS if int(_a) <= s["id"] <= int(_b)]
MAT = D / "material"; RUN = D / "runs" / A.tag; RUN.mkdir(parents=True, exist_ok=True)
if not (MAT / "_truth.json").exists(): S.build(str(MAT))
TRUTH = json.load(open(MAT / "_truth.json", encoding="utf-8")); MTOK = json.load(open(D / "material_tokens.json", encoding="utf-8"))
URL = f"http://127.0.0.1:{A.port}"; LK = threading.Lock(); PAUSE = D / "PAUSE"
ST = {"mode": "", "step": 0, "turn": 0, "ctx": 0, "t0": time.time(), "stage": "starting", "end": False}
def L(m, f="progress.log"):
    with LK, open(RUN / f, "a", encoding="utf-8") as fh: fh.write(time.strftime("%H:%M:%S ") + m + "\n")
def beat():
    while not ST["end"]:
        time.sleep(10); L(f"  alive: {ST['stage']} | {ST['mode']} request {ST['step']} action {ST['turn']} | ctx {ST['ctx']:,} | {(time.time() - ST['t0']) / 60:.1f} min")
# ---------------------------------------------------------------- engine (the daily launcher, port + context changed, 8-bit KV above 64k)
LAUNCH = os.environ.get("BONSAI_LAUNCHER", str(D.parent / "launch" / "serve_bonsai.cmd"))
def parse_launcher(path):
    """Read a .cmd launcher: its 'set' lines (+ 'if not defined X set X=...' defaults) and its llama-server line; %VAR% and %~dp0 expanded."""
    env, cmd = dict(os.environ), None; here = os.path.dirname(os.path.abspath(path)) + os.sep
    exp = lambda s: re.sub(r"%(\w+)%", lambda q: env.get(q.group(1), q.group(0)), s.replace("%~dp0", here))
    for l in open(path, encoding="utf-8", errors="replace").read().splitlines():
        s = l.strip(); d = re.match(r'(?i)if\s+not\s+defined\s+(\w+)\s+set\s+"?(\w+)=(.*?)"?\s*$', s); m = re.match(r'(?i)set\s+"?([A-Za-z0-9_]+)=(.*?)"?\s*$', s)
        if d:
            if d.group(1) not in os.environ: env[d.group(2)] = exp(d.group(3))
        elif m: env[m.group(1)] = exp(m.group(2))
        elif "llama-server.exe" in s and not s.lower().startswith("rem"): cmd = [exp(x.strip('"')) for x in re.findall(r'"[^"]*"|\S+', s.replace("%*", ""))]
    return env, cmd
def start_engine(ctx):
    env, cmd = parse_launcher(LAUNCH)
    cmd[cmd.index("--port") + 1] = str(A.port); cmd[cmd.index("-c") + 1] = str(ctx)
    if ctx > 65536: cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
    (RUN / "engine_cmd.txt").write_text(" ".join(cmd), encoding="utf-8")
    p = subprocess.Popen(cmd, env=env, stdout=open(RUN / "engine.log", "ab"), stderr=subprocess.STDOUT); t0 = time.time()
    while time.time() - t0 < 600:
        if p.poll() is not None: raise RuntimeError(f"engine exited rc {p.returncode}")
        try:
            if urllib.request.urlopen(URL + "/health", timeout=2).status == 200: return p
        except Exception: pass
        time.sleep(2)
    p.kill(); raise RuntimeError("engine not ready in 600 s")
def stop_engine(p):
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill()
def post(path, body, timeout=3600):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
_TC = {}
def ntok(text):
    k = (len(text), hash(text))
    if k not in _TC: _TC[k] = len(post("/tokenize", {"content": text}, 900)["tokens"])
    return _TC[k]
def conv_tokens(msgs): return sum(ntok(m["content"]) + 6 for m in msgs) + 4
SCHEMA = {"type": "object", "properties": {"thought": {"type": "string"}, "action": {"type": "string", "enum": ["list", "read", "search", "write", "edit", "run", "plan", "note", "done"]},
          "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}, "pattern": {"type": "string"}, "content": {"type": "string"},
          "old": {"type": "string"}, "new": {"type": "string"}, "code": {"type": "string"}, "text": {"type": "string"}, "answer": {"type": "string"}}, "required": ["thought", "action"]}
def chat(msgs, schema=True, max_tokens=None, temperature=0, seed=1, sch=None):
    body = {"messages": msgs, "temperature": temperature, "seed": seed, "max_tokens": max_tokens or A.max_tokens, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    if schema: body["response_format"] = {"type": "json_schema", "json_schema": {"name": "action", "schema": sch or SCHEMA}}
    t0 = time.time(); d = post("/v1/chat/completions", body); ch = d["choices"][0]; tm = d.get("timings") or {}; us = d.get("usage") or {}
    return ch["message"].get("content") or "", {"wall": round(time.time() - t0, 2), "prompt_tokens": us.get("prompt_tokens"), "completion_tokens": us.get("completion_tokens"),
            "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
            "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"), "finish": ch.get("finish_reason")}
# ---------------------------------------------------------------- tools (identical in every mode; output caps per mode)
WRITABLE = ("larkspur/", "legacy/", "assets/", "docs/adr/", "tests/", "notes/")
CAPS = {"harness": {"read": 6000, "search": 3000, "out": 2000, "err": 1500, "list": 3000}}
CAPS["harness_ac"] = CAPS["harness"]
CAPS["base"] = CAPS["nvidia"] = {"read": 16000, "search": 8000, "out": 6000, "err": 3000, "list": 6000}
def clip(s, n): s = str(s); return s if len(s) <= n else s[: max(0, n - 40)] + f" ...[{len(s) - n + 40} more chars cut]"
def tclip(s, n): s = str(s); return s if len(s) <= n else f"[{len(s) - n + 40} earlier chars cut]... " + s[-max(0, n - 40):]
def files_of(ws): return sorted(f for f in ws.rglob("*") if f.is_file() and "_check" not in f.relative_to(ws).parts)
def rel(ws, f): return f.relative_to(ws).as_posix()
def ftok(ws, f):
    r = rel(ws, f)
    return MTOK[r] if r in MTOK and (MAT / r).read_bytes() == f.read_bytes() else max(1, f.stat().st_size // 3)
def file_list(ws, cap):
    return clip("\n".join(f"{rel(ws, f)}  ({len(f.read_text(encoding='utf-8', errors='replace').splitlines())} lines, ~{ftok(ws, f):,} tokens)" for f in files_of(ws)) or "(no files yet)", cap)
def safe(ws, p):
    p = str(p or "").replace("\\", "/").strip()
    while p.startswith("./") or p.startswith("/"): p = p[1:] if p.startswith("/") else p[2:]
    full = (ws / p).resolve()
    if not (full == ws.resolve() or str(full).startswith(str(ws.resolve()) + os.sep)) or "_check" in Path(p).parts: raise ValueError(f"path outside the project: {p!r}")
    return p, full
def run_code(ws, code, C):
    inputs = {rel(ws, f): f.read_bytes() for f in files_of(ws)}; inputs[".agent_run.py"] = code.encode("utf-8")
    main = ("import os, sys\nos.chdir('/work/in'); sys.path.insert(0, '/work/in'); sys.argv = ['run.py']\n"
            "src = open('/work/in/.agent_run.py', encoding='utf-8').read()\nexec(compile(src, 'run.py', 'exec'), {'__name__': '__main__', '__file__': '/work/in/run.py'})\n")
    r = sbx(main, inputs, timeout_s=60, mem_mb=2048, max_stdout=1 << 20)
    dec = lambda x: (x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x or ""))
    return (f"exit code {r.get('exit_code')}" + (" (killed: 60 s time limit)" if r.get("timed_out") else "") + (f" | sandbox error: {r.get('error')}" if r.get("error") else "") +
            f"\nstdout:\n{clip(dec(r.get('stdout')), C['out'])}\nstderr:\n{tclip(dec(r.get('stderr')), C['err'])}")
def tool(mode, ws, a, st):
    act = a.get("action"); C = CAPS[mode]
    try:
        if act == "list":
            p, full = safe(ws, a.get("path", ""))
            if not full.exists(): return f"error: no such folder {p!r}"
            fl = [f for f in files_of(ws) if full == ws.resolve() or f.resolve() == full or str(f.resolve()).startswith(str(full) + os.sep)]
            return clip("\n".join(f"{rel(ws, f)}  ({len(f.read_text(encoding='utf-8', errors='replace').splitlines())} lines, ~{ftok(ws, f):,} tokens)" for f in fl) or "(empty)", C["list"])
        if act == "read":
            p, full = safe(ws, a.get("path"))
            if not full.is_file(): return f"error: no such file {p!r}"
            lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
            off = max(1, int(a.get("offset") or 1)); lim = max(1, min(400, int(a.get("limit") or 200))); chunk = lines[off - 1: off - 1 + lim]; keep, n = [], 0
            for l in chunk:
                if n + len(l) + 1 > C["read"]: break
                keep.append(l); n += len(l) + 1
            if not keep and chunk: keep = [chunk[0][: C["read"]]]
            cut = f" (cut at {C['read']} characters)" if len(keep) < len(chunk) or (keep and chunk and keep[0] != chunk[0]) else ""
            return f"{p} lines {off}-{off + len(keep) - 1} of {len(lines)}{cut}:\n" + "\n".join(keep) if keep else f"{p}: no lines at offset {off} (the file has {len(lines)} lines)"
        if act == "search":
            pat = str(a.get("pattern") or "")
            if not pat: return "error: empty pattern"
            try: rx = re.compile(pat, re.I)
            except re.error: rx = re.compile(re.escape(pat), re.I)
            p, full = safe(ws, a.get("path", ""))
            fl = [full] if full.is_file() else [f for f in files_of(ws) if full == ws.resolve() or str(f.resolve()).startswith(str(full) + os.sep)]
            hits, total = [], 0
            for f in fl:
                for i, l in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(l):
                        total += 1
                        if len(hits) < 50: hits.append(f"{rel(ws, f)}:{i}: {l[:240]}")
            return clip(f"{total} matching lines" + (" (first 50 shown)" if total > 50 else "") + (":\n" + "\n".join(hits) if hits else ""), C["search"])
        if act in ("write", "edit"):
            p, full = safe(ws, a.get("path"))
            if not (p.startswith(WRITABLE) or p == "CHANGELOG.md") or p.endswith("/"): return f"error: {p!r} is read-only (you may write under {', '.join(WRITABLE)} and CHANGELOG.md)"
            if act == "write":
                c = a.get("content")
                if not isinstance(c, str): return "error: write needs content"
                full.parent.mkdir(parents=True, exist_ok=True)
                with open(full, "w", encoding="utf-8", newline="") as fh: fh.write(c)
                return f"wrote {p} ({len(c.splitlines())} lines, {len(c)} chars)"
            if not full.is_file(): return f"error: no such file {p!r}"
            old, new = a.get("old"), a.get("new")
            if not isinstance(old, str) or not old or not isinstance(new, str): return "error: edit needs old and new"
            t = full.read_text(encoding="utf-8"); k = t.count(old)
            if k != 1: return f"error: the old text occurs {k} times in {p} (it must occur exactly once)"
            with open(full, "w", encoding="utf-8", newline="") as fh: fh.write(t.replace(old, new, 1))
            return f"edited {p}"
        if act == "run":
            code = a.get("code")
            if not isinstance(code, str) or not code.strip(): return "error: run needs code"
            return run_code(ws, code, C)
        if act in ("plan", "note"):
            t = str(a.get("text") or "")
            if mode.startswith("harness"):
                if act == "plan": st["plan"] = clip(t, 2500); return "plan updated"
                st["notes"].append(clip(t, 3000)); return "note saved"
            return "ok"
        return f"error: unknown action {act!r}"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"
# ---------------------------------------------------------------- prompts
SYS = ("You are the software engineer of Larkspur Bakeries (8 stores). You work on one project over many requests from your manager. The project folder "
       "holds the brief, documents, data exports, logs and pictures; new files arrive with the requests. The manager is not available for questions: make "
       "sensible decisions yourself.\nEach turn, reply with ONE action as a JSON object: {\"thought\": \"<one or two short sentences>\", \"action\": \"<name>\", ...fields}.\nActions:\n"
       "- list {\"path\"}: list the files under a folder (\"\" = the whole project) with their sizes.\n"
       "- read {\"path\", \"offset\", \"limit\"}: show lines offset..offset+limit-1 of a text file (at most 400 lines and {READ} characters per read).\n"
       "- search {\"pattern\", \"path\"}: case-insensitive regular-expression search in a file or folder; shows matching lines with line numbers (at most 50).\n"
       "- write {\"path\", \"content\"}: create or overwrite a file. You may write under larkspur/, legacy/, assets/, docs/adr/, tests/, notes/ and CHANGELOG.md; everything else is read-only.\n"
       "- edit {\"path\", \"old\", \"new\"}: replace the exact text old (it must occur exactly once in the file) with new.\n"
       "- run {\"code\"}: run Python 3 code (standard library) with the project folder as the working directory, e.g. to test your code on the data. The folder is "
       "read-only here (change files with write/edit); 60 s limit; you see stdout and stderr.\n{PLAN_NOTE}\n"
       "- done {\"answer\"}: the current request is complete. answer = one or two sentences on what you did, or - when the request asks a question - the answer.\n"
       "Check your work (run your code on real inputs) before done. At most {TURNS} actions per request.")
PN = {"harness": ("- plan {\"text\"}: replace your plan (shown to you every turn).\n- note {\"text\"}: save a note (your latest 4 notes are shown every turn). Your older "
                  "history is shortened, so note the decisions, facts and file locations you will need later."),
      "base": "- plan {\"text\"} / note {\"text\"}: write down your plan or a note.", "nvidia": "- plan {\"text\"} / note {\"text\"}: write down your plan or a note."}
PN["harness_ac"] = PN["harness"]
def system_for(mode): return SYS.replace("{READ}", str(CAPS[mode]["read"])).replace("{PLAN_NOTE}", PN[mode]).replace("{TURNS}", str(A.turns))
COMPACT = ("Stop work. Write only a concise handoff recap; do not call tools.\n"
           "The conversation will reset, and the system prompt, the project brief, the current request, and the recap will be provided again. The files in "
           "the project folder stay as they are; this conversation will be gone - only this recap carries it.\n"
           "Preserve what your next stretch needs:\n"
           "1. Current progress and best answer/result, separating verified facts from assumptions.\n"
           "2. Relevant evidence with exact values and source locations; changes already made, if any, with paths and verification status.\n"
           "3. What was solved, what worked, what remains unresolved, what failed, and useful commands already tried.\n"
           "4. Remaining plan - outstanding subgoals, in execution order; the immediate next command or edit; and the condition for completion.\n"
           "If important output was truncated, name a narrow command to retrieve the missing part. Do not invent observations or repeat the full task.\n"
           "When the task is complete, finish with done as the system prompt describes.\nWrite the recap as plain text (no JSON).")
def brief(ws): return (ws / "docs/brief.md").read_text(encoding="utf-8") if (ws / "docs/brief.md").exists() else None
def newfiles_line(ws, step): return ("Files that arrived with this request: " + ", ".join(f"{f} (~{MTOK.get(f, 0):,} tokens)" for f in step["files"])) if step["files"] else ""
def harness_prompt(ws, st, step):
    parts = []
    b = brief(ws)
    if b: parts.append("PROJECT BRIEF (docs/brief.md):\n" + b.strip())
    parts.append(f"CURRENT REQUEST (request {step['id']} of the project):\n{step['request']}" + ("\n" + newfiles_line(ws, step) if step["files"] else ""))
    parts.append("PROJECT FILES:\n" + file_list(ws, 6000))
    parts.append("YOUR PLAN:\n" + (st["plan"] or "(none yet)"))
    parts.append("YOUR NOTES (latest 4):\n" + ("\n".join("- " + n for n in st["notes"][-4:]) or "(none yet)"))
    h = st["hist"]
    if len(h) > 14: h = [clip(x.replace("\n", " "), 160) for x in h[:-12]] + h[-12:]       # harness3 SUPERVISED clipping
    parts.append("HISTORY (your earlier actions and their results; entries older than the last 12 are shortened):\n" + ("\n".join(h) or "(empty)"))
    parts.append("Reply with ONE action as JSON.")
    return "\n\n".join(parts)
BLOCK, AC_MAX = 8, 40000
def harness_ac_messages(ws, st, step, sysm):
    """Cache-friendly harness (12-06 fix v2). Bonsai is a hybrid model (DeltaNet layers): the server can resume a cached prompt only from
    checkpoints it saves at the start of the last user message / near the prompt end, so any change in the MIDDLE of the prompt means re-reading
    everything after the last checkpoint (v1, which only reordered the prompt, still re-read ~10-16k per action). v2 delivers the harness as a
    conversation that only grows at its end: every BLOCK actions (or past AC_MAX tokens) the prompt is rebuilt as the exact original harness
    prompt (brief, request, files, plan, latest 4 notes, history clipped by the harness rule); in between each action appends one user message =
    the tool result (harness caps) + the plan / notes / request only when they changed. The model's raw replies stay as assistant messages."""
    conv = st.get("conv") or []
    rebuild = not conv or conv[-1]["role"] != "assistant" or st.get("since_rebuild", 0) >= BLOCK
    if not rebuild: rebuild = conv_tokens([{"role": "system", "content": sysm}] + conv) > AC_MAX
    if rebuild:
        st["conv"] = [{"role": "user", "content": harness_prompt(ws, st, step)}]; st["since_rebuild"] = 0; st["pending"] = None
        st["shown"] = {"req": step["id"], "plan": st["plan"], "nn": len(st["notes"])}; st["rebuilds"] = st.get("rebuilds", 0) + 1
    else:
        sh, parts = st["shown"], []
        if st.get("pending") is not None: parts.append("RESULT:\n" + st["pending"])
        if sh["req"] != step["id"]:
            parts.append(f"CURRENT REQUEST (request {step['id']} of the project):\n{step['request']}" + ("\n" + newfiles_line(ws, step) if step["files"] else "")); sh["req"] = step["id"]
        if sh["plan"] != st["plan"]: parts.append("YOUR PLAN:\n" + (st["plan"] or "(none yet)")); sh["plan"] = st["plan"]
        if sh["nn"] != len(st["notes"]): parts.append("YOUR NOTES (latest 4):\n" + "\n".join("- " + n for n in st["notes"][-4:])); sh["nn"] = len(st["notes"])
        parts.append("Reply with ONE action as JSON.")
        st["conv"].append({"role": "user", "content": "\n\n".join(parts)}); st["pending"] = None
    return [{"role": "system", "content": sysm}] + st["conv"]
def base_step_message(ws, step, budget):
    head = f"REQUEST {step['id']}: {step['request']}"; blocks = []
    for f in sorted(step["files"], key=lambda f: MTOK.get(f, 0)):
        t = (MAT / f).read_text(encoding="utf-8"); blocks.append(f"\n\n=== FILE {f} ({len(t.splitlines())} lines) ===\n{t}\n=== END OF FILE {f} ===")
    msg = head + "".join(blocks); cap = int(0.6 * budget); cut = 0
    n = ntok(msg)
    while n > cap:                                                       # chat apps cut uploads that do not fit
        keep = int(len(msg) * cap / n * 0.97); cut += n - cap
        msg = msg[:keep] + "\n[... the rest of the attached files was cut here: it did not fit in the context window ...]"; n = ntok(msg)
    return msg, cut
def base_fit(msgs, protect, sys_tok, budget, tok):
    """Chat-app 'truncate middle': when the prompt passes the window, drop the oldest messages (never the current request = msgs[protect], always
    keeping the latest action + its result) until it is under 75% of the window. Returns (msgs, protect, dropped, tokens)."""
    size = lambda ms: sys_tok + sum(tok(m["content"]) + 6 for m in ms) + 4
    n = size(msgs)
    if n <= budget: return msgs, protect, 0, n
    msgs = list(msgs); drop = 0
    while n > 0.75 * budget:
        idx = next((i for i in range(len(msgs)) if i != protect), None)
        if idx is None or (idx > protect and len(msgs) - protect <= 3): break
        msgs.pop(idx); drop += 1
        if idx < protect: protect -= 1
        n = size(msgs)
    return msgs, protect, drop, n
REPEAT_MSG = ("error: you just did exactly this action and nothing has changed since - its result is above. Do something different "
              "(for example write or fix code, run it, or finish with done).")
REPEAT_NOTE = ("WARNING: your reply repeated your previous action exactly ({act}). That action was already done and nothing has changed since - "
               "its result is above. Reply with a DIFFERENT action (for example write or fix code, run it, or finish with done).")
def action_key(a): return json.dumps({k: v for k, v in a.items() if k != "thought"}, sort_keys=True, ensure_ascii=False)
def is_repeat(st, a):
    """Broken-record guard (12-07): True when the action equals the last action RUN in this request (thought
    ignored) - nothing changed in between, so it would return the same result."""
    return action_key(a) == st.get("last_key")
def parse_action(reply):
    try: a = json.loads(reply)
    except Exception: return None
    return a if isinstance(a, dict) else None
def action_line(a):
    x = {k: v for k, v in a.items() if k != "thought"}
    for k in ("content", "code", "old", "new", "text", "answer"):
        if k in x and isinstance(x[k], str) and len(x[k]) > 300: x[k] = x[k][:300] + f"...[{len(x[k]) - 300} more chars]"
    return json.dumps(x, ensure_ascii=False)
# ---------------------------------------------------------------- checks (verifier sandbox)
def run_checks(ws, step_key, answer=""):
    inputs = {rel(ws, f): f.read_bytes() for f in files_of(ws) if not rel(ws, f).startswith(("data/", "logs/"))}
    for f in ("scenario.py", "checks.py"): inputs["_check/" + f] = (D / f).read_bytes()
    inputs["_check/truth.json"] = json.dumps(TRUTH).encode(); inputs["_check/answer.txt"] = (answer or "").encode("utf-8")
    r = sbx(f"import sys; sys.path.insert(0, '/work/in/_check'); import checks; checks.main({step_key!r})", inputs, timeout_s=180, mem_mb=1024, max_stdout=1 << 20)
    out = r.get("stdout") or ""; out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out; k = out.rfind("@@CHECKS@@")
    if k < 0: return [{"name": "checks ran", "ok": False, "detail": f"no check output: exit {r.get('exit_code')} {str(r.get('stderr'))[-300:]} {r.get('error')}"}]
    return json.loads(out[k + 10:].strip().splitlines()[0])
# ---------------------------------------------------------------- one mode
def save(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, path)
def append(path, obj):
    with LK, open(path, "a", encoding="utf-8") as fh: fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
def run_mode(mode):
    MD = RUN / mode; ws = MD / "ws"; ws.mkdir(parents=True, exist_ok=True); SP = MD / "state.json"
    if (MD / "final.json").exists() or (MD / "DONE").exists(): L(f"{mode}: already complete, skipped"); return
    sysm = system_for(mode); budget = CTX[mode] - A.max_tokens - 1024
    st = json.load(open(SP, encoding="utf-8")) if SP.exists() else {"si": 0, "turn": 0, "msgs": [], "hist": [], "plan": "", "notes": [], "since_reset": 0, "step_started": False,
                                                                      "protect": None, "elapsed": 0.0, "compactions": 0, "dropped": 0, "cut": 0, "last": None}
    if SP.exists(): L(f"RESUME {mode}: request index {st['si']} action {st['turn']}")
    ST["mode"] = mode
    while st["si"] < len(STEPS):
        step = STEPS[st["si"]]; ST["step"] = step["id"]
        if not st["step_started"]:
            for f in step["files"]:
                (ws / f).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(MAT / f, ws / f)
            if mode == "base":
                msg, cut = base_step_message(ws, step, budget); st["cut"] += cut; st["msgs"].append({"role": "user", "content": msg}); st["protect"] = len(st["msgs"]) - 1
                if cut: L(f"  base request {step['id']}: attachments cut by {cut:,} tokens to fit", "live.log")
            elif mode == "nvidia":
                st["msgs"].append({"role": "user", "content": f"REQUEST {step['id']}: {step['request']}" + ("\n\n" + newfiles_line(ws, step) if step["files"] else "")})
            else:
                st["hist"].append(f"--- REQUEST {step['id']}: {step['request']}")
            st["step_started"] = True; st["step_t0_elapsed"] = st["elapsed"]; st["answer"] = None; st["last_key"] = None; save(SP, st)
            L(f"[{mode}] request {step['id']} started ({len(step['files'])} new files, {sum(MTOK.get(f, 0) for f in step['files']):,} tokens of material)", "live.log")
        while st["answer"] is None and st["turn"] < A.turns:
            if PAUSE.exists(): save(SP, st); L(f"PAUSED in {mode} at request {step['id']} action {st['turn']}"); return "paused"
            ST["turn"] = st["turn"] + 1; rec = {"mode": mode, "step": step["id"], "turn": st["turn"] + 1}; t_turn = time.time()
            if mode == "harness_ac":
                msgs = harness_ac_messages(ws, st, step, sysm)
            elif mode == "harness":
                msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": harness_prompt(ws, st, step)}]
            elif mode == "base":
                st["msgs"], st["protect"], drop, n = base_fit(st["msgs"], st["protect"], ntok(sysm), budget, ntok)
                if drop: st["dropped"] += drop; rec["dropped"] = drop; L(f"  base: dropped {drop} oldest messages -> {n:,} tokens", "live.log")
                msgs = [{"role": "system", "content": sysm}] + st["msgs"]
            else:
                n = conv_tokens([{"role": "system", "content": sysm}] + st["msgs"])
                if n > A.thr and st["since_reset"] >= 3:                  # the paper's EoCC handoff
                    ST["stage"] = "compacting"; cm = list(st["msgs"])
                    if cm[-1]["role"] == "user": cm[-1] = {"role": "user", "content": cm[-1]["content"] + "\n\n" + COMPACT}
                    else: cm.append({"role": "user", "content": COMPACT})
                    recap, info = chat([{"role": "system", "content": sysm}] + cm, schema=False, max_tokens=max(512, A.limit - A.thr))
                    st["compactions"] += 1; rec["compaction"] = dict(info, prompt_est=n, recap_chars=len(recap))
                    append(MD / "recaps.jsonl", {"step": step["id"], "turn": st["turn"] + 1, "prompt_est": n, "info": info, "recap": recap})
                    L(f"  nvidia: HANDOFF #{st['compactions']} at {n:,} tokens -> recap {info.get('completion_tokens')} tokens ({info['wall']} s)", "live.log")
                    b = brief(ws)
                    st["msgs"] = [{"role": "user", "content": (("PROJECT BRIEF (docs/brief.md):\n" + b.strip() + "\n\n") if b else "") +
                                   "HANDOFF RECAP (you wrote this just before your context was reset; the earlier conversation is gone):\n" + recap.strip() +
                                   f"\n\nCURRENT REQUEST {step['id']}: {step['request']}" + ("\n\n" + newfiles_line(ws, step) if step["files"] else "")}]
                    st["since_reset"] = 0; ST["stage"] = "running"
                msgs = [{"role": "system", "content": sysm}] + st["msgs"]
            ST["stage"] = "model"; rec["ctx_est"] = conv_tokens(msgs); ST["ctx"] = rec["ctx_est"]
            try: reply, info = chat(msgs)
            except Exception as e:
                L(f"MODEL CALL FAILED in {mode} request {step['id']}: {type(e).__name__}: {e}"); save(SP, st); raise
            rec.update(info); ST["stage"] = "tool"
            a = parse_action(reply)
            if A.repeat_guard and a is not None and a.get("action") != "done" and is_repeat(st, a):
                for k in range(3):                                         # re-ask with a warning, sampled (greedy would repeat itself)
                    m2 = list(msgs); m2[-1] = {"role": m2[-1]["role"], "content": m2[-1]["content"] + "\n\n" + REPEAT_NOTE.format(act=action_line(a))}
                    sch = None if k == 0 else dict(SCHEMA, properties=dict(SCHEMA["properties"], action={"type": "string", "enum": [x for x in SCHEMA["properties"]["action"]["enum"] if x != a.get("action")]}))
                    reply2, info2 = chat(m2, temperature=0.7, seed=101 + k, sch=sch); st["retries"] = st.get("retries", 0) + 1; rec["retries"] = k + 1   # retry 2-3: that action type not offered
                    for f in ("wall", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "completion_tokens"): rec[f] = (rec.get(f) or 0) + (info2.get(f) or 0)
                    a2 = parse_action(reply2)
                    if a2 is not None and (a2.get("action") == "done" or not is_repeat(st, a2)): reply, a = reply2, a2; break
                else: rec["blocked"] = True
                info = dict(info, **{f: rec[f] for f in ("wall", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")})
                L(f"  guard: repeat of {clip(action_line(a), 80)} -> {'blocked after 3 retries' if rec.get('blocked') else 'changed after ' + str(rec['retries']) + ' retry(ies)'}", "live.log")
            if a is None: res = f"error: your reply was not one valid JSON object (finish reason: {info.get('finish')}); reply with ONE action as JSON."; rec["action"] = "invalid"
            elif a.get("action") == "done": res = None; st["answer"] = str(a.get("answer") or ""); rec["action"] = "done"
            elif rec.get("blocked"): res = REPEAT_MSG; rec["action"] = "repeat-blocked"; rec["path"] = a.get("path"); st["blocked"] = st.get("blocked", 0) + 1
            else: res = tool(mode, ws, a, st); rec["action"] = a.get("action"); rec["path"] = a.get("path"); st["last_key"] = action_key(a)
            if mode == "harness_ac":
                st["conv"].append({"role": "assistant", "content": reply}); st["since_rebuild"] = st.get("since_rebuild", 0) + 1; st["pending"] = res
            if mode.startswith("harness"):
                if a is not None and a.get("action") != "done": st["hist"].append(f"[{step['id']}.{st['turn'] + 1}] {action_line(a)}\n-> {res}")
                elif a is None: st["hist"].append(f"[{step['id']}.{st['turn'] + 1}] (invalid reply)\n-> {res}")
            else:
                st["msgs"].append({"role": "assistant", "content": reply})
                if res is not None: st["msgs"].append({"role": "user", "content": "RESULT:\n" + res}); st["since_reset"] += 1
            st["turn"] += 1; rec["tool_s"] = round(time.time() - t_turn - info["wall"], 2); st["elapsed"] += time.time() - t_turn
            append(MD / "turns.jsonl", rec); save(SP, st)
            pt, pn, pm, dn, dm = info.get("prompt_tokens") or 0, info.get("prompt_n") or 0, info.get("prompt_ms") or 0, info.get("predicted_n") or 0, info.get("predicted_ms") or 0
            L(f"[{mode} r{step['id']} a{st['turn']}] {rec['action']} {clip(rec.get('path') or '', 60)} | ctx {pt:,} | read {pn:,} tok {pm / 1000:.1f} s | wrote {dn} tok {dm / 1000:.1f} s"
              f" ({dn / max(dm / 1000, 1e-3):.0f} tok/s) | {info['wall']:.0f} s" + (f" | {clip(res.splitlines()[0] if res else '', 90)}" if res else f" | DONE: {clip(st['answer'], 120)}"), "live.log")
        ST["stage"] = "checking"; ans = st["answer"] or ""
        res = run_checks(ws, step["id"], ans); ok = sum(x["ok"] for x in res)
        append(MD / "steps.jsonl", {"step": step["id"], "kind": step["kind"], "turns": st["turn"], "finished": st["answer"] is not None, "answer": ans,
                                    "seconds": round(st["elapsed"] - st["step_t0_elapsed"], 1), "pass": ok, "n": len(res), "checks": res})
        L(f"[{mode}] request {step['id']} {'done' if st['answer'] is not None else 'OUT OF ACTIONS'} in {st['turn']} actions, {st['elapsed'] - st['step_t0_elapsed']:.0f} s -> checks {ok}/{len(res)}"
          + ("" if ok == len(res) else f" | failed: {[x['name'] for x in res if not x['ok']][:4]}"), "live.log")
        if mode.startswith("harness"): st["hist"].append(f"--- REQUEST {step['id']} DONE: {ans}")
        st["si"] += 1; st["turn"] = 0; st["step_started"] = False; st["answer"] = None; ST["stage"] = "running"; save(SP, st)
    if STEPS[-1]["id"] == 21:
        res = run_checks(ws, "final"); save(MD / "final.json", {"pass": sum(x["ok"] for x in res), "n": len(res), "checks": res, "elapsed": st["elapsed"],
                                                                 "compactions": st["compactions"], "dropped": st["dropped"], "cut": st["cut"]})
        L(f"[{mode}] FINAL STATE: {sum(x['ok'] for x in res)}/{len(res)} checks | {st['elapsed'] / 60:.1f} min", "live.log")
    else: (MD / "DONE").write_text("probe done", encoding="utf-8")
def main():
    threading.Thread(target=beat, daemon=True).start(); p = None; rc = 0
    try:
        L(f"=== milloop {A.tag}: modes {A.modes}, requests {STEPS[0]['id']}-{STEPS[-1]['id']}, ctx {CTX}, {A.turns} actions per request"); cur = None
        for mode in A.modes.split(","):
            if (RUN / mode / "final.json").exists() or (RUN / mode / "DONE").exists(): L(f"{mode}: already complete, skipped"); continue
            if cur != CTX[mode]:                                          # each mode on its real-use server: daily launcher (64k) or 128k + 8-bit KV
                ST["stage"] = "engine"; stop_engine(p); p = start_engine(CTX[mode]); cur = CTX[mode]
                L(f"engine up for {mode}: {(RUN / 'engine_cmd.txt').read_text(encoding='utf-8')}")
            if run_mode(mode) == "paused": rc = 3; break
    except Exception:
        L("CRASH:\n" + traceback.format_exc()); rc = 2
    finally:
        ST["end"] = True; stop_engine(p); L(f"=== exit {rc}")
    sys.exit(rc)
if __name__ == "__main__": main()
