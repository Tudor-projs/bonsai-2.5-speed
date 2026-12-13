r"""bonsai.py - start the Bonsai engine with a context policy (2026-12-07; start modes + long-answer handover 2026-12-13).

    python launch\bonsai.py                     (no options: a small menu asks for the mode)
    python launch\bonsai.py normal | harness | nvidia
    python launch\bonsai.py custom [--context-policy harness|handoff|off] [--think-budget N] [...] [-- extra llama-server args]

Start modes (each sets a known-good setup; the menu and the log print what was chosen):
  normal   long context, no compaction: engine at 114,688 tokens (112k) with the 8-bit cache and the q8-reading attention (DAILY4B_FA_Q8).
           Long answers (e.g. 80k tokens of thinking) run uncut at ~100 tok/s deep into the answer.
  harness  our context policy (below) with its published settings, engine at 64k f16, plus the long-answer handover.
  nvidia   NVIDIA's EoCC handoff policy (below) with its published settings, engine at 64k f16, plus the long-answer handover.
  custom   any of the options below; options not given keep the harness-mode defaults.
Options without a mode word also mean custom (old command lines keep working).

Long-answer handover (--think-budget, on in harness / nvidia / custom; 0 = off): one answer that would outgrow the engine's window
(long thinking on a hard problem) is written in pieces. The request carries the rule (budget per context, hand off at 90%); the model
sees its token use only when it gets close (--budget-warn, default 80% and 90%) and at 90% writes a handoff note to itself; the answer
continues in a fresh context that holds the request plus that note as the model's own earlier reasoning (not as new user text, so it
continues instead of starting over). At 100% the harness asks for the note itself. Requests with tools are passed through unchanged.

Starts llama-server from launch\serve_bonsai.cmd on an internal port and serves the same OpenAI-compatible API on --port. Every
conversation is kept short, so the model stays in its fast range however long the chat runs; apps need no change.

Compaction runs in the dead time after each reply: the moment a reply ends (while the user reads it) the context layer decides whether
the conversation needs shortening, does it in the background, and pre-loads the shortened prompt into the engine's cache. The next
message then only has its own new tokens to read. (If the next request arrives before that work is done, it waits only for the rest.)

  harness  (default) recent messages stay in full; older ones become one short line each (role + first 160 characters) in an "earlier
           conversation" block. When the full part passes --clip-at tokens it is shortened to about --clip-to; when the one-line block
           passes --fold-at tokens its oldest lines are folded into model-written "long-term notes". So the prompt stays bounded however
           long the chat runs, and between compactions it only grows at its end (the cache keeps it - needed on hybrid models such as
           Bonsai, whose DeltaNet layers cannot be rewound).
  handoff  NVIDIA's EoCC (arXiv 2611.05306): when the conversation passes --recap-at tokens the model writes a recap (the paper's G.2
           prompt, adapted to chat) and the conversation continues from system + recap + the newest messages.
  off      pass-through (plain llama-server: the conversation grows until the window is full).
Hard limit (both policies): a request that would still exceed --max-context is shortened on the spot.
Everything except /v1/chat/completions (and /chat/completions) is passed through unchanged."""
import argparse, hashlib, http.client, json, os, re, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--context-policy", choices=["harness", "handoff", "off"], default="harness")
ap.add_argument("--thinking", choices=["auto", "on", "off"], default="auto", help="auto = whatever the app sends (Bonsai's chat template thinks by default, effort xhigh); on / off = force it for every chat request. Background notes and recaps never think.")
ap.add_argument("--port", type=int, default=8097, help="public port (apps connect here)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--engine-port", type=int, default=8098, help="internal llama-server port")
ap.add_argument("--max-context", type=int, default=28000, help="hard limit per request (tokens)")
ap.add_argument("--clip-at", type=int, default=16000, help="harness: shorten when the full-text part passes this (tokens)")
ap.add_argument("--clip-to", type=int, default=6000, help="harness: ... down to about this (tokens)")
ap.add_argument("--fold-at", type=int, default=6000, help="harness: fold the oldest one-line summaries into notes past this (tokens)")
ap.add_argument("--clip", type=int, default=160, help="harness: characters kept per older message")
ap.add_argument("--recap-at", type=int, default=18000, help="handoff: write a recap once the conversation passes this (tokens)")
ap.add_argument("--recap-tokens", type=int, default=8000, help="longest handoff recap the model may write")
ap.add_argument("--notes-tokens", type=int, default=1200, help="harness: longest long-term notes the model may write (keeps background steps short)")
ap.add_argument("--mode", choices=["normal", "harness", "nvidia", "custom"], default=None, help="start mode (also accepted as the first word); none = menu")
ap.add_argument("--long-context", action="store_true", help="engine at 114,688 tokens (112k) with the 8-bit cache (-ctk/-ctv q8_0) and DAILY4B_FA_Q8 (set by mode normal); 128k spills out of a 16 GB card and runs ~25% slower")
ap.add_argument("--think-budget", type=int, default=50000, help="long-answer handover: tokens one context may use for an answer before the model writes a handoff note (0 = off)")
ap.add_argument("--budget-warn", default="0.8,0.9", help="long-answer handover: show the model its token use at these fractions of the budget; at the last one it writes its handoff note")
ap.add_argument("--handover-tokens", type=int, default=4000, help="long-answer handover: longest handoff note")
ap.add_argument("--max-handovers", type=int, default=6, help="long-answer handover: after this many notes the model is asked to answer")
ap.add_argument("--note-check", type=int, default=1000, help="long-answer handover: after the last warning, look for a finished handoff note every N tokens")
ap.add_argument("--resume-think", type=int, default=1000, help="long-answer handover: after a handover the model must keep reasoning for at least this many tokens (it cannot close its thinking straight after reading its note)")
ap.add_argument("--no-loop-guard", action="store_true", help="do not add the loop guard to thinking-off requests (see LOOP_GUARD)")
ap.add_argument("--launcher", default=os.path.join(HERE, "serve_bonsai.cmd"))
ap.add_argument("--no-engine", action="store_true", help="do not start llama-server (one is already running on --engine-port)")
ap.add_argument("--log", default=os.path.join(HERE, "bonsai_context.log"))
MODES = {"normal": dict(context_policy="off", long_context=True, think_budget=0),
         "harness": dict(context_policy="harness", long_context=False, think_budget=50000),
         "nvidia": dict(context_policy="handoff", long_context=False, think_budget=50000)}
MODE_TEXT = {"normal": "normal: 112k context, 8-bit cache + q8-reading attention, no compaction",
             "harness": "handover / ours: harness context policy (published settings), 64k f16 engine, long-answer handover",
             "nvidia": "handover / NVIDIA: EoCC handoff policy (published settings), 64k f16 engine, long-answer handover",
             "custom": "custom: your options; the rest keep the harness-mode defaults"}
def menu(ask=input):
    """No options given: ask for the mode. Returns (mode, extra option words for custom)."""
    print("Bonsai start mode:\n  1  normal    (112k context, long answers in one pass, no compaction)\n  2  handover  (keeps long chats short)\n  3  custom    (your own options)")
    c = ask("choose 1-3 [1]: ").strip() or "1"
    if c.startswith("2"):
        h = ask("handover: a = ours (harness), b = NVIDIA (EoCC) [a]: ").strip().lower() or "a"
        return ("nvidia" if h.startswith("b") else "harness"), []
    if c.startswith("3"):
        import shlex
        return "custom", shlex.split(ask("options (e.g. --context-policy handoff --recap-at 20000 -- -c 98304), empty = harness defaults: "), posix=False)
    return "normal", []
def parse_cli(argv, ask=None):
    """Mode word / --mode / menu -> namespace + extra llama-server args. Explicit options always win over the mode's presets."""
    argv = list(argv)
    if not argv and ask is not None: mode, more = menu(ask); argv = [mode] + more
    if argv and argv[0] in ("normal", "harness", "nvidia", "custom"): argv = ["--mode", argv[0]] + argv[1:]
    ex = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    a = ap.parse_args(own)
    if a.mode is None: a.mode = "custom" if own else "harness"
    given = {w.split("=")[0][2:].replace("-", "_") for w in own if w.startswith("--")}
    for k, v in MODES.get(a.mode, {}).items():
        if k not in given: setattr(a, k, v)
    return a, ex
if __name__ == "__main__":
    A, extra = parse_cli(sys.argv[1:], ask=input if sys.stdin.isatty() else None)
else:
    A = ap.parse_args([]); A.mode = "harness"; extra = []
ENGINE = f"http://127.0.0.1:{A.engine_port}"
LK = threading.Lock()
def log(m):
    with LK, open(A.log, "a", encoding="utf-8") as f: f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")
# ------------------------------------------------------------------ engine start
def parse_launcher(path):
    env, cmd = dict(os.environ), None; here = os.path.dirname(os.path.abspath(path)) + os.sep
    exp = lambda s: re.sub(r"%(\w+)%", lambda q: env.get(q.group(1), q.group(0)), s.replace("%~dp0", here))
    for l in open(path, encoding="utf-8", errors="replace").read().splitlines():
        s = l.strip(); d = re.match(r'(?i)if\s+not\s+defined\s+(\w+)\s+set\s+"?(\w+)=(.*?)"?\s*$', s); m = re.match(r'(?i)set\s+"?([A-Za-z0-9_]+)=(.*?)"?\s*$', s)
        if d:
            if d.group(1) not in os.environ: env[d.group(2)] = exp(d.group(3))
        elif m: env[m.group(1)] = exp(m.group(2))
        elif "llama-server.exe" in s and not s.lower().startswith("rem"): cmd = [exp(x.strip('"')) for x in re.findall(r'"[^"]*"|\S+', s.replace("%*", ""))]
    return env, cmd
def start_engine():
    env, cmd = parse_launcher(A.launcher)
    env.setdefault("DAILY4B_FA_Q8", "1")             # attention reads an 8-bit cache directly (no f16 copy per step); no effect on an f16 cache
    cmd[cmd.index("--port") + 1] = str(A.engine_port)
    if A.long_context and "-c" not in extra and "--ctx-size" not in extra: cmd += ["-c", "114688", "-ctk", "q8_0", "-ctv", "q8_0"]   # 112k: the largest that fits a 16 GB card without spilling
    cmd += extra
    log("engine: " + " ".join(cmd)); p = subprocess.Popen(cmd, env=env); t0 = time.time()
    while time.time() - t0 < 600:
        if p.poll() is not None: raise SystemExit(f"llama-server exited (code {p.returncode})")
        try:
            if urllib.request.urlopen(ENGINE + "/health", timeout=2).status == 200: return p
        except Exception: time.sleep(1)
    p.kill(); raise SystemExit("llama-server did not become ready in 600 s")
# ------------------------------------------------------------------ helpers (engine calls are replaceable for tests)
def post_json(path, body, timeout=3600):
    req = urllib.request.Request(ENGINE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
def template_text(msgs, body=None):
    extra_keys = {k: body[k] for k in ("tools", "chat_template_kwargs") if body and k in body}
    return post_json("/apply-template", dict(extra_keys, messages=msgs))["prompt"]
_TOK = {}
def ntok_text(s):
    k = hashlib.sha1(s.encode()).hexdigest()
    if k not in _TOK: _TOK[k] = len(post_json("/tokenize", {"content": s})["tokens"])
    return _TOK[k]
def count_view(msgs, body=None): return ntok_text(template_text(msgs, body))
def msg_tokens(m): return ntok_text(text_of(m)) + 6
def text_of(m):
    c = m.get("content")
    if isinstance(c, list): c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    s = c or ""
    for tc in m.get("tool_calls") or []:
        f = tc.get("function") or {}; s += f" [called {f.get('name')}({f.get('arguments', '')})]"
    return s
def clip(s, n): s = " ".join(str(s).split()); return s if len(s) <= n else s[: n - 3] + "..."
def with_prefix(msgs, prefix):
    if msgs and msgs[0].get("role") == "user" and isinstance(msgs[0].get("content"), str):
        return [dict(msgs[0], content=prefix + "\n\n" + msgs[0]["content"])] + msgs[1:]
    return [{"role": "user", "content": prefix}] + msgs
def split_system(msgs):
    k = 0
    while k < len(msgs) and msgs[k].get("role") in ("system", "developer"): k += 1
    return msgs[:k], msgs[k:]
def nkey(msgs):                     # conversation key: roles + text only, so a client's extra fields do not break the match
    return hashlib.sha256(json.dumps([(m.get("role"), text_of(m).strip()) for m in msgs], ensure_ascii=False).encode()).hexdigest()
def longest(store, sysm, rest):
    for k in range(len(rest), 0, -1):
        v = store.get(nkey(sysm + rest[:k]))
        if v is not None: return k, v
    return 0, None
PLACEHOLDER = "\u2063NEXT-MESSAGE\u2063"
# ------------------------------------------------------------------ policy: harness
PLANS = {}                          # key(prefix) -> {"c": first full message, "f": first message still shown as a line, "notes": str|None}
NOTES_SYS = "You keep concise long-term notes of a conversation."
NOTES_PROMPT = ("Below are the current long-term notes of a conversation and older messages (one line each). Rewrite them as updated long-term notes: "
                "keep every fact the user may need later (names, numbers, codes, decisions, preferences, open tasks) with exact values, and drop chatter. "
                "If a later message changes or corrects an earlier fact, keep only the newest value and note that it changed. "
                "Plain text, at most about 600 words.\n\nCURRENT NOTES:\n{notes}\n\nOLDER MESSAGES:\n{lines}")
FACTS_PROMPT = ("Below are the current long-term notes of a conversation and the FULL text of messages that are about to be shortened to one line each "
                "(the end of a long message would otherwise be lost). Rewrite the notes so nothing important is lost: keep every fact the user may need later "
                "(names, numbers, codes, decisions, instructions, preferences, open tasks) with exact values; for pasted documents a short summary is enough. "
                "If a message changes or corrects an earlier fact, replace the old value with the new one and note that it changed; never keep a replaced "
                "value as current. Put the facts first and short document summaries last; when space runs out, drop the oldest summaries, never a fact. "
                "Plain text, at most about 500 words.\n\nCURRENT NOTES:\n{notes}\n\nMESSAGES ABOUT TO BE SHORTENED:\n{lines}")
def clip_ht(s, n):
    """Head + tail clip (keeps the end of a long message, where corrections often sit)."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n * 2 // 3] + " [...] " + s[-(n // 3):]
def h_full_text(rest, a, b, budget=48000):
    """Full text of messages a..b-1 for the notes step before they are shortened; head+tail clip per message keeps it within about 12k tokens."""
    per = max(600, budget // max(1, b - a))
    return "\n\n".join(f"[{i + 1}] {rest[i].get('role')}: {clip_ht(text_of(rest[i]), min(per, 8000))}" for i in range(a, b))
def h_lines(rest, f, c): return [f"[{i + 1}] {rest[i].get('role')}: {clip(text_of(rest[i]), A.clip)}" for i in range(f, c)]
def h_build(sysm, rest, plan, cap_recent=None):
    c = min((plan or {}).get("c", 0), len(rest)); f = min((plan or {}).get("f", 0), c); notes = (plan or {}).get("notes")
    while 0 < c < len(rest) and rest[c].get("role") == "tool": c -= 1
    parts = []
    if notes: parts.append("LONG-TERM NOTES (the oldest part of this conversation, summarised):\n" + notes)
    lines = h_lines(rest, f, c)
    if lines: parts.append("EARLIER CONVERSATION (shortened: one line per message, oldest first):\n" + "\n".join(lines))
    recent = rest[c:]
    if cap_recent: recent = [dict(m, content=clip(m["content"], cap_recent)) if isinstance(m.get("content"), str) and len(m["content"]) > cap_recent and i < len(recent) - 1 else m for i, m in enumerate(recent)]
    return sysm + (with_prefix(recent, "\n\n".join(parts)) if parts else recent)
def h_replan(rest, plan, notes_writer, facts_writer=None):
    """New plan for a conversation whose full part grew past --clip-at: move the cut so the full part is about --clip-to; fold old lines if needed.
    facts_writer (2026-12-08): before messages become one-liners, the model reads their full text once and updates the notes (a correction at
    the end of a long message used to be lost by the 160-character line clip)."""
    plan = dict(plan or {"c": 0, "f": 0, "notes": None}); n = len(rest); old_c = plan["c"]
    c, acc = n, 0
    while c > plan["c"] + 1 and acc + msg_tokens(rest[c - 1]) <= A.clip_to: c -= 1; acc += msg_tokens(rest[c])
    c = max(c, plan["c"]); c = min(c, n - 1)
    while 0 < c < n and rest[c].get("role") == "tool": c -= 1
    if facts_writer and c > old_c:
        plan["notes"] = facts_writer(plan.get("notes") or "(none yet)", h_full_text(rest, old_c, c))
    plan["c"] = c
    lines_tok = sum(ntok_text(l) + 1 for l in h_lines(rest, plan["f"], c))
    if lines_tok > A.fold_at:                                      # fold the oldest lines into long-term notes, keep the newest half as lines
        f2, acc = c, 0
        while f2 > plan["f"] and acc + ntok_text(h_lines(rest, f2 - 1, f2)[0]) + 1 <= A.fold_at // 2: f2 -= 1; acc += ntok_text(h_lines(rest, f2, f2 + 1)[0]) + 1
        if not facts_writer:                                       # with the full-text read every folded line was already read in full into the notes -> just drop it
            plan["notes"] = notes_writer(plan.get("notes") or "(none yet)", "\n".join(h_lines(rest, plan["f"], f2)))
        plan["f"] = f2
    return plan
def harness_view(msgs, counter, body=None):
    sysm, rest = split_system(msgs); k, plan = longest(PLANS, sysm, rest)
    view = h_build(sysm, rest, plan); info = {"plan_from": k, "c": (plan or {}).get("c", 0), "f": (plan or {}).get("f", 0), "notes": bool((plan or {}).get("notes"))}
    if counter(view) > A.max_context:                                 # hard limit (rare: background work missed, or a huge paste)
        plan = h_replan(rest, plan, lambda notes, lines: write_notes(notes, lines, body), lambda notes, text: write_facts(notes, text, body)); PLANS[nkey(sysm + rest)] = plan
        view = h_build(sysm, rest, plan); info.update(sync_replan=True, c=plan["c"])
        for cap in (6000, 2000):
            if counter(view) <= A.max_context: break
            view = h_build(sysm, rest, plan, cap); info["clipped_to"] = cap
    return view, info
def harness_after(msgs_next, body):
    """Background step after a reply. Returns the view to pre-load (with a placeholder for the next message), or None."""
    sysm, rest = split_system(msgs_next); k, plan = longest(PLANS, sysm, rest)
    full = sum(msg_tokens(m) for m in rest[(plan or {}).get("c", 0):])
    if full <= A.clip_at: return None, {"full": full}
    plan = h_replan(rest, plan, lambda notes, lines: write_notes(notes, lines, body), lambda notes, text: write_facts(notes, text, body)); PLANS[nkey(sysm + rest)] = plan
    return h_build(sysm, rest + [{"role": "user", "content": PLACEHOLDER}], plan), {"full_before": full, "c": plan["c"], "f": plan["f"], "notes": bool(plan.get("notes"))}
# ------------------------------------------------------------------ policy: handoff (NVIDIA EoCC)
COMPACT = ("Stop. Write only a concise handoff recap of this conversation so far; do not answer the last message yet.\n"
           "The conversation will be replaced by the system prompt, this recap and the newest message; everything else will be gone - only this recap carries it.\n"
           "Preserve what the rest of the conversation needs:\n"
           "1. The user's goals, preferences and decisions, and the current state of the work, separating verified facts from assumptions.\n"
           "2. Relevant facts with exact values (names, numbers, codes, file names, code identifiers) and where they came from.\n"
           "3. What was solved, what worked, what remains open, what failed.\n"
           "4. What the user asked for most recently and what should happen next.\n"
           "5. If something was changed or corrected later (also anything in an earlier recap), keep only the newest value and say that it changed; "
           "never present a replaced value as current. Carry over everything from an earlier recap that is still true.\n"
           "Do not invent anything. Write the recap as plain text.")
RECAPS = {}
def ho_build(sysm, rest, k, recap): return sysm + (with_prefix(rest[k:], "HANDOFF RECAP (the earlier conversation, summarised):\n" + recap) if recap else rest[k:])
def handoff_view(msgs, counter, recapper, threshold=None):
    threshold = threshold or A.max_context
    sysm, rest = split_system(msgs); k, recap = longest(RECAPS, sysm, rest)
    view = ho_build(sysm, rest, k, recap); info = {"covered": k, "recap": bool(recap)}
    if counter(view) > threshold and len(rest) - k >= 2:              # hard limit (rare: the background recap was missed)
        newk = len(rest) - 1 if rest[-1].get("role") == "user" else len(rest)
        recap = recapper(view[:-1] if rest[-1].get("role") == "user" else view); RECAPS[nkey(sysm + rest[:newk])] = recap
        view = ho_build(sysm, rest, newk, recap); info = {"covered": newk, "recap": True, "sync_recap": True}
    return view, info
def handoff_after(msgs_next, body, counter=None, recapper=None):
    counter = counter or (lambda v: count_view(v, body)); recapper = recapper or (lambda v: engine_recap(v, body))
    sysm, rest = split_system(msgs_next); k, recap = longest(RECAPS, sysm, rest)
    view = ho_build(sysm, rest, k, recap); n = counter(view)
    if n <= A.recap_at or len(rest) - k < 2: return None, {"tokens": n}
    recap = recapper(view); RECAPS[nkey(sysm + rest)] = recap
    return ho_build(sysm, rest + [{"role": "user", "content": PLACEHOLDER}], len(rest), recap), {"tokens_before": n, "recap_chars": len(recap)}
# ------------------------------------------------------------------ model calls used by the policies
def apply_thinking(req):
    """--thinking on/off: set enable_thinking for every chat request (other template settings are kept); auto leaves the app's choice."""
    if A.thinking == "auto" or not isinstance(req, dict): return req
    return dict(req, chat_template_kwargs=dict(req.get("chat_template_kwargs") or {}, enable_thinking=A.thinking == "on"))
def chat_once(msgs, body, max_tokens):
    req = {"messages": msgs, "temperature": 0, "max_tokens": max_tokens, "stream": False}
    req["chat_template_kwargs"] = dict((body or {}).get("chat_template_kwargs") or {}, enable_thinking=False)   # background notes / recaps never think
    return (post_json("/v1/chat/completions", req)["choices"][0]["message"].get("content") or "").strip()
def engine_recap(view, body):
    m = list(view)
    if m and m[-1].get("role") == "user" and isinstance(m[-1].get("content"), str): m[-1] = dict(m[-1], content=m[-1]["content"] + "\n\n" + COMPACT)
    else: m.append({"role": "user", "content": COMPACT})
    return chat_once(m, body, A.recap_tokens)
def write_facts(notes, text, body):
    return chat_once([{"role": "system", "content": NOTES_SYS}, {"role": "user", "content": FACTS_PROMPT.format(notes=notes, lines=text)}], body, A.notes_tokens)
def write_notes(notes, lines, body):
    return chat_once([{"role": "system", "content": NOTES_SYS}, {"role": "user", "content": NOTES_PROMPT.format(notes=notes, lines=lines)}], body, A.notes_tokens)
def preload(view_with_placeholder, body):
    """Process the prompt the next request will start with, so it is in the engine's cache when the user's next message arrives."""
    text = template_text(view_with_placeholder, body); i = text.find(PLACEHOLDER)
    if i <= 0: return 0
    prefix = text[:i]
    post_json("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True, "temperature": 0})
    return ntok_text(prefix)
# ------------------------------------------------------------------ loop guard (thinking off)
# Measured 12-13: long thinking-off answers that run away are verbatim loops (50-100% of the later text copies earlier text, the same
# lines dozens of times), while long thinking never repeats. DRY only lowers a token that would extend a word-for-word copy, here only
# once the copy is 64 tokens long and across line breaks (the one breaker is a character that never occurs), so normal text is untouched
# (greedy output identical) and a loop is broken at its first repeat. DRY runs on the CPU (~3% slower than the on-card sampler).
LOOP_GUARD = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 64, "dry_penalty_last_n": 131072, "dry_sequence_breakers": ["\u241f"]}
def apply_loop_guard(req):
    """Thinking-off chat requests get the loop guard unless the app set its own DRY options (or --no-loop-guard)."""
    if A.no_loop_guard or not isinstance(req, dict) or any(k.startswith("dry_") for k in req): return req
    if (req.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False: return req
    return dict(req, **LOOP_GUARD)

# ------------------------------------------------------------------ long-answer handover (token budget per context)
# The rule is stated once, in the request; the model sees its token use only when it gets close (--budget-warn), writes its own handoff
# note at the last warning, and continues in a fresh context. At 100% the harness asks for the note itself (safety net).
BUDGET_RULE = ("\n\n[Reasoning budget: about {budget:,} tokens of thinking per context. Your token use will be shown in your thinking when you "
               "get close ({warn}). At {last}, finish the current step and write a handoff note to yourself: start it with the line HANDOFF NOTE: "
               "and end it with the line END OF HANDOFF NOTE. Put in it the goal, everything established so far (exact formulas, values, and any "
               "code in full), what was tried and failed and why, and the exact next step. You then continue in a fresh context that keeps only "
               "this request and your note. This is real: the harness clears this context after your note. If you finish before that, just answer as usual.]")
WARN_NOTE = "\n\n[Token use: {used:,} of {budget:,} ({pct}%).]\n\n"
LAST_NOTE = ("\n\n[Token use: {used:,} of {budget:,} ({pct}%). Time to write your handoff note now, as the rule says; "
             "you then continue in a fresh context.]\n\n")
HANDOVER_ASK = ("\n\n[Reasoning budget reached. Stop reasoning here and write your handoff note now. It is the only thing carried into a fresh "
                "context - everything else in this context will be gone. Include: 1. the goal; 2. everything established so far, with exact "
                "formulas, values and any code written out in full; 3. what was tried and failed, and why; 4. the exact next step. "
                "Do not continue solving. Keep it under about {words:,} words and end with the line END OF HANDOFF NOTE.]\n\nHANDOFF NOTE:\n")
HANDOVER_HEAD, HANDOVER_STOP = "HANDOFF NOTE:", "END OF HANDOFF NOTE"
CARRY = ("[Handoff note {k} - written by me in an earlier context of this same request. Continue the reasoning from it; do not start over "
         "or re-derive what it already establishes.]\n{note}\n[End of handoff note.]\n\nPicking up from my note and continuing with the next step it names: ")
FINAL_ASK = "\n\n[Reasoning budget used up {k} times. Finish now: give your best final answer.]\n\n"
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "typical_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
                 "repeat_last_n", "dry_multiplier", "dry_base", "dry_allowed_length", "xtc_probability", "xtc_threshold")
_NCTX = {}
def engine_nctx():
    if "n" not in _NCTX:
        s = json.load(urllib.request.urlopen(ENGINE + "/slots", timeout=30)); _NCTX["n"] = int(s[0]["n_ctx"])
    return _NCTX["n"]
def tok(s): return post_json("/tokenize", {"content": s})["tokens"]
def budget_applies(req):
    """Plain chat answers only: no tools / grammar / several choices, thinking not switched off."""
    if A.think_budget <= 0 or not isinstance(req, dict) or req.get("tools") or req.get("response_format") or req.get("grammar"): return False
    if (req.get("n") or 1) != 1: return False
    return (req.get("chat_template_kwargs") or {}).get("enable_thinking", True) is not False
def warn_points():
    w = sorted({min(0.99, max(0.05, float(x))) for x in str(A.budget_warn).split(",") if x.strip()}) or [0.9]
    return w
def with_rule(view, rule):
    """The budget rule goes at the end of the newest user message (the current turn), so earlier messages - and the engine cache of them - stay unchanged."""
    v = list(view)
    for i in range(len(v) - 1, -1, -1):
        if v[i].get("role") == "user" and isinstance(v[i].get("content"), str):
            v[i] = dict(v[i], content=v[i]["content"] + rule); return v
    return v + [{"role": "user", "content": rule.strip()}]
NOTE_MIN_CHARS = 300
def find_note(gen):
    """A finished handoff note in text the model wrote (after the last cue): a line starting HANDOFF NOTE:, then real content, then
    a line END OF HANDOFF NOTE. A mention of the format inside the reasoning (too short, or not on lines of their own) does not count."""
    for m in re.finditer(r"(?m)^[ \t*#]*HANDOFF NOTE:", gen):
        e = re.search(r"(?m)^[ \t*#]*END OF HANDOFF NOTE[ \t*.]*$", gen[m.end():])
        if e:
            body = gen[m.end():m.end() + e.start()].strip()
            if len(body) >= NOTE_MIN_CHARS: return body
    return None
def budget_generate(view, req):
    """One answer, written in pieces so it never outgrows the engine's window. Every call extends the previous token list exactly
    (prompt + everything generated + the notes), so the engine's cache is reused: only the new note tokens are read."""
    t0 = time.time(); nctx = engine_nctx(); W = warn_points()
    reserve = 8000 + A.handover_tokens + 256                                 # room kept for the handoff note and a final answer
    P0 = tok(template_text(view, req)); budget = min(A.think_budget, nctx - len(P0) - reserve - 400)
    if budget < 2000: raise ValueError(f"request too large for the long-answer handover ({len(P0)} tokens)")
    pct = lambda x: f"{round(100 * x)}%"
    rule = BUDGET_RULE.format(budget=budget, warn=" and ".join(pct(x) for x in W), last=pct(W[-1]))
    P = tok(template_text(with_rule(view, rule), req))                     # same prompt in every context -> the engine cache keeps it
    samp = {k: req[k] for k in SAMPLING_KEYS if k in req}; seed = req.get("seed", int(time.time()) % 100000)
    cap = req.get("max_completion_tokens") or req.get("max_tokens")
    te = tok("</think>"); think_end = te[0] if len(te) == 1 else None
    toks, text = list(P), ""
    used, total, calls, handovers, done_thinking, finish, prompt_read, past, final_asked, wi = 0, 0, 0, 0, False, "stop", 0, [], False, 0
    def new_context(note):
        nonlocal toks, text, used, wi, handovers, cue_at
        handovers += 1; carry = CARRY.format(k=handovers, note=note); toks = P + tok(carry); text = carry; used = 0; wi = 0; cue_at = None
    cue_at = None                                                        # where in `text` the last (90%) cue ended: notes are looked for after it
    while True:
        if done_thinking: n = nctx - len(toks) - 16
        elif final_asked: n = min(8000, nctx - len(toks) - 16)
        elif wi < len(W): n = max(1, int(budget * W[wi]) - used)                   # next stop: the next warning point
        else: n = max(1, min(A.note_check, budget + A.handover_tokens - used))     # after the last cue: short pieces, look for a finished note
        if cap: n = min(n, max(1, cap - total))
        extra = {}
        if handovers and not done_thinking and not final_asked and used < A.resume_think and think_end is not None:
            n = min(n, A.resume_think - used); extra["logit_bias"] = [[think_end, False]]     # just after a handover: keep reasoning
        r = post_json("/completion", dict(samp, prompt=toks, n_predict=n, cache_prompt=True, return_tokens=True, seed=seed + calls, stream=False, **extra))
        calls += 1; gen = r.get("tokens") or []; toks = toks + gen; used += len(gen); total += len(gen); text += r.get("content") or ""
        prompt_read += (r.get("timings") or {}).get("prompt_n", 0)
        st = r.get("stop_type") or ("limit" if r.get("stopped_limit") else "eos")
        if cue_at is not None and not done_thinking and not final_asked and "</think>" not in text[cue_at:]:
            note = find_note(text[cue_at:])
            if note:                                                      # the model wrote its own handoff note
                past.append(text); log(f"long-answer handover {handovers + 1} (written by the model at {used} tokens): note {len(note)} chars")
                if handovers >= A.max_handovers:
                    s = FINAL_ASK.format(k=handovers + 1); toks += tok(s); text += s; final_asked = True; continue
                new_context(note); continue
        if st != "limit": break                                                       # end of answer
        if extra.get("logit_bias") and used < A.resume_think: continue               # still inside the keep-reasoning window
        if cap and total >= cap: finish = "length"; break
        if not done_thinking and "</think>" in text: done_thinking = True
        if final_asked and not done_thinking:                                  # asked to finish but still thinking: close the thinking, answer now
            toks += tok("\n</think>\n\n"); text += "\n</think>\n\n"; done_thinking = True; continue
        if done_thinking:
            if len(toks) >= nctx - 32: finish = "length"; break
            continue
        if wi < len(W) and used >= int(budget * W[wi]):                          # a warning point
            last = wi == len(W) - 1; note = (LAST_NOTE if last else WARN_NOTE).format(used=used, budget=budget, pct=round(100 * used / budget))
            toks += tok(note); text += note; wi += 1
            if last: cue_at = len(text)
            continue
        started = cue_at is not None and re.search(r"(?m)^[ \t*#]*HANDOFF NOTE:", text[cue_at:])
        if used < budget or (started and used < budget + A.handover_tokens): continue
        if handovers >= A.max_handovers:
            note = FINAL_ASK.format(k=handovers); toks += tok(note); text += note; final_asked = True; continue
        ask = HANDOVER_ASK.format(words=max(200, A.handover_tokens * 2 // 3)); toks += tok(ask)      # 100%: the safety net asks for the note
        r = post_json("/completion", dict(samp, prompt=toks, n_predict=A.handover_tokens, cache_prompt=True, return_tokens=True,
                                          seed=seed + calls, stop=[HANDOVER_STOP], stream=False))
        calls += 1; hn = (r.get("content") or "").strip(); total += len(r.get("tokens") or [])
        past.append(text + ask + hn); log(f"long-answer handover {handovers + 1} (asked for at 100%): context used {used} tokens, note {len(r.get('tokens') or [])} tokens")
        new_context(hn)
    think, sep, content = text.partition("</think>")
    if not sep: think, content = text, ""
    reasoning = "\n\n".join(past + [think]).strip(); dt = time.time() - t0
    info = {"contexts": handovers + 1, "handovers": handovers, "tokens": total, "calls": calls, "prompt_tokens_read": prompt_read,
            "seconds": round(dt, 1), "tok_s": round(total / dt, 1) if dt else 0}
    log(f"long-answer: {info}")
    resp = {"id": f"bonsai-{int(t0 * 1000)}", "object": "chat.completion", "created": int(t0), "model": req.get("model", "bonsai"),
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content.strip(), "reasoning_content": reasoning}}],
            "usage": {"prompt_tokens": len(P), "completion_tokens": total, "total_tokens": len(P) + total}, "bonsai_long_answer": info}
    return resp, content.strip()
def sse_events(resp):
    """The same answer as a stream (reasoning, then content, then the end) for apps that asked for stream=true."""
    c = resp["choices"][0]; base = {k: resp[k] for k in ("id", "created", "model")}; base["object"] = "chat.completion.chunk"
    out = []
    for delta, fin in (({"role": "assistant", "reasoning_content": c["message"]["reasoning_content"]}, None), ({"content": c["message"]["content"]}, None), ({}, c["finish_reason"])):
        out.append("data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": fin}])) + "\n\n")
    return out + ["data: [DONE]\n\n"]
# ------------------------------------------------------------------ background worker (one at a time; the next request waits for it)
BG = {"thread": None, "steps": 0, "last_seconds": 0.0, "longest_seconds": 0.0}
def wait_background():
    t = BG["thread"]
    if t is not None and t.is_alive(): t0 = time.time(); t.join(); log(f"request waited {time.time() - t0:.1f} s for the background step")
def start_background(req_msgs, reply_text, body):
    if not reply_text: return
    msgs_next = req_msgs + [{"role": "assistant", "content": reply_text}]
    def job():
        t0 = time.time()
        try:
            view, info = (harness_after if A.context_policy == "harness" else handoff_after)(msgs_next, body)
            if view is not None:
                n = preload(view, body); dt = time.time() - t0; BG["steps"] += 1; BG["last_seconds"] = round(dt, 1); BG["longest_seconds"] = max(BG["longest_seconds"], round(dt, 1))
                log(f"background {A.context_policy}: compacted + pre-loaded {n} tokens in {dt:.1f} s | {info}")
        except Exception as e:
            log(f"background step failed (the next request falls back to the hard limit): {type(e).__name__}: {e}")
    wait_background(); t = threading.Thread(target=job, daemon=True); BG["thread"] = t; t.start()
# ------------------------------------------------------------------ HTTP layer
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _forward(self, method, body=None, capture=False):
        conn = http.client.HTTPConnection("127.0.0.1", A.engine_port, timeout=3600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if body is not None: hdrs["Content-Length"] = str(len(body))
        conn.request(method, self.path, body=body, headers=hdrs); r = conn.getresponse()
        self.send_response(r.status); text, tool_calls, buf = [], False, b""
        stream = "text/event-stream" in (r.getheader("Content-Type") or "")
        for k, v in r.getheaders():
            if k.lower() not in ("content-length", "transfer-encoding", "connection"): self.send_header(k, v)
        try:
            if stream:
                self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
                while True:
                    chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                    if not chunk: break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"); self.wfile.flush()
                    if capture:
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1); line = line.strip()
                            if line.startswith(b"data:") and line != b"data: [DONE]":
                                try:
                                    for ch in json.loads(line[5:]).get("choices") or []:
                                        d = ch.get("delta") or {}; text.append(d.get("content") or ""); tool_calls |= bool(d.get("tool_calls"))
                                except Exception: pass
                self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
            else:
                data = r.read(); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                if capture and r.status == 200:
                    try:
                        msg = json.loads(data)["choices"][0]["message"]; text.append(msg.get("content") or ""); tool_calls = bool(msg.get("tool_calls"))
                    except Exception: pass
        finally:
            conn.close()
        return r.status, "".join(text), tool_calls
    def _send_answer(self, resp, stream):
        if stream:
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            for ev in sse_events(resp):
                b = ev.encode(); self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        else:
            data = json.dumps(resp).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path.rstrip("/") == "/bonsai/status":                    # for tools and tests: is a background step running?
            t = BG["thread"]; data = json.dumps({"policy": A.context_policy, "busy": bool(t and t.is_alive()), "background_steps": BG["steps"],
                                                 "last_seconds": BG["last_seconds"], "longest_seconds": BG["longest_seconds"]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        self._forward("GET")
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.rstrip("/") in ("/v1/chat/completions", "/chat/completions"):
            try: body = json.dumps(apply_loop_guard(apply_thinking(json.loads(body)))).encode()
            except Exception as e: log(f"--thinking / loop guard: request left unchanged ({type(e).__name__})")
        chat = self.path.rstrip("/") in ("/v1/chat/completions", "/chat/completions")
        if not chat or (A.context_policy == "off" and A.think_budget <= 0):
            self._forward("POST", body); return
        req = msgs = view = None
        try:
            req = json.loads(body); msgs = req.get("messages") or []; view = msgs
            if A.context_policy != "off":
                wait_background()
                counter = lambda m: count_view(m, req)
                if A.context_policy == "harness": view, info = harness_view(msgs, counter, req)
                else: view, info = handoff_view(msgs, counter, lambda v: engine_recap(v, req))
                log(f"{A.context_policy}: {len(msgs)} messages -> {len(view)} | {info}")
            body = json.dumps(dict(req, messages=view)).encode()
        except Exception as e:
            log(f"context layer error, passing through unchanged: {type(e).__name__}: {e}"); msgs = None
        if req is not None and view is not None and budget_applies(req):
            try:
                resp, reply = budget_generate(view, req); self._send_answer(resp, bool(req.get("stream")))
                if msgs is not None and A.context_policy != "off": start_background(msgs, reply, req)
                return
            except Exception as e:
                log(f"long-answer handover error, passing through: {type(e).__name__}: {e}")
        status, reply, tool_calls = self._forward("POST", body, capture=msgs is not None)
        if status == 200 and msgs is not None and not tool_calls and A.context_policy != "off": start_background(msgs, reply, req)
def main():
    p = None if A.no_engine else start_engine()
    srv = ThreadingHTTPServer((A.host, A.port), H)
    lab = MODE_TEXT.get(A.mode, A.mode)
    print(f"bonsai: {lab}\n  policy '{A.context_policy}', long-answer handover {'at ' + format(A.think_budget, ',') + ' tokens' if A.think_budget > 0 else 'off'}, "
          f"engine {'114,688 tokens, 8-bit cache' if A.long_context else 'launcher context'} | http://{A.host}:{A.port}  (engine on {ENGINE})", flush=True)
    log(f"started: mode {A.mode}, policy {A.context_policy}, think budget {A.think_budget}, long context {A.long_context}, port {A.port}, engine {ENGINE}")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        srv.server_close()
        if p and p.poll() is None: p.terminate()
if __name__ == "__main__": main()
