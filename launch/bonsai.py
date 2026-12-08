r"""bonsai.py - start the Bonsai engine with a context policy (2026-12-07).

    python launch\bonsai.py [--context-policy harness|handoff|off] [--port 8097] [-- extra llama-server args]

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
ap.add_argument("--launcher", default=os.path.join(HERE, "serve_bonsai.cmd"))
ap.add_argument("--no-engine", action="store_true", help="do not start llama-server (one is already running on --engine-port)")
ap.add_argument("--log", default=os.path.join(HERE, "bonsai_context.log"))
if __name__ == "__main__":
    argv = sys.argv[1:]; extra = argv[argv.index("--") + 1:] if "--" in argv else []
    A = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
else:
    A = ap.parse_args([]); extra = []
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
    cmd[cmd.index("--port") + 1] = str(A.engine_port); cmd += extra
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
    def do_GET(self):
        if self.path.rstrip("/") == "/bonsai/status":                    # for tools and tests: is a background step running?
            t = BG["thread"]; data = json.dumps({"policy": A.context_policy, "busy": bool(t and t.is_alive()), "background_steps": BG["steps"],
                                                 "last_seconds": BG["last_seconds"], "longest_seconds": BG["longest_seconds"]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        self._forward("GET")
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if A.thinking != "auto" and self.path.rstrip("/") in ("/v1/chat/completions", "/chat/completions"):
            try: body = json.dumps(apply_thinking(json.loads(body))).encode()
            except Exception as e: log(f"--thinking: request left unchanged ({type(e).__name__})")
        if A.context_policy == "off" or self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._forward("POST", body); return
        req = msgs = None
        try:
            wait_background()
            req = json.loads(body); msgs = req.get("messages") or []
            counter = lambda m: count_view(m, req)
            if A.context_policy == "harness": view, info = harness_view(msgs, counter, req)
            else: view, info = handoff_view(msgs, counter, lambda v: engine_recap(v, req))
            log(f"{A.context_policy}: {len(msgs)} messages -> {len(view)} | {info}")
            body = json.dumps(dict(req, messages=view)).encode()
        except Exception as e:
            log(f"context layer error, passing through unchanged: {type(e).__name__}: {e}")
        status, reply, tool_calls = self._forward("POST", body, capture=msgs is not None)
        if status == 200 and msgs is not None and not tool_calls: start_background(msgs, reply, req)
def main():
    p = None if A.no_engine else start_engine()
    srv = ThreadingHTTPServer((A.host, A.port), H)
    print(f"bonsai: context policy '{A.context_policy}' on http://{A.host}:{A.port}  (engine on {ENGINE})", flush=True)
    log(f"started: policy {A.context_policy}, port {A.port}, engine {ENGINE}")
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        srv.server_close()
        if p and p.poll() is None: p.terminate()
if __name__ == "__main__": main()
