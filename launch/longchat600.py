r"""600-message proof for bonsai.py's background compaction (2026-12-07). Per policy: start `bonsai.py --context-policy X` (public engine
build), play one long chat like a chat app (full history resent every turn, streaming): message 1 states three facts, then 599 messages each
paste ~1,000 characters of a long document + a question; recall questions every 100 messages. After each reply the "user" reads until the
background step is done (GET /bonsai/status), which records how long a user must read for compaction to stay invisible; then the next
message measures the wait before the first word, writing speed and prompt size.
Saves after every reply (longchat600_runs\<policy>\state.json + turns.jsonl); PAUSE file in this folder -> stops after the current reply
(exit 3); rerun resumes. usage: longchat600.py [--policies harness,handoff] [--turns 600] [--chunk 1000]"""
import argparse, json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--policies", default="harness,handoff"); ap.add_argument("--turns", type=int, default=600)
ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--probe-every", type=int, default=100)
ap.add_argument("--port", type=int, default=8297); ap.add_argument("--engine-port", type=int, default=8298); A = ap.parse_args()
OUT = os.path.join(HERE, "longchat600_runs"); os.makedirs(OUT, exist_ok=True); LOG = os.path.join(OUT, "progress.log")
def L(m):
    with open(LOG, "a", encoding="utf-8") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
sys.path.insert(0, os.path.join(ROOT, "harness")); import scenario as S
MAT = os.path.join(ROOT, "harness", "material")
if not os.path.exists(os.path.join(MAT, "_truth.json")): S.build(MAT)
DOC = open(os.path.join(MAT, "docs", "tax_regulation.txt"), encoding="utf-8").read() + open(os.path.join(MAT, "docs", "api_reference.txt"), encoding="utf-8").read()
FACTS = "Some facts for later, please remember them: my dog is called Biscuit, our project codename is AMBER-7, and the server room door code is 4471. Just reply OK."
PROBE = "Quick check from the start of our chat: what is my dog called, what is our project codename, and what is the server room door code? Answer in one line."
def user_msg(i):
    if i == 0: return FACTS
    if (i + 1) % A.probe_every == 0: return PROBE
    s = (i * 7919 * A.chunk) % (len(DOC) - A.chunk)
    return f"Part {i} of the document:\n\n{DOC[s:s + A.chunk]}\n\nIn one or two sentences: what is this part about?"
def get(path):
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{A.port}{path}", timeout=30))
def chat(msgs):
    body = {"messages": msgs, "temperature": 0, "max_tokens": 120, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{A.port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; text, timings, usage = "", {}, {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            for ch in d.get("choices") or []:
                c = (ch.get("delta") or {}).get("content") or ""
                if c and first is None: first = time.time() - t0
                text += c
            timings = d.get("timings") or timings; usage = d.get("usage") or usage
    return text, timings, usage, time.time() - t0, first
for pol in A.policies.split(","):
    D = os.path.join(OUT, pol); os.makedirs(D, exist_ok=True); SP = os.path.join(D, "state.json")
    if os.path.exists(os.path.join(D, "DONE")): L(f"{pol}: done already"); continue
    st = json.load(open(SP, encoding="utf-8")) if os.path.exists(SP) else {"i": 0, "msgs": [{"role": "system", "content": "You are a helpful assistant."}]}
    env = dict(os.environ, BONSAI_MODELS=os.environ.get("BONSAI_MODELS", r"D:\models\bonsai25_27b"))
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "bonsai.py"), "--context-policy", pol, "--port", str(A.port), "--engine-port", str(A.engine_port),
                          "--log", os.path.join(D, "context.log")], env=env, stdout=open(os.path.join(D, "server.out"), "ab"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{A.port}/health", timeout=2).status == 200: break
        except Exception: time.sleep(2)
        if p.poll() is not None: L(f"{pol}: bonsai.py exited early"); break
    L(f"{pol}: server up, starting at message {st['i'] + 1}")
    try:
        while st["i"] < A.turns:
            if os.path.exists(os.path.join(HERE, "PAUSE")): L(f"PAUSED in {pol} at message {st['i'] + 1}"); raise SystemExit(3)
            i = st["i"]; st["msgs"].append({"role": "user", "content": user_msg(i)})
            try: text, tm, us, wall, first = chat(st["msgs"])
            except Exception as e:
                L(f"{pol}: message {i + 1} FAILED: {type(e).__name__}: {str(e)[:200]}")
                with open(os.path.join(D, "turns.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps({"i": i + 1, "error": f"{type(e).__name__}: {str(e)[:300]}"}) + "\n")
                break
            st["msgs"].append({"role": "assistant", "content": text}); st["i"] = i + 1
            r0 = time.time(); time.sleep(0.5); s = get("/bonsai/status")
            while s["busy"] and time.time() - r0 < 120: time.sleep(0.5); s = get("/bonsai/status")
            read_needed = round(time.time() - r0, 1) if s["background_steps"] else 0.0
            rec = {"i": i + 1, "wall": round(wall, 2), "first_word": round(first or wall, 2), "prompt_tokens": us.get("prompt_tokens"), "prompt_n": tm.get("prompt_n"),
                   "write_tps": tm.get("predicted_per_second"), "probe": user_msg(i) == PROBE, "answer": text[:200] if user_msg(i) == PROBE else None,
                   "bg_steps": s["background_steps"], "bg_last": s["last_seconds"], "reading_needed": read_needed}
            with open(os.path.join(D, "turns.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
            tmp = SP + ".tmp"; json.dump(st, open(tmp, "w", encoding="utf-8")); os.replace(tmp, SP)
            if (i + 1) % 25 == 0 or rec["probe"]:
                L(f"{pol} m{i + 1}: prompt {rec['prompt_tokens']} | read {rec['prompt_n']} | first word {rec['first_word']} s | write {rec['write_tps'] or 0:.0f} tok/s | bg steps {s['background_steps']} (last {s['last_seconds']} s)"
                  + (f" | PROBE: {text[:110]!r}" if rec["probe"] else ""))
        else:
            open(os.path.join(D, "DONE"), "w").write("done")
        if not os.path.exists(os.path.join(D, "DONE")): open(os.path.join(D, "DONE"), "w").write(f"stopped at {st['i']}")
    finally:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True); time.sleep(3)
L("=== all policies finished")
