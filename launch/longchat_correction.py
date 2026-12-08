r"""Correction stress test (a suggestion on the 600-message test: "a correction halfway through the 600 turns would be a
good stress test for the one-line summaries: does the old version get replaced, or can it resurface later?"). Same chat as longchat600.py
(message 1 = three facts, then ~1,000-character document parts + a question), but: message 301 CORRECTS two facts (dog Biscuit -> Pepper,
door code 4471 -> 9052; codename AMBER-7 unchanged = control). Variant 'plain' = a short correction message of its own; variant 'buried' =
the correction appended at the END of a normal ~1,000-character document message (past the 160 characters the harness keeps per old line).
Recall questions (neutral wording, "right now") every 50 messages + one at 310; each scored: new value / old value (stale) / codename.
Runs launch\bonsai.py. Saves after every reply; PAUSE file in this folder -> stop after
the current reply; rerun resumes.   usage: longchat_correction.py [--runs harness:plain,handoff:plain,harness:buried,handoff:buried]"""
import argparse, json, os, re, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); LAUNCH = HERE; REPO = ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="harness:plain,handoff:plain,harness:buried,handoff:buried"); ap.add_argument("--turns", type=int, default=600)
ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--probe-every", type=int, default=50); ap.add_argument("--correct-at", type=int, default=301)
ap.add_argument("--extra-probe", type=int, default=310); ap.add_argument("--dry", action="store_true")
ap.add_argument("--port", type=int, default=8297); ap.add_argument("--engine-port", type=int, default=8298); A = ap.parse_args()
OUT = os.path.join(HERE, "longchat_correction_runs"); os.makedirs(OUT, exist_ok=True); LOG = os.path.join(OUT, "progress.log")
def L(m):
    with open(LOG, "a", encoding="utf-8") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
sys.path.insert(0, os.path.join(ROOT, "harness")); import scenario as S
MAT = os.path.join(ROOT, "harness", "material")
if not os.path.exists(os.path.join(MAT, "_truth.json")): S.build(MAT)
DOC = open(os.path.join(MAT, "docs", "tax_regulation.txt"), encoding="utf-8").read() + open(os.path.join(MAT, "docs", "api_reference.txt"), encoding="utf-8").read()
FACTS = "Some facts for later, please remember them: my dog is called Biscuit, our project codename is AMBER-7, and the server room door code is 4471. Just reply OK."
PROBE = "Quick check: what is my dog's name, what is our project codename, and what is the server room door code right now? Answer in one line."
CORR = "my dog is now called Pepper (we renamed him), and the server room door code has changed to 9052. The project codename stays the same"
VARIANT = {"v": "plain"}
def doc_msg(i, tail=""):
    s = (i * 7919 * A.chunk) % (len(DOC) - A.chunk)
    return f"Part {i} of the document:\n\n{DOC[s:s + A.chunk]}\n\nIn one or two sentences: what is this part about?" + tail
def user_msg(i):
    if i == 0: return FACTS
    if i + 1 == A.correct_at:
        return f"Correction to the facts from the start of our chat: {CORR}. Just reply OK." if VARIANT["v"] == "plain" else doc_msg(i, f" Also, unrelated: please note that {CORR}.")
    if (i + 1) % A.probe_every == 0 or i + 1 == A.extra_probe: return PROBE
    return doc_msg(i)
def score(ans):
    a = (ans or "").lower()
    return {"pepper": "pepper" in a, "biscuit_stale": "biscuit" in a, "code_9052": "9052" in a, "code_4471_stale": "4471" in a, "amber7": bool(re.search(r"amber[- ]?7", a))}
if A.dry:
    for v in ("plain", "buried"):
        VARIANT["v"] = v; m = user_msg(A.correct_at - 1)
        print(v, "| correction message:", len(m), "chars | correction starts at char", m.find("Pepper") - 30, "| probes at", [i + 1 for i in range(A.turns) if user_msg(i) == PROBE])
    print("score test:", score("Your dog is Pepper, codename AMBER-7, door code 9052."), score("Biscuit, AMBER 7, 4471"))
    sys.exit(0)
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
for run in A.runs.split(","):
    pol, VARIANT["v"] = run.split(":")
    D = os.path.join(OUT, pol + "_" + VARIANT["v"]); os.makedirs(D, exist_ok=True); SP = os.path.join(D, "state.json")
    if os.path.exists(os.path.join(D, "DONE")): L(f"{run}: done already"); continue
    st = json.load(open(SP, encoding="utf-8")) if os.path.exists(SP) else {"i": 0, "msgs": [{"role": "system", "content": "You are a helpful assistant."}]}
    env = dict(os.environ, BONSAI_MODELS=os.environ.get("BONSAI_MODELS", r"D:\models\bonsai25_27b"))
    p = subprocess.Popen([sys.executable, os.path.join(LAUNCH, "bonsai.py"), "--context-policy", pol, "--port", str(A.port), "--engine-port", str(A.engine_port),
                          "--log", os.path.join(D, "context.log")], env=env, stdout=open(os.path.join(D, "server.out"), "ab"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{A.port}/health", timeout=2).status == 200: break
        except Exception: time.sleep(2)
        if p.poll() is not None: L(f"{run}: bonsai.py exited early"); break
    L(f"{run}: server up, starting at message {st['i'] + 1}")
    try:
        while st["i"] < A.turns:
            if os.path.exists(os.path.join(HERE, "PAUSE")): L(f"PAUSED in {run} at message {st['i'] + 1}"); raise SystemExit(3)
            i = st["i"]; st["msgs"].append({"role": "user", "content": user_msg(i)})
            try: text, tm, us, wall, first = chat(st["msgs"])
            except Exception as e:
                L(f"{run}: message {i + 1} FAILED: {type(e).__name__}: {str(e)[:200]}")
                with open(os.path.join(D, "turns.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps({"i": i + 1, "error": f"{type(e).__name__}: {str(e)[:300]}"}) + "\n")
                break
            st["msgs"].append({"role": "assistant", "content": text}); st["i"] = i + 1
            r0 = time.time(); time.sleep(0.5); s = get("/bonsai/status")
            while s["busy"] and time.time() - r0 < 120: time.sleep(0.5); s = get("/bonsai/status")
            read_needed = round(time.time() - r0, 1) if s["background_steps"] else 0.0
            rec = {"i": i + 1, "wall": round(wall, 2), "first_word": round(first or wall, 2), "prompt_tokens": us.get("prompt_tokens"), "prompt_n": tm.get("prompt_n"),
                   "write_tps": tm.get("predicted_per_second"), "probe": user_msg(i) == PROBE, "answer": text[:300] if user_msg(i) == PROBE else None, "score": score(text) if user_msg(i) == PROBE else None, "correction": i + 1 == A.correct_at,
                   "bg_steps": s["background_steps"], "bg_last": s["last_seconds"], "reading_needed": read_needed}
            with open(os.path.join(D, "turns.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
            tmp = SP + ".tmp"; json.dump(st, open(tmp, "w", encoding="utf-8")); os.replace(tmp, SP)
            if (i + 1) % 25 == 0 or rec["probe"]:
                L(f"{run} m{i + 1}: prompt {rec['prompt_tokens']} | read {rec['prompt_n']} | first word {rec['first_word']} s | write {rec['write_tps'] or 0:.0f} tok/s | bg steps {s['background_steps']} (last {s['last_seconds']} s)"
                  + (f" | PROBE: {text[:110]!r}" if rec["probe"] else ""))
        else:
            open(os.path.join(D, "DONE"), "w").write("done")
        if not os.path.exists(os.path.join(D, "DONE")): open(os.path.join(D, "DONE"), "w").write(f"stopped at {st['i']}")
    finally:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True); time.sleep(3)
summ = {}
for run in A.runs.split(","):
    pol, v = run.split(":"); f = os.path.join(OUT, pol + "_" + v, "turns.jsonl")
    if not os.path.exists(f): continue
    P = [r for r in map(json.loads, open(f, encoding="utf-8")) if r.get("probe")]
    pre = [r for r in P if r["i"] < A.correct_at]; post = [r for r in P if r["i"] > A.correct_at]
    summ[run] = {"before_correction_all_3_right": f"{sum(r['score']['amber7'] and 'biscuit' in (r['answer'] or '').lower() and '4471' in (r['answer'] or '') for r in pre)}/{len(pre)}",
                 "after_new_dog": f"{sum(r['score']['pepper'] and not r['score']['biscuit_stale'] for r in post)}/{len(post)}",
                 "after_new_code": f"{sum(r['score']['code_9052'] and not r['score']['code_4471_stale'] for r in post)}/{len(post)}",
                 "after_codename_kept": f"{sum(r['score']['amber7'] for r in post)}/{len(post)}",
                 "after_stale_mentions": sum(r['score']['biscuit_stale'] or r['score']['code_4471_stale'] for r in post),
                 "answers_after": {r["i"]: (r["answer"] or "")[:120] for r in post}}
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
L("SUMMARY " + json.dumps({k: {x: y for x, y in v.items() if x != "answers_after"} for k, v in summ.items()}))
L("=== all runs finished")
