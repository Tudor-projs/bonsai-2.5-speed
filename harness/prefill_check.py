
"""Prompt-reading speed of Bonsai's daily launcher at three server settings (2026-12-06, milloop instrument check)."""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D))
LAUNCH = os.environ.get("BONSAI_LAUNCHER", str(D.parent / "launch" / "serve_bonsai.cmd")); PORT = 8247; URL = f"http://127.0.0.1:{PORT}"
import scenario as _S
if not (D / "material" / "_truth.json").exists(): _S.build(str(D / "material"))
REG = open(D / "material" / "docs" / "tax_regulation.txt", encoding="utf-8").read()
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
def start(ctx, q8):
    env, cmd = parse_launcher(LAUNCH)
    cmd[cmd.index("--port") + 1] = str(PORT); cmd[cmd.index("-c") + 1] = str(ctx)
    if q8: cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]
    p = subprocess.Popen(cmd, env=env, stdout=open(D / "prefill_check_engine.log", "ab"), stderr=subprocess.STDOUT); t0 = time.time()
    while time.time() - t0 < 300:
        if p.poll() is not None: return None
        try:
            if urllib.request.urlopen(URL + "/health", timeout=2).status == 200: return p
        except Exception: pass
        time.sleep(2)
    p.kill(); return None
def ask(text):
    body = {"messages": [{"role": "user", "content": text + "\n\nSummarise the text above in one sentence."}], "temperature": 0, "max_tokens": 48, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1200)); t = d["timings"]
    return t["prompt_n"], t["prompt_n"] / (t["prompt_ms"] / 1000), t["predicted_n"] / (t["predicted_ms"] / 1000)
for name, ctx, q8 in (("daily 64k f16", 65536, False), ("64k q8 KV", 65536, True), ("128k q8 KV (run)", 131072, True)):
    p = start(ctx, q8)
    if p is None: print(name, "did not start"); continue
    ask(REG[:2000])
    for chars in (6000, 60000, 180000):
        n, rs, ws = ask(REG[1000:1000 + chars]); print(f"{name:18s} prompt {n:6d} tok: read {rs:6.0f} tok/s, write {ws:5.0f} tok/s", flush=True)
    p.terminate(); p.wait(60)
