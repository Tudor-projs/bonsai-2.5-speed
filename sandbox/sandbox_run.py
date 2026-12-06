r"""verifier sandbox runner v2 (v2 closes the gaps found in a 2026-10-24 review:
unbounded host-side stdout buffering, artifact reads before size checks / followed links, no total cap on writable space).
Runs model-generated Python ONLY inside the "verifier-sandbox" image, rootless podman in the WSL distro podman-machine-default (pm.sh):
  --network none, read-only root fs, all capabilities dropped, no-new-privileges, non-root uid 10001, pids / memory / cpu limits, wall timeout.
  Host mounts: /work/main.py and /work/in only, both READ-ONLY. Nothing on the host is writable from the container.
  /work/out = tmpfs capped at max_artifact_bytes (+ 64 KiB), /tmp = tmpfs 64 MiB -> total writable space is bounded.
  A trusted launcher (written here, read-only in the container) runs main.py as a child with rlimits (address space, processes, cpu, file size),
  captures its stdout / stderr through pipes keeping only the first max_stdout bytes each (the rest is drained and counted), enforces the
  timeout, then packs /work/out (regular files only - links / devices / fifos are rejected - size checked with lstat BEFORE reading, total
  bounded) into ONE framed JSON line on its own stdout.
  The host reads the container's stdout / stderr with hard byte caps and kills the container if they are exceeded.
API:  from sandbox_run import run
      res = run(code, inputs=None, timeout_s=60, mem_mb=2048, cpus=2, max_stdout=65536, max_artifact_bytes=4 << 20)
      -> {"ok", "exit_code", "timed_out", "killed", "stdout", "stderr", "stdout_truncated", "stderr_truncated", "stdout_bytes", "stderr_bytes",
          "artifacts": {name: base64}, "artifacts_truncated", "rejected_artifacts": [names], "duration_s", "error", "run_id"}
      ok = main.py exit 0, no timeout / limit kill, no infrastructure error. Sandbox output is DATA: nothing here certifies a result.
CLI:  py -3 sandbox_run.py --code main.py [--inputs DIR] [--timeout 60] [--mem 2048] --out result.json"""
import argparse, json, shutil, subprocess, threading, time, uuid
from pathlib import Path

H = Path(__file__).resolve().parent
WS = H / "ws"
IMAGE = "verifier-sandbox"
PIDS = 128
MAGIC = "@@VSBX-RESULT@@"

def _wsl(p: Path) -> str:
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]

def _podman(*args):
    return ["wsl.exe", "-d", "podman-machine-default", "--exec", "sh", _wsl(H / "pm.sh"), *args]

LAUNCHER = r'''
import base64, json, os, resource, signal, stat, subprocess, sys, threading, time
mem, pids, tmo, maxo, maxa = (int(x) for x in sys.argv[1:6])
MAGIC = sys.argv[6]
def limits():
    resource.setrlimit(resource.RLIMIT_AS, (mem << 20, mem << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (pids, pids))
    resource.setrlimit(resource.RLIMIT_CPU, (tmo + 1, tmo + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (maxa, maxa))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
cap = {"out": [b"", 0], "err": [b"", 0]}
def pump(stream, key):
    while True:
        b = stream.read1(65536)
        if not b: break
        kept, n = cap[key]
        if len(kept) < maxo: kept += b[: maxo - len(kept)]
        cap[key] = [kept, n + len(b)]
t0 = time.time()
p = subprocess.Popen([sys.executable, "/work/main.py"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                     preexec_fn=limits, cwd="/work", start_new_session=True)
th = [threading.Thread(target=pump, args=(p.stdout, "out"), daemon=True), threading.Thread(target=pump, args=(p.stderr, "err"), daemon=True)]
for t in th: t.start()
timed_out = False
try:
    rc = p.wait(timeout=tmo)
except subprocess.TimeoutExpired:
    timed_out = True; p.kill(); rc = p.wait()
try: os.killpg(p.pid, signal.SIGKILL)
except OSError: pass
for t in th: t.join(timeout=2)
arts, rej, total, trunc = {}, [], 0, False
for root, dirs, files in os.walk("/work/out", followlinks=False):
    for name in sorted(dirs + files):
        full = os.path.join(root, name); rel = os.path.relpath(full, "/work/out")
        st = os.lstat(full)
        if stat.S_ISDIR(st.st_mode): continue
        if not stat.S_ISREG(st.st_mode): rej.append(rel); continue
        if total + st.st_size > maxa: trunc = True; continue
        with open(full, "rb") as f: b = f.read(maxa - total + 1)
        if len(b) != st.st_size: rej.append(rel); continue
        arts[rel] = base64.b64encode(b).decode(); total += len(b)
res = {"exit_code": rc, "timed_out": timed_out, "duration_s": round(time.time() - t0, 3),
       "stdout": cap["out"][0].decode("utf-8", "replace"), "stdout_bytes": cap["out"][1], "stdout_truncated": cap["out"][1] > maxo,
       "stderr": cap["err"][0].decode("utf-8", "replace"), "stderr_bytes": cap["err"][1], "stderr_truncated": cap["err"][1] > maxo,
       "artifacts": arts, "artifacts_truncated": trunc, "rejected_artifacts": rej}
sys.stdout.write(MAGIC + json.dumps(res) + "\n"); sys.stdout.flush()
'''

def _read_capped(stream, cap, box, on_over):
    n = 0; keep = bytearray()
    while True:
        b = stream.read(65536)
        if not b: break
        n += len(b)
        if len(keep) < cap: keep += b[: cap - len(keep)]
        if n > cap: on_over(); break
    box.append(bytes(keep)); box.append(n)

def run(code, inputs=None, timeout_s=60, mem_mb=2048, cpus=2, max_stdout=65536, max_artifact_bytes=4 << 20):
    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]; name = "vsbx-" + rid
    ws = WS / rid; (ws / "in").mkdir(parents=True)
    (ws / "main.py").write_text(code, encoding="utf-8"); (ws / "launch.py").write_text(LAUNCHER, encoding="utf-8")
    for nm, data in (inputs or {}).items():
        dst = (ws / "in" / nm).resolve()
        if not str(dst).startswith(str((ws / "in").resolve()) + "\\"): raise ValueError("input name escapes the input dir: " + nm)
        dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(data)
    out_cap = 2 * max_stdout + 2 * max_artifact_bytes + (1 << 20)   # framed JSON: base64 artifacts + both captured streams + slack
    cmd = _podman("run", "--rm", "--name", name, "--network", "none", "--read-only",
                  "--tmpfs", "/tmp:rw,size=64m,mode=1777", "--tmpfs", f"/work/out:rw,size={max_artifact_bytes + 65536},mode=1777",
                  # writable caches on /tmp (read-only root: CadQuery/ezdxf otherwise stalls on ~/.cache) + math libs pinned to the cpu limit
                  "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/.cache", "--env", "MPLCONFIGDIR=/tmp/.mpl",
                  "--env", f"OMP_NUM_THREADS={int(cpus)}", "--env", f"OPENBLAS_NUM_THREADS={int(cpus)}",
                  # glibc reserves a 64 MiB malloc arena per thread; OCC starts one thread per host core (24) -> ~1.5 GiB of
                  # address space under RLIMIT_AS -> CadQuery booleans hang/abort. Two arenas keep it far below the limit.
                  "--env", "MALLOC_ARENA_MAX=2",
                  "--cap-drop", "all", "--security-opt", "no-new-privileges", "--userns", "keep-id:uid=10001,gid=10001", "--user", "10001:10001",
                  "--pids-limit", str(PIDS), "--memory", f"{mem_mb + 256}m", "--memory-swap", f"{mem_mb + 256}m", "--cpus", str(cpus),
                  "-v", f"{_wsl(ws / 'main.py')}:/work/main.py:ro", "-v", f"{_wsl(ws / 'launch.py')}:/work/launch.py:ro",
                  "-v", f"{_wsl(ws / 'in')}:/work/in:ro", "--workdir", "/work", IMAGE,
                  "timeout", "-s", "KILL", str(int(timeout_s) + 20), "python", "/work/launch.py",
                  str(mem_mb), str(PIDS), str(int(timeout_s)), str(max_stdout), str(max_artifact_bytes), MAGIC)
    res = {"run_id": rid, "error": None, "killed": None}
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    over = []
    def kill(): over.append(1); subprocess.run(_podman("kill", name), capture_output=True)
    ob, eb = [], []
    to = threading.Thread(target=_read_capped, args=(p.stdout, out_cap, ob, kill), daemon=True)
    te = threading.Thread(target=_read_capped, args=(p.stderr, 65536, eb, lambda: None), daemon=True)
    to.start(); te.start()
    try:
        p.wait(timeout=timeout_s + 60)
    except subprocess.TimeoutExpired:
        kill(); p.wait(timeout=30)
    to.join(timeout=10); te.join(timeout=10)
    shutil.rmtree(ws, ignore_errors=True)
    raw = ob[0].decode("utf-8", "replace") if ob else ""; perr = eb[0].decode("utf-8", "replace") if eb else ""
    frame = None
    i = raw.rfind(MAGIC)
    if i >= 0:
        try: frame = json.loads(raw[i + len(MAGIC):].strip().splitlines()[0])
        except Exception: frame = None
    res["duration_s"] = round(time.time() - t0, 3)
    if over: res["killed"] = "output_cap"
    if frame is None:
        res.update(ok=False, exit_code=p.returncode, timed_out=False, stdout="", stderr="", stdout_truncated=False, stderr_truncated=False,
                   stdout_bytes=0, stderr_bytes=0, artifacts={}, artifacts_truncated=False, rejected_artifacts=[],
                   error=("container output over the cap" if over else f"no launcher result (container rc {p.returncode})") + ": " + perr[-1500:])
        if p.returncode == 137 and not over: res["killed"] = "container_timeout_or_oom"
        return res
    res.update({k: frame[k] for k in ("exit_code", "timed_out", "stdout", "stderr", "stdout_truncated", "stderr_truncated", "stdout_bytes",
                                      "stderr_bytes", "artifacts", "artifacts_truncated", "rejected_artifacts")})
    if frame["timed_out"]: res["killed"] = "timeout"
    elif frame["exit_code"] in (-9, 137): res["killed"] = "killed"
    res["ok"] = frame["exit_code"] == 0 and not frame["timed_out"] and res["killed"] is None and res["error"] is None
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--code", required=True); ap.add_argument("--inputs"); ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--mem", type=int, default=2048); ap.add_argument("--out", required=True); a = ap.parse_args()
    ins = {f.relative_to(a.inputs).as_posix(): f.read_bytes() for f in Path(a.inputs).rglob("*") if f.is_file()} if a.inputs else None
    r = run(Path(a.code).read_text(encoding="utf-8"), ins, a.timeout, a.mem)
    Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8"); print(json.dumps({k: r[k] for k in ("ok", "exit_code", "timed_out", "killed", "error", "duration_s")}))
