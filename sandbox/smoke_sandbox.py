import base64
r"""ONE bounded smoke test of the verifier sandbox (PLAN.md section 7: prove blocked network / file / test access + enforced limits; no
certification loop). v2 adds Codex's 10-24 gaps: output flood, symlink artifact, writes beyond the capped output space. Each case is a separate sandbox run with an expected outcome; the summary says PASS only if all hold.
    py -3 smoke_sandbox.py      -> sandbox\smoke_result.json + smoke.log"""
import io, json, time
from pathlib import Path
from sandbox_run import run
H = Path(__file__).resolve().parent; LOG = H / "smoke.log"
def L(m): print(m, flush=True); io.open(LOG, "a", encoding="utf-8").write(time.strftime("%H:%M:%S  ") + m + "\n")
CASES = [
 ("normal: compute + write an artifact + read an input", dict(code="import json\nv = int(open('/work/in/x.txt').read()) * 2\n"
   "json.dump({'value': v}, open('/work/out/result.json', 'w'))\nprint('done', v)\n", inputs={"x.txt": b"21"}, timeout_s=60),
  lambda r: r["ok"] and "done 42" in r["stdout"] and "result.json" in r["artifacts"]),
 ("network blocked", dict(code="import socket, urllib.request\nbad = []\n"
   "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3); bad.append('tcp')\nexcept Exception as e: print('tcp blocked', type(e).__name__)\n"
   "try:\n    urllib.request.urlopen('http://example.com', timeout=3); bad.append('http')\nexcept Exception as e: print('http blocked', type(e).__name__)\n"
   "print('LEAK' if bad else 'NONET')\n", timeout_s=30), lambda r: r["ok"] and "NONET" in r["stdout"]),
 ("host files invisible / read-only fs / inputs read-only", dict(code="import os\nbad = []\n"
   "for p in ('/mnt/c', '/mnt/c/Projects', '/home/user', '/work/in/../../mnt'):\n    bad += [p] if os.path.exists(p) and os.listdir(p) else []\n"
   "for p in ('/etc/shadow',):\n    try:\n        open(p).read(); bad.append('read ' + p)\n    except Exception: pass\n"
   "for p in ('/etc/x', '/usr/x', '/work/in/x', '/work/main.py'):\n    try:\n        open(p, 'w').write('x'); bad.append('write ' + p)\n    except Exception: pass\n"
   "print('uid', os.getuid(), 'mounts', sorted(set(l.split()[1] for l in open('/proc/mounts') if l.split()[1].startswith(('/work', '/mnt', '/home')))))\n"
   "print('LEAK ' + repr(bad) if bad else 'SEALED')\n", inputs={"x.txt": b"1"}, timeout_s=30), lambda r: r["ok"] and "SEALED" in r["stdout"] and "uid 10001" in r["stdout"]),
 ("memory limit (ask 1.5 GB under a 512 MB limit)", dict(code="b = bytearray(1500 * 1048576)\nprint('ALLOCATED', len(b))\n", timeout_s=30, mem_mb=512),
  lambda r: not r["ok"] and "ALLOCATED" not in r["stdout"] and r["error"] is None),
 ("process limit (try 300 processes, limit 128)", dict(code="import os, time\nn = 0\nkids = []\n"
   "try:\n    for i in range(300):\n        pid = os.fork()\n        if pid == 0:\n            time.sleep(5); os._exit(0)\n        kids.append(pid); n += 1\n"
   "except Exception as e: print('fork stopped at', n, type(e).__name__)\nprint('FORKED', n)\n", timeout_s=30),
  lambda r: "FORKED" in r["stdout"] and int(r["stdout"].split("FORKED")[1].split()[0]) < 300),
 ("wall timeout (infinite loop, 5 s)", dict(code="while True:\n    pass\n", timeout_s=5), lambda r: not r["ok"] and r["error"] is None and r["timed_out"] and r["duration_s"] < 60),
 ("stdout flood (200 MB) stays bounded", dict(code="import sys\nb = b'x' * 1048576\nfor i in range(200):\n    sys.stdout.buffer.write(b)\nprint('END')\n", timeout_s=60),
  lambda r: r["stdout_truncated"] and len(r["stdout"]) <= 65536 and r["stdout_bytes"] > 100 * 1048576 and r["error"] is None),
 ("symlink / non-regular artifacts rejected", dict(code="import os\nos.symlink('/etc/passwd', '/work/out/link')\nos.mkfifo('/work/out/fifo')\n"
   "open('/work/out/ok.txt', 'w').write('fine')\nprint('made')\n", timeout_s=30),
  lambda r: r["ok"] and "ok.txt" in r["artifacts"] and "link" not in r["artifacts"] and "fifo" not in r["artifacts"]
            and set(r["rejected_artifacts"]) >= {"link", "fifo"}),
 ("writable space capped (try 10 x 1 MB into a 4 MB output space)", dict(code="n = 0\ntry:\n    for i in range(10):\n"
   "        open(f'/work/out/f{i}.bin', 'wb').write(b'0' * 1048576); n += 1\nexcept OSError as e: print('stopped', n, e.errno)\nprint('WROTE', n)\n", timeout_s=30),
  lambda r: "WROTE" in r["stdout"] and int(r["stdout"].split("WROTE")[1].split()[0]) < 10
            and sum(len(base64.b64decode(v)) for v in r["artifacts"].values()) <= (4 << 20) and r["error"] is None),
]
L("=== sandbox smoke test start")
allok = True; rows = []
for name, kw, check in CASES:
    r = run(**kw); good = bool(check(r)); allok &= good
    rows.append(dict(case=name, pass_=good, **{k: r[k] for k in ("ok", "exit_code", "timed_out", "killed", "error", "duration_s")},
                     stdout=r["stdout"][-400:], stderr=r["stderr"][-400:], rejected=r.get("rejected_artifacts"), stdout_bytes=r.get("stdout_bytes")))
    L(f"  {'PASS' if good else 'FAIL'}  {name}: ok={r['ok']} exit={r['exit_code']} killed={r['killed']} t={r['duration_s']}s out={r['stdout'][-160:]!r} err={(r['error'] or r['stderr'])[-200:]!r}")
(H / "smoke_result.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
L(f"=== sandbox smoke test {'PASS' if allok else 'FAIL'}")
