r"""Build the verifier sandbox image "verifier-sandbox" in the WSL distro podman-machine-default (rootless podman, uid 1000).
    py -3 build_sandbox.py      log: sandbox\build_sandbox.log"""
import io, subprocess, time
from pathlib import Path
H = Path(__file__).resolve().parent; LOG = H / "build_sandbox.log"
def L(m): print(m, flush=True); io.open(LOG, "a", encoding="utf-8").write(time.strftime("%H:%M:%S  ") + m + "\n")
wsl = lambda p: "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]
# entering the VM gives no systemd user session (no /run/user/<uid>): pm.sh sets a private XDG_RUNTIME_DIR; --exec = no shell re-parsing
def podman(*args):
    return ["wsl.exe", "-d", "podman-machine-default", "--exec", "sh", wsl(H / "pm.sh"), *args]
t = time.time(); L("=== build_sandbox start")
r = subprocess.run(podman("build", "-t", "verifier-sandbox", "-f", wsl(H / "Containerfile"), wsl(H)),
                   capture_output=True, text=True, errors="replace")
io.open(H / "build_sandbox.out", "w", encoding="utf-8").write(r.stdout + r.stderr)
L(f"podman build rc {r.returncode} in {time.time() - t:.0f} s; tail: " + (r.stdout + r.stderr).strip()[-600:])
r = subprocess.run(podman("run", "--rm", "--network", "none", "verifier-sandbox",
                    "python", "-c", "import cadquery, pint, sympy, numpy, scipy; print('imports ok', cadquery.__version__, pint.__version__)"),
                   capture_output=True, text=True, errors="replace")
L(f"import check rc {r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")
L("=== build_sandbox done")
