#!/bin/sh
# verifier sandbox: rootless podman in podman-machine-default entered via 'wsl --exec' (no systemd user session -> no /run/user/<uid>).
# Own storage (graph root + database) so the machine's old database cannot force /run/user/<uid> back as the run root.
# Runtime state (run root, tmpdir, pause.pid, crun, netns) lives on /dev/shm: tmpfs, cleared whenever the WSL VM / distro restarts
# (it restarts between idle calls), so podman never meets a stale boot id or a dead pause process.
export XDG_RUNTIME_DIR=/dev/shm/xdg-$(id -u)
mkdir -p "$XDG_RUNTIME_DIR/vrun" "$XDG_RUNTIME_DIR/vtmp" && chmod 700 "$XDG_RUNTIME_DIR"
exec podman --root "$HOME/.local/share/verifier-storage" --runroot "$XDG_RUNTIME_DIR/vrun" --tmpdir "$XDG_RUNTIME_DIR/vtmp" "$@"
