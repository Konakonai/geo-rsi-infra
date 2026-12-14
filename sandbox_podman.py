"""Per-task OCI Container Sandbox (rootless Podman & Docker compatible).

Architecture (Phase 3, `docs/RESEARCH_PLAN.md`):
- Starts ONE lightweight container per task attempt (`CMD ["sleep", "infinity"]`) to avoid
  per-step container cold-start overhead across 35k-52k rollouts.
- Enforces OS-level boundaries on the container:
    * `--network=none` (zero outbound/inbound network)
    * `--read-only` root filesystem + `--tmpfs /tmp:rw,size=512m`
    * `--memory=<mem> --memory-swap=<mem>` (hard cgroup v2 memory cap, swap=0)
    * `--pids-limit=256` (fork-bomb protection)
    * `--cap-drop=ALL --security-opt=no-new-privileges`
    * Kernel-enforced `:ro` bind mounts for `/work/data` and `/work/tools`
- Prevents `setsid` / `nohup` / `disown` cross-step timeout evasion WITHOUT privileged nested
  namespaces: after EVERY `exec` step (whether normal exit or timeout), runs a fast `/proc`
  reaper inside the container's isolated PID namespace that SIGKILLs every process with
  `pid > 1` (everything except container PID 1 `sleep infinity`).
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path

_REAPER_PY = (
    "import os, signal, time\n"
    "me = os.getpid()\n"
    "def keep(pid):\n"
    "    if pid in (1, me):\n"
    "        return True\n"
    "    try:\n"
    "        cmd = open(f'/proc/{pid}/cmdline', 'rb').read()\n"
    "        if cmd == b'sleep\\x00infinity\\x00':\n"
    "            return True\n"
    "    except OSError:\n"
    "        return True\n"
    "    return False\n"
    "killed = set()\n"
    "for _ in range(3):\n"
    "    victims = [int(p) for p in os.listdir('/proc') if p.isdigit() and not keep(int(p))]\n"
    "    if not victims:\n"
    "        break\n"
    "    for pid in victims:\n"
    "        try:\n"
    "            os.kill(pid, signal.SIGKILL)\n"
    "            killed.add(pid)\n"
    "        except ProcessLookupError:\n"
    "            pass\n"
    "    time.sleep(0.02)\n"
    "print(f'REAPED={len(killed)}')\n"
)


def detect_container_runtime(preferred: str = "podman") -> str:
    if shutil.which(preferred):
        return preferred
    alt = "docker" if preferred == "podman" else "podman"
    if shutil.which(alt):
        return alt
    raise RuntimeError("Neither `podman` nor `docker` found in PATH.")


class OCITaskSandbox:
    """Context manager managing one isolated OCI container for a single task attempt."""

    def __init__(
        self,
        *,
        image: str,
        work_dir: Path,
        input_data_dir: Path,
        ro_tools_dir: Path | None = None,
        memory_max: str = "4g",
        pids_limit: int = 256,
        runtime: str | None = None,
    ) -> None:
        self.image = image
        self.work_dir = work_dir.resolve()
        self.input_data_dir = input_data_dir.resolve()
        self.ro_tools_dir = ro_tools_dir.resolve() if ro_tools_dir is not None else None
        self.memory_max = memory_max.lower()
        self.pids_limit = pids_limit
        self.runtime = runtime or detect_container_runtime()
        self.container_name = f"geo-rsi-{uuid.uuid4().hex[:12]}"
        self._started = False

    def start(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "data").mkdir(exist_ok=True)
        cmd = [
            self.runtime,
            "run",
            "-d",
            "--rm",
            "--init",
            "--name", self.container_name,
            "--network=none",
            "--read-only",
            "--tmpfs", "/tmp:rw,size=512m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit", str(self.pids_limit),
            "--memory", self.memory_max,
            "--memory-swap", self.memory_max,
            "--workdir", "/work",
            "-e", "HOME=/work",
            "-e", "TMPDIR=/tmp",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{self.work_dir}:/work:rw",
            "-v", f"{self.input_data_dir}:/work/data:ro",
        ]
        if self.ro_tools_dir is not None and self.ro_tools_dir.exists():
            (self.work_dir / "tools").mkdir(exist_ok=True)
            cmd += ["-v", f"{self.ro_tools_dir}:/work/tools:ro"]
        cmd += [self.image, "sleep", "infinity"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start {self.runtime} container: {proc.stderr.strip()}")
        self._started = True

    def reap_step_processes(self) -> int:
        """SIGKILL all processes in the container's PID namespace except PID 1 (`sleep infinity`)."""
        if not self._started:
            return 0
        proc = subprocess.run(
            [self.runtime, "exec", self.container_name, "python3", "-c", _REAPER_PY],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("REAPED="):
                try:
                    return int(line.split("=", 1)[1].strip())
                except ValueError:
                    return 0
        return 0

    def exec_bash(self, command: str, *, timeout_s: int = 180) -> tuple[int, str, float]:
        if not self._started:
            raise RuntimeError("OCITaskSandbox must be started before exec_bash().")
        t0 = time.time()
        rc = 0
        combined = ""
        try:
            proc = subprocess.run(
                [self.runtime, "exec", "-w", "/work", self.container_name, "bash", "-c", command],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            elapsed = time.time() - t0
            rc = proc.returncode
            combined = proc.stdout
            if proc.stderr:
                combined += ("\n[STDERR]\n" if combined else "[STDERR]\n") + proc.stderr
            if rc in (-9, 137):
                combined += f"\n[KILLED: likely exceeded sandbox MemoryMax={self.memory_max}]"
        except subprocess.TimeoutExpired as e:
            elapsed = time.time() - t0
            rc = 124
            out = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            combined = f"[TIMEOUT after {timeout_s}s]\n{out}\n{err}"
        finally:
            n_reaped = self.reap_step_processes()
        if n_reaped > 0:
            combined += (
                f"\n[SANDBOX NOTE] Reaped {n_reaped} lingering background process(es) on step exit; "
                "background jobs do not persist across bash calls."
            )
        return rc, combined.strip(), elapsed

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        subprocess.run(
            [self.runtime, "rm", "-f", self.container_name],
            capture_output=True,
            text=True,
            timeout=15,
        )

    def __enter__(self) -> OCITaskSandbox:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
