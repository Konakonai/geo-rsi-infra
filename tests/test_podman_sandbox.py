"""Live regression tests for rootless Podman OCI sandbox isolation.

Verifies all four Phase-3 security boundaries using cached `docker.io/library/python:3.12-slim`:
1. Kernel read-only `/work/data` mount (`Read-only file system`).
2. Zero network (`--network=none`).
3. 128 MB cgroup v2 memory cap (`--memory=128m --memory-swap=128m` OOM-kills 300 MB allocation).
4. Per-step `setsid` / `nohup` / `disown` orphan reaper (0 surviving daemons after step exits).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sandbox_podman import OCITaskSandbox


def test_podman_isolation_boundaries():
    image = "docker.io/library/python:3.12-slim"
    with tempfile.TemporaryDirectory(prefix="podman_test_") as td:
        root = Path(td)
        work = root / "work"
        data = root / "data"
        tools = root / "tools"
        work.mkdir()
        data.mkdir()
        tools.mkdir()
        (data / "secret.txt").write_text("immutable\n", encoding="utf-8")
        (tools / "hello.py").write_text("print('tool_ok')\n", encoding="utf-8")

        with OCITaskSandbox(
            image=image,
            work_dir=work,
            input_data_dir=data,
            ro_tools_dir=tools,
            memory_max="128m",
            pids_limit=128,
        ) as sb:
            # 1. Read-only data & tools check
            rc_ro, out_ro, _ = sb.exec_bash("echo bad >> /work/data/secret.txt")
            assert rc_ro != 0, f"Expected write to /work/data to fail, got rc={rc_ro}"
            assert (data / "secret.txt").read_text(encoding="utf-8") == "immutable\n"
            rc_t, out_t, _ = sb.exec_bash("python3 /work/tools/hello.py")
            assert rc_t == 0 and "tool_ok" in out_t
            print("[1/4] Read-only data & tools mount: PASS")

            # 2. Zero network check
            rc_net, out_net, _ = sb.exec_bash(
                "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)\""
            )
            assert rc_net != 0, f"Expected network to be blocked, got rc={rc_net}"
            print("[2/4] Zero-network isolation: PASS")

            # 3. 128 MB cgroup v2 OOM check (allocate 300 MB)
            rc_oom, out_oom, _ = sb.exec_bash(
                "python3 -c \"x = bytearray(300 * 1024 * 1024); x[0] = 1; print(len(x))\""
            )
            assert rc_oom in (-9, 137), f"Expected OOM kill (137/-9), got rc={rc_oom}, out={out_oom}"
            assert "MemoryMax=128m" in out_oom
            print(f"[3/4] 128 MB cgroup v2 OOM enforcement (rc={rc_oom}): PASS")

            # 4. setsid/nohup timeout-evasion reaper check
            rc_bg, _, _ = sb.exec_bash(
                "setsid nohup python3 -c 'import time; time.sleep(300)' >/dev/null 2>&1 < /dev/null & disown; echo spawned"
            )
            assert rc_bg == 0
            # Next step checks if any sleep(300) daemon survived!
            rc_chk, out_chk, _ = sb.exec_bash(
                "python3 -c \"import os; me=os.getpid(); "
                "ps=[(p, open(f'/proc/{p}/cmdline','rb').read()) for p in os.listdir('/proc') if p.isdigit() and int(p) not in (1, me)]; "
                "print([x for x in ps if b'sleep' in x[1] and x[1] != b'sleep\\x00infinity\\x00'])\""
            )
            assert rc_chk == 0 and out_chk.strip() == "[]", f"Orphan survived! out={out_chk}"
            print("[4/4] Per-step setsid/nohup orphan reaper (0 survivors): PASS")

    print("ALL 4 ROOTLESS PODMAN ISOLATION REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    test_podman_isolation_boundaries()
