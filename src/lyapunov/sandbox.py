"""A long-lived, locked-down Docker container that runs untrusted Python.

One container is started per environment and reused across episodes, so a tool call costs a
`docker exec` rather than a container start.
"""

import atexit
import subprocess
from dataclasses import dataclass

IMAGE = "lyapunov-sandbox:0.1"
LABEL = "lyapunov.sandbox=1"
TIMEOUT_EXIT_CODE = 124  # what coreutils `timeout` returns when it stops the program


@dataclass(frozen=True)
class Limits:
    memory: str = "512m"
    cpus: str = "1"
    pids: int = 64
    timeout_seconds: int = 10


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int

    @property
    def timed_out(self) -> bool:
        return self.exit_code == TIMEOUT_EXIT_CODE


class DockerSandbox:
    def __init__(self, limits: Limits = Limits()) -> None:
        self._limits = limits
        command = [
            "docker", "run", "--detach", "--rm",
            "--label", LABEL,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/work:rw,size=64m,uid=65534,gid=65534",
            "--user", "65534:65534",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", limits.memory,
            "--memory-swap", limits.memory,
            "--cpus", limits.cpus,
            "--pids-limit", str(limits.pids),
            IMAGE, "sleep", "infinity",
        ]  # fmt: skip
        started = subprocess.run(command, check=True, capture_output=True, text=True)
        self.container_id = started.stdout.strip()
        self._closed = False
        atexit.register(self.close)

    def run_python(self, code: str) -> ExecResult:
        """Run `code` in a fresh interpreter inside the container, reading it from stdin."""
        command = [
            "docker", "exec", "--interactive", self.container_id,
            "timeout", "--kill-after=1", str(self._limits.timeout_seconds), "python", "-",
        ]  # fmt: skip
        finished = subprocess.run(command, input=code, capture_output=True, text=True)
        return ExecResult(finished.stdout, finished.stderr, finished.returncode)

    def reset(self) -> None:
        """Delete everything written to /work, so the next episode starts clean."""
        command = [
            "docker",
            "exec",
            self.container_id,
            "find",
            "/work",
            "-mindepth",
            "1",
            "-delete",
        ]
        subprocess.run(command, check=True, capture_output=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        subprocess.run(["docker", "rm", "--force", self.container_id], capture_output=True)
        atexit.unregister(self.close)
