import subprocess

from lyapunov.sandbox import DockerSandbox


def test_runs_code_and_reports_streams_and_exit_code(sandbox: DockerSandbox) -> None:
    result = sandbox.run_python(
        "import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(3)"
    )
    assert (result.stdout, result.stderr, result.exit_code) == ("out\n", "err\n", 3)
    assert not result.timed_out


def test_stops_code_that_runs_past_the_time_limit(sandbox: DockerSandbox) -> None:
    result = sandbox.run_python("while True: pass")
    assert result.timed_out


def test_has_no_network(sandbox: DockerSandbox) -> None:
    code = "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=1)"
    assert sandbox.run_python(code).exit_code != 0


def test_runs_as_nobody_with_only_work_writable(sandbox: DockerSandbox) -> None:
    code = (
        "import os\n"
        "print(os.getuid())\n"
        "open('/work/ok', 'w').write('x')\n"
        "open('/tmp/blocked', 'w')\n"
    )
    result = sandbox.run_python(code)
    assert result.stdout == "65534\n"
    assert "Read-only file system" in result.stderr


def test_reset_clears_work(sandbox: DockerSandbox) -> None:
    sandbox.run_python("open('/work/left-over', 'w').write('x')")
    sandbox.reset()
    assert sandbox.run_python("import os\nprint(os.listdir('/work'))").stdout == "[]\n"


def test_close_removes_the_container_and_is_idempotent() -> None:
    box = DockerSandbox()
    box.close()
    box.close()
    listed = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", f"id={box.container_id}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert listed.stdout == ""
