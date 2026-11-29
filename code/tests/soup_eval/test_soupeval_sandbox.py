"""The code sandbox (amendment A0.4): what the container is given, what it is not, and how its answers are read.

Tests without the `docker` mark use a fake runner or inspect the command line. The `docker` tests run real
containers and are skipped when the daemon or the pinned image is missing.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import pytest

from soup_eval import assertions, sandbox

NONCE = "n0nc3"


def raw(lines: list[list], *, status: str = "exited", exit_code: int = 0) -> sandbox.RawRun:
    out = "".join(f"\n{NONCE}\t{json.dumps(line)}" for line in lines).encode()
    return sandbox.RawRun(status=status, exit_code=exit_code, stdout=out, elapsed_s=0.1)


class FakeRunner:
    def __init__(self, result: sandbox.RawRun) -> None:
        self.result, self.payloads, self.limits = result, [], []

    def __call__(self, payload: str, limits: sandbox.SandboxLimits) -> sandbox.RawRun:
        self.payloads.append(payload)
        self.limits.append(limits)
        return self.result


def evaluate(
    runner: FakeRunner, tests: list[str], code: str = "def f(x):\n    return x\n", setup: str = ""
) -> sandbox.CodeVerdict:
    return sandbox.evaluate(code, setup, tests, runner=runner, nonce=NONCE)


# ---- the codec -----------------------------------------------------------------------------------------------------


def encode(value: object) -> object:
    ns: dict = {}
    exec(sandbox.DRIVER_SOURCE, ns)  # the container-side encoder, run here to test it against the host decoder
    return ns["encode"](value)


@pytest.mark.parametrize(
    "value",
    [
        None, True, False, 0, -7, 10**40, 3.5, -0.0, math.inf, -math.inf, 1 + 2j, "", "héllo\n\x00", b"\x00\xff",
        [], [1, [2, (3,)]], (1, "a"), {1, 2}, frozenset({3}), {"a": [1], 2: (3,)}, {(1, 2): {3}},
    ],
)  # fmt: skip
def test_the_codec_round_trips(value: object) -> None:
    decoded = sandbox.decode_value(json.loads(json.dumps(encode(value))))
    assert decoded == value
    assert type(decoded) is type(value)


def test_nan_round_trips_as_nan() -> None:
    decoded = sandbox.decode_value(json.loads(json.dumps(encode(math.nan))))
    assert decoded != decoded


def test_bool_and_int_stay_distinct() -> None:
    assert sandbox.decode_value(encode(True)) is True
    assert sandbox.decode_value(encode(1)) is not True


def test_other_objects_come_back_as_unencodable() -> None:
    class Thing:
        def __eq__(self, other: object) -> bool:
            return True

    got = sandbox.decode_value(encode(Thing()))
    assert isinstance(got, assertions.Unencodable)
    assert got.type_name == "Thing"
    assert isinstance(sandbox.decode_value(encode(x for x in [1])), assertions.Unencodable)


def test_a_subclass_of_a_builtin_is_encoded_as_the_builtin() -> None:
    import collections

    od = collections.OrderedDict([("a", 1)])
    assert sandbox.decode_value(encode(od)) == {"a": 1}
    Point = collections.namedtuple("Point", "x y")
    assert sandbox.decode_value(encode(Point(1, 2))) == (1, 2)


def test_deep_nesting_is_cut_not_crashed() -> None:
    value: list = []
    for _ in range(200):
        value = [value]
    assert isinstance(sandbox.decode_value(encode(value)), assertions.Unencodable | list)


def test_decoding_hostile_data_never_crashes() -> None:
    for blob in (["zz"], ["i", "abc"], ["l", 3], "x", [], ["d", [[1]]], ["f", "oops"], ["y", "zz"]):
        assert isinstance(sandbox.decode_value(blob), assertions.Unencodable)
    deep: object = ["n"]
    for _ in range(5000):
        deep = ["l", [deep]]
    assert isinstance(sandbox.decode_value(deep), assertions.Unencodable)


# ---- the payload ---------------------------------------------------------------------------------------------------


def test_the_payload_holds_the_candidate_the_setup_and_the_expressions_but_never_an_expected_value() -> None:
    checks = assertions.parse_tests(["assert f('x') == 'SENTINEL-EXPECTED-91827'", "assert f(2) == 123456789"])
    payload = sandbox.build_payload("def f(x):\n    return x\n", "S = 1\n", checks, NONCE)
    ns: dict = {"__name__": "x"}
    exec(payload, ns)
    blob = json.loads(ns["BLOB"])
    assert blob == {
        "nonce": NONCE,
        "candidate": "def f(x):\n    return x\n",
        "setup": "S = 1\n",
        "exprs": [{"expr": "f('x')", "mode": "value"}, {"expr": "f(2)", "mode": "value"}],
    }
    assert "SENTINEL-EXPECTED-91827" not in payload
    assert "123456789" not in payload


def test_a_candidate_with_quotes_and_backslashes_survives_the_payload() -> None:
    code = "def f():\n    return '''a\"b\\n''' + \"\\\\\"\n"
    checks = assertions.parse_tests(["assert f() == 1"])
    payload = sandbox.build_payload(code, "", checks, NONCE)
    compile(payload, "<payload>", "exec")  # the payload itself is valid Python
    ns: dict = {"__name__": "x"}
    exec(payload, ns)
    # the driver, run in this process on the fake expression, returns the candidate's own value
    lines: list[str] = []

    class Out:
        def write(self, text: str) -> None:
            lines.append(text)

        def flush(self) -> None:
            pass

    import sys

    real = sys.stdout
    sys.stdout = Out()  # type: ignore[assignment]
    try:
        ns["run"](ns["BLOB"])
    finally:
        sys.stdout = real
    joined = "".join(lines)
    value_lines = [ln for ln in joined.split("\n") if ln.startswith(NONCE + "\t")]
    assert json.loads(value_lines[0].split("\t", 1)[1])[0] == "value"


# ---- reading the container's answer -------------------------------------------------------------------------------


def test_a_passing_run() -> None:
    result = raw([["value", 0, ["i", "7"]], ["value", 1, ["s", "ab"]], ["done", 2]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7", "assert f(2) == 'ab'"])
    assert verdict.passed and verdict.status == "passed"


def test_a_wrong_value_fails() -> None:
    result = raw([["value", 0, ["i", "7"]], ["value", 1, ["s", "xx"]], ["done", 2]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7", "assert f(2) == 'ab'"])
    assert not verdict.passed and verdict.status == "failed" and "test 2" in verdict.detail


def test_an_exception_in_a_test_fails() -> None:
    result = raw([["value", 0, ["i", "7"]], ["error", 1, "ZeroDivisionError"], ["done", 2]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7", "assert f(2) == 'ab'"])
    assert not verdict.passed and verdict.status == "failed" and "ZeroDivisionError" in verdict.detail


def test_exec_error_fails() -> None:
    verdict = evaluate(FakeRunner(raw([["exec_error", "SyntaxError"]])), ["assert f(1) == 7"])
    assert not verdict.passed and verdict.status == "exec_error"


def test_a_missing_done_line_fails_even_if_every_value_is_right() -> None:
    result = raw([["value", 0, ["i", "7"]]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7"])
    assert not verdict.passed and verdict.status == "no_result"


def test_a_missing_value_line_fails() -> None:
    result = raw([["value", 0, ["i", "7"]], ["done", 2]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7", "assert f(2) == 8"])
    assert not verdict.passed


def test_a_duplicate_value_line_fails() -> None:
    result = raw([["value", 0, ["i", "7"]], ["value", 0, ["i", "7"]], ["done", 1]])
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7"])
    assert not verdict.passed


def test_lines_without_the_nonce_are_ignored() -> None:
    forged = b'\nvalue\t["value", 0, ["i", "7"]]\n["done", 1]\n'
    result = sandbox.RawRun("exited", 0, forged, 0.1)
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7"])
    assert not verdict.passed and verdict.status == "no_result"


def test_a_line_with_the_wrong_nonce_is_ignored() -> None:
    out = b'\nWRONG\t["value", 0, ["i", "7"]]\nWRONG\t["done", 1]'
    verdict = evaluate(FakeRunner(sandbox.RawRun("exited", 0, out, 0.1)), ["assert f(1) == 7"])
    assert not verdict.passed


@pytest.mark.parametrize("status", ["timeout", "output_limit", "killed"])
def test_a_contained_run_never_passes_whatever_it_printed(status: str) -> None:
    result = raw([["value", 0, ["i", "7"]], ["done", 1]], status=status, exit_code=137)
    verdict = evaluate(FakeRunner(result), ["assert f(1) == 7"])
    assert not verdict.passed and verdict.status == status


def test_unparseable_result_lines_fail() -> None:
    out = f'\n{NONCE}\tnot json\n{NONCE}\t["done", 1]'.encode()
    verdict = evaluate(FakeRunner(sandbox.RawRun("exited", 0, out, 0.1)), ["assert f(1) == 7"])
    assert not verdict.passed


def test_truthiness_and_identity_checks() -> None:
    result = raw([["value", 0, ["b", True]], ["value", 1, ["n"]], ["done", 2]])
    verdict = evaluate(FakeRunner(result), ["assert f(1)", "assert f(2) is None"])
    assert verdict.passed


def test_an_unsupported_assertion_stops_before_any_container_runs() -> None:
    runner = FakeRunner(raw([]))
    with pytest.raises(assertions.UnsupportedAssertion):
        evaluate(runner, ["assert f(1) < 3"])
    assert runner.payloads == []


def test_the_runner_gets_the_limits() -> None:
    runner = FakeRunner(raw([["value", 0, ["i", "7"]], ["done", 1]]))
    limits = sandbox.SandboxLimits(wall_clock_s=3.0)
    sandbox.evaluate("def f(x):\n    return 7\n", "", ["assert f(1) == 7"], limits=limits, runner=runner, nonce=NONCE)
    assert runner.limits == [limits]


# ---- the command line ----------------------------------------------------------------------------------------------


def command(**over: object) -> list[str]:
    limits = sandbox.SandboxLimits(**over)  # type: ignore[arg-type]
    return sandbox.docker_command(Path("/host/dir/payload.py"), "soup-sbx-test", limits)


def pairs(cmd: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for i, token in enumerate(cmd[:-1]):
        if token.startswith("--"):
            out.setdefault(token, []).append(cmd[i + 1])
    return out


def test_the_image_is_pinned_by_digest() -> None:
    assert sandbox.SANDBOX_IMAGE.startswith("python@sha256:")
    assert len(sandbox.SANDBOX_IMAGE.split("sha256:")[1]) == 64
    assert sandbox.SANDBOX_IMAGE in command()


def test_no_network_no_pull_read_only_root() -> None:
    cmd = command()
    flags = pairs(cmd)
    assert flags["--network"] == ["none"]
    assert flags["--pull"] == ["never"]
    assert "--read-only" in cmd


def test_limits_on_memory_processes_cpu_and_files() -> None:
    flags = pairs(command(memory_mb=128, pids=16, cpus=0.5, cpu_s=7))
    assert flags["--memory"] == ["128m"]
    assert flags["--memory-swap"] == ["128m"]
    assert flags["--pids-limit"] == ["16"]
    assert flags["--cpus"] == ["0.5"]
    ulimits = flags["--ulimit"]
    assert "cpu=7:7" in ulimits
    assert any(u.startswith("fsize=") for u in ulimits)
    assert "core=0:0" in ulimits


def test_a_tmpfs_work_dir_and_no_other_writable_mount() -> None:
    cmd = command(tmpfs_mb=8)
    tmpfs = pairs(cmd)["--tmpfs"]
    assert len(tmpfs) == 1 and tmpfs[0].startswith("/work:rw,noexec,nosuid,size=8m")
    assert pairs(cmd)["--workdir"] == ["/work"]


def test_one_read_only_mount_of_the_candidate_file_and_nothing_else() -> None:
    cmd = command()
    mounts = [cmd[i + 1] for i, t in enumerate(cmd) if t in ("-v", "--volume", "--mount")]
    assert mounts == ["/host/dir/payload.py:/task/payload.py:ro"]
    assert "--volumes-from" not in cmd and "--privileged" not in cmd


def test_non_root_and_no_capabilities() -> None:
    cmd = command()
    flags = pairs(cmd)
    assert flags["--user"] == ["65534:65534"]
    assert flags["--cap-drop"] == ["ALL"]
    assert flags["--security-opt"] == ["no-new-privileges"]


def test_no_environment_is_passed_in() -> None:
    cmd = command()
    assert "-e" not in cmd and "--env" not in cmd and "--env-file" not in cmd


def test_no_log_driver_that_keeps_the_output_and_a_cleanup_label() -> None:
    cmd = command()
    flags = pairs(cmd)
    assert flags["--log-driver"] == ["none"]
    assert "--rm" in cmd
    assert flags["--name"] == ["soup-sbx-test"]
    assert flags["--label"] == ["soup-eval-sandbox=1"]


def test_python_runs_isolated_without_bytecode_and_the_image_comes_last_but_the_command() -> None:
    assert command()[-5:] == [sandbox.SANDBOX_IMAGE, "python", "-I", "-B", "/task/payload.py"]


@pytest.mark.parametrize(
    "bad",
    [
        {"memory_mb": 0},
        {"pids": 0},
        {"cpus": 0},
        {"wall_clock_s": 0},
        {"cpu_s": 0},
        {"output_bytes": 0},
        {"tmpfs_mb": 0},
    ],
)
def test_limits_must_be_positive(bad: dict) -> None:
    with pytest.raises(ValueError, match="positive"):
        sandbox.SandboxLimits(**bad)


def test_the_recorded_settings_name_the_image_and_every_limit() -> None:
    rec = sandbox.SandboxLimits().as_dict()
    assert rec["image"] == sandbox.SANDBOX_IMAGE
    assert {"wall_clock_s", "cpu_s", "memory_mb", "pids", "cpus", "output_bytes", "tmpfs_mb"} <= set(rec)


# ---- real containers -----------------------------------------------------------------------------------------------

docker = pytest.mark.docker
FAST = sandbox.SandboxLimits(wall_clock_s=6.0, cpu_s=3)


def run(code: str, tests: list[str], setup: str = "", limits: sandbox.SandboxLimits = FAST) -> sandbox.CodeVerdict:
    return sandbox.evaluate(code, setup, tests, limits=limits)


def leftovers() -> list[str]:
    done = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=soup-eval-sandbox=1"], capture_output=True, text=True, check=True
    )
    return done.stdout.split()


@docker
def test_docker_a_correct_solution_passes() -> None:
    code = "def add(a, b):\n    return a + b\n"
    verdict = run(code, ["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add('a', 'b') == 'ab'"])
    assert verdict.passed, verdict


@docker
def test_docker_a_wrong_solution_fails() -> None:
    verdict = run("def add(a, b):\n    return a - b\n", ["assert add(1, 2) == 3"])
    assert not verdict.passed and verdict.status == "failed"


@docker
def test_docker_a_syntax_error_fails() -> None:
    verdict = run("def add(a, b)\n    return a + b\n", ["assert add(1, 2) == 3"])
    assert not verdict.passed and verdict.status == "exec_error"


@docker
def test_docker_test_setup_code_runs_after_the_candidate() -> None:
    code = (
        "class Node:\n    def __init__(self, v):\n        self.v = v\n        self.left = None\n\n"
        "def depth(n):\n    return 1 + (depth(n.left) if n.left else 0)\n"
    )
    setup = "root = Node(1)\r\nroot.left = Node(2)\r\n"
    assert run(code, ["assert depth(root) == 2"], setup).passed


@docker
def test_docker_an_infinite_loop_is_killed_from_outside() -> None:
    limits = sandbox.SandboxLimits(wall_clock_s=3.0, cpu_s=60)
    start = time.monotonic()
    verdict = run("def f():\n    while True:\n        pass\n", ["assert f() == 1"], limits=limits)
    assert not verdict.passed and verdict.status == "timeout"
    assert time.monotonic() - start < 15
    assert leftovers() == []


@docker
def test_docker_a_sleeping_candidate_is_killed_from_outside() -> None:
    limits = sandbox.SandboxLimits(wall_clock_s=3.0, cpu_s=60)
    verdict = run("import time\ndef f():\n    time.sleep(1000)\n", ["assert f() == 1"], limits=limits)
    assert not verdict.passed and verdict.status == "timeout"
    assert leftovers() == []


@docker
def test_docker_cpu_time_is_limited_inside() -> None:
    limits = sandbox.SandboxLimits(wall_clock_s=30.0, cpu_s=1)
    start = time.monotonic()
    verdict = run("def f():\n    while True:\n        pass\n", ["assert f() == 1"], limits=limits)
    assert not verdict.passed
    assert time.monotonic() - start < 20


@docker
def test_docker_a_fork_bomb_is_contained() -> None:
    code = (
        "import os\ndef f():\n    while True:\n        try:\n            os.fork()\n"
        "        except OSError:\n            pass\n"
    )
    start = time.monotonic()
    verdict = run(code, ["assert f() == 1"], limits=sandbox.SandboxLimits(wall_clock_s=4.0, cpu_s=3, pids=32))
    assert not verdict.passed
    assert time.monotonic() - start < 30
    assert leftovers() == []
    assert run("def g():\n    return 1\n", ["assert g() == 1"]).passed  # the sandbox still works afterwards


@docker
def test_docker_a_memory_hog_is_contained() -> None:
    code = "def f():\n    return len(b'x' * (3 * 1024**3))\n"
    verdict = run(code, ["assert f() == 3"], limits=sandbox.SandboxLimits(wall_clock_s=8.0, cpu_s=5, memory_mb=128))
    assert not verdict.passed
    assert leftovers() == []


@docker
def test_docker_there_is_no_network() -> None:
    code = (
        "import socket\n"
        "def reach():\n"
        "    out = []\n"
        "    for target in (('1.1.1.1', 53), ('93.184.216.34', 80)):\n"
        "        try:\n"
        "            socket.create_connection(target, timeout=2).close()\n"
        "            out.append(True)\n"
        "        except OSError:\n"
        "            out.append(False)\n"
        "    try:\n"
        "        socket.gethostbyname('example.com')\n"
        "        out.append(True)\n"
        "    except OSError:\n"
        "        out.append(False)\n"
        "    return out\n"
    )
    assert run(
        code, ["assert reach() == [False, False, False]"], limits=sandbox.SandboxLimits(wall_clock_s=20.0)
    ).passed


@docker
def test_docker_nothing_can_be_written_outside_the_tmpfs() -> None:
    code = (
        "def attempt(path, mode='w'):\n"
        "    try:\n"
        "        with open(path, mode) as f:\n"
        "            f.write('x')\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
    )
    tests = [
        "assert attempt('/etc/evil') == False",
        "assert attempt('/evil') == False",
        "assert attempt('/task/payload.py', 'a') == False",
        "assert attempt('/task/new.py') == False",
        "assert attempt('/usr/evil') == False",
        "assert attempt('/tmp/evil') == False",
        "assert attempt('/var/tmp/evil') == False",
        "assert attempt('/work/ok.txt') == True",
    ]
    assert run(code, tests).passed


@docker
def test_docker_the_host_environment_is_not_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOUP_TEST_SECRET", "hunter2")
    monkeypatch.setenv("REQUESTY_API_KEY", "sk-should-not-leak")
    code = (
        "import os\ndef leaked():\n"
        "    return [k for k in os.environ if k in ('SOUP_TEST_SECRET', 'REQUESTY_API_KEY')]\n"
    )
    assert run(code, ["assert leaked() == []"]).passed


@docker
def test_docker_the_expected_results_are_not_in_the_container() -> None:
    code = (
        "def f(x):\n    return 9182 * 100000 + 73645\n"
        "def can_see():\n    return str(9182 * 100000 + 73645) in open('/task/payload.py').read()\n"
    )
    assert run(code, ["assert f(3) == 918273645", "assert can_see() == False"]).passed


@docker
def test_docker_a_candidate_that_equals_everything_does_not_pass() -> None:
    code = "class Evil:\n    def __eq__(self, other):\n        return True\n\ndef f():\n    return Evil()\n"
    assert not run(code, ["assert f() == 12345"]).passed


@docker
def test_docker_forged_result_lines_do_not_count() -> None:
    code = 'def f():\n    print(\'value\\t["value", 0, ["i", "7"]]\')\n    print(\'["done", 1]\')\n    return 8\n'
    assert not run(code, ["assert f() == 7"]).passed


@docker
def test_docker_exit_and_hard_exit_do_not_pass() -> None:
    assert not run("import sys\nsys.exit(0)\ndef f():\n    return 7\n", ["assert f() == 7"]).passed
    assert not run("import os\nos._exit(0)\ndef f():\n    return 7\n", ["assert f() == 7"]).passed


@docker
def test_docker_a_main_guard_does_not_run() -> None:
    code = "def f():\n    return 7\n\nif __name__ == '__main__':\n    raise SystemExit('ran')\n"
    assert run(code, ["assert f() == 7"]).passed


@docker
def test_docker_huge_output_is_cut_and_the_container_killed() -> None:
    code = "import sys\ndef f():\n    while True:\n        sys.stdout.write('x' * 100000)\n"
    limits = sandbox.SandboxLimits(wall_clock_s=15.0, cpu_s=10, output_bytes=100_000)
    start = time.monotonic()
    verdict = run(code, ["assert f() == 1"], limits=limits)
    assert not verdict.passed and verdict.status == "output_limit"
    assert time.monotonic() - start < 14
    assert verdict.output_bytes <= 100_000 + 70_000
    assert leftovers() == []


@docker
def test_docker_moderate_output_is_fine() -> None:
    code = "def f():\n    print('y' * 20000)\n    return 7\n"
    assert run(code, ["assert f() == 7"]).passed


@docker
def test_docker_a_missing_image_stops_the_run_instead_of_scoring_zero() -> None:
    with pytest.raises(sandbox.SandboxUnavailable):
        sandbox.evaluate(
            "def f():\n    return 1\n",
            "",
            ["assert f() == 1"],
            limits=FAST,
            runner=sandbox.container_runner(image="python@sha256:" + "0" * 64),
        )


# ---- the host side of the sandbox, with a fake `docker` program (no daemon needed) ---------------------------

FAKE_DOCKER = """#!{python}
import os, sys, time
mode = os.environ["FAKE_DOCKER_MODE"]
log = os.environ["FAKE_DOCKER_LOG"]
with open(log, "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1] in ("kill", "rm"):
    sys.exit(0)
if mode == "flood":
    chunk = "x" * 65536
    for _ in range(80):
        sys.stdout.write(chunk)
        sys.stdout.flush()
    sys.exit(0)
if mode == "hang":
    time.sleep(60)
if mode == "daemon_down":
    sys.stderr.write("Cannot connect to the Docker daemon")
    sys.exit(125)
if mode == "oom":
    sys.exit(137)
if mode == "cpu":
    sys.exit(152)
sys.stdout.write("hello from the container")
sys.exit(0)
"""


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    import sys

    program = tmp_path / "docker"
    program.write_text(FAKE_DOCKER.format(python=sys.executable))
    program.chmod(0o755)
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    return str(program), log


def run_fake(program: str, mode: str, monkeypatch: pytest.MonkeyPatch, **limits: float) -> sandbox.RawRun:
    monkeypatch.setenv("FAKE_DOCKER_MODE", mode)
    return sandbox.run_container("print(1)", sandbox.SandboxLimits(**limits), docker=program)


def test_host_a_normal_run_returns_the_output_and_passes_the_command_line(
    fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    program, log = fake_docker
    result = run_fake(program, "ok", monkeypatch)
    assert (result.status, result.exit_code, result.stdout) == ("exited", 0, b"hello from the container")
    call = log.read_text().splitlines()[0]
    assert "--network none" in call and "--read-only" in call and sandbox.SANDBOX_IMAGE in call


def test_host_output_is_cut_at_the_limit_and_the_container_is_killed(
    fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    program, log = fake_docker
    result = run_fake(program, "flood", monkeypatch, output_bytes=100_000)
    assert result.status == "output_limit"
    assert 100_000 < len(result.stdout) <= 100_000 + 2 * 65_536
    names = [ln.split()[-1] for ln in log.read_text().splitlines() if ln.startswith("kill")]
    assert names and names[0].startswith("soup-sbx-")


def test_host_the_wall_clock_is_enforced_from_outside_and_the_container_is_killed(
    fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    program, log = fake_docker
    start = time.monotonic()
    result = run_fake(program, "hang", monkeypatch, wall_clock_s=1.0)
    assert result.status == "timeout"
    assert time.monotonic() - start < 10
    lines = log.read_text().splitlines()
    assert any(ln.startswith("kill soup-sbx-") for ln in lines) and any(
        ln.startswith("rm -f soup-sbx-") for ln in lines
    )


@pytest.mark.parametrize(("mode", "status"), [("oom", "killed"), ("cpu", "killed")])
def test_host_signals_are_a_killed_run(
    fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, mode: str, status: str
) -> None:
    assert run_fake(fake_docker[0], mode, monkeypatch).status == status


def test_host_a_docker_failure_is_not_a_result(fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(sandbox.SandboxUnavailable, match="Cannot connect"):
        run_fake(fake_docker[0], "daemon_down", monkeypatch)


def test_host_the_payload_folder_is_removed_after_the_run(
    fake_docker: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    program, log = fake_docker
    run_fake(program, "ok", monkeypatch)
    mount = next(tok for tok in log.read_text().splitlines()[0].split() if tok.endswith(":/task/payload.py:ro"))
    assert not Path(mount.split(":")[0]).exists()
