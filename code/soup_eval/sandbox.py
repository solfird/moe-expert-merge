"""Run a candidate solution of a Code item in a container (amendment A0.4).

Never executes generated code outside the container. What the container gets: one read-only file, `payload.py`, with
the candidate code, the item's `test_setup_code`, and the EXPRESSIONS to evaluate (see `assertions.py`). It never gets
an expected result. It prints each value, encoded, on a line that starts with a random nonce; the host decodes the
values and compares them with the expected results it keeps.

Command line (`docker_command`): the image pinned by digest, `--pull never`, `--network none`, `--read-only`, one tmpfs
work directory, `--memory` with the same `--memory-swap`, `--pids-limit`, `--cpus`, `--ulimit` for CPU time, file size,
open files and core dumps, `--cap-drop ALL`, `--security-opt no-new-privileges`, a non-root user, no environment
variable, no log driver, and no volume but the read-only mount of the one payload file. The wall clock is enforced
from outside: the host kills the container when the time is up or when the output passes its limit.

Statuses of a run: `passed`, `failed` (a value is wrong or a test raised), `exec_error` (the candidate raised while it
loaded), `no_result` (the container ended without the closing line), `timeout`, `output_limit`, `killed` (out of
memory or CPU time). `SandboxUnavailable` is not a result: Docker itself failed, and the run stops.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from soup_eval import assertions

# python:3.12-slim-bookworm, the index digest read on 2026-11-19 with `docker images --digests`.
SANDBOX_IMAGE = "python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df"
CONTAINER_USER = "65534:65534"
LABEL = "soup-eval-sandbox=1"
_DOCKER_FAILED = (125, 126, 127)  # the exit codes of `docker run` itself, not of the program inside
_KILLED = (137, 152)  # SIGKILL (out of memory, or killed by us), SIGXCPU (CPU limit)


class SandboxUnavailable(RuntimeError):
    """Docker or the pinned image is not usable. No code was scored."""


@dataclass(frozen=True)
class SandboxLimits:
    """Defaults chosen here, not by the protocol: A0.4 names the kinds of limit and no values. Recorded in meta.json."""

    wall_clock_s: float = 20.0
    cpu_s: int = 10
    memory_mb: int = 256
    pids: int = 64
    cpus: float = 1.0
    output_bytes: int = 262_144
    tmpfs_mb: int = 16

    def __post_init__(self) -> None:
        for name in ("wall_clock_s", "cpu_s", "memory_mb", "pids", "cpus", "output_bytes", "tmpfs_mb"):
            if not getattr(self, name) > 0:
                raise ValueError(f"sandbox limit {name} must be positive, got {getattr(self, name)!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "image": SANDBOX_IMAGE,
            "user": CONTAINER_USER,
            "network": "none",
            "wall_clock_s": self.wall_clock_s,
            "cpu_s": self.cpu_s,
            "memory_mb": self.memory_mb,
            "pids": self.pids,
            "cpus": self.cpus,
            "output_bytes": self.output_bytes,
            "tmpfs_mb": self.tmpfs_mb,
        }


@dataclass(frozen=True)
class RawRun:
    status: str  # exited, timeout, output_limit, killed
    exit_code: int | None
    stdout: bytes  # stdout and stderr of the container, cut at the output limit
    elapsed_s: float


@dataclass(frozen=True)
class CodeVerdict:
    passed: bool
    status: str
    detail: str = ""
    output_bytes: int = 0
    elapsed_s: float = 0.0


# ---- the program that runs inside the container --------------------------------------------------------------------

DRIVER_SOURCE = '''\
import json
import sys


def encode(v, depth=0):
    """A value as tagged JSON: n b i f c s y l t S F d, or ["?", type name] for anything else."""
    if depth > 40:
        return ["?", "too deep"]
    try:
        if v is None:
            return ["n"]
        if isinstance(v, bool):
            return ["b", bool(v)]
        if isinstance(v, int):
            return ["i", str(int(v))]
        if isinstance(v, float):
            return ["f", repr(float(v))]
        if isinstance(v, complex):
            return ["c", repr(v.real), repr(v.imag)]
        if isinstance(v, str):
            return ["s", str.__str__(v)]
        if isinstance(v, bytes):
            return ["y", bytes(v).hex()]
        if isinstance(v, list):
            return ["l", [encode(x, depth + 1) for x in list(v)]]
        if isinstance(v, tuple):
            return ["t", [encode(x, depth + 1) for x in tuple(v)]]
        if isinstance(v, frozenset):
            return ["F", [encode(x, depth + 1) for x in frozenset(v)]]
        if isinstance(v, set):
            return ["S", [encode(x, depth + 1) for x in set(v)]]
        if isinstance(v, dict):
            return ["d", [[encode(k, depth + 1), encode(x, depth + 1)] for k, x in dict(v).items()]]
    except BaseException:
        return ["?", type(v).__name__]
    return ["?", type(v).__name__]


def run(blob):
    data = json.loads(blob)
    nonce = data["nonce"]
    out = sys.stdout

    def emit(*fields):
        out.write("\\n" + nonce + "\\t" + json.dumps(list(fields)) + "\\n")
        out.flush()

    namespace = {"__name__": "candidate"}
    try:
        exec(compile(data["candidate"], "<candidate>", "exec"), namespace)
        if data["setup"]:
            exec(compile(data["setup"], "<setup>", "exec"), namespace)
    except BaseException as error:
        emit("exec_error", type(error).__name__)
        return
    for index, item in enumerate(data["exprs"]):
        try:
            value = eval(compile(item["expr"], "<test>", "eval"), namespace)
            emit("value", index, encode(bool(value) if item["mode"] == "truth" else value))
        except BaseException as error:
            emit("error", index, type(error).__name__)
    emit("done", len(data["exprs"]))
'''


def build_payload(code: str, setup: str, checks: Sequence[assertions.Check], nonce: str) -> str:
    """The one file the container reads. It holds the expressions of the checks and nothing of their expected values."""
    blob = json.dumps(
        {"nonce": nonce, "candidate": code, "setup": setup, "exprs": assertions.container_expressions(checks)}
    )
    return f"{DRIVER_SOURCE}\n\nBLOB = {blob!r}\n\nif __name__ == '__main__':\n    run(BLOB)\n"


# ---- decoding what the container printed ---------------------------------------------------------------------------


def decode_value(node: Any) -> Any:
    """The host-side inverse of `encode`. Hostile or malformed data gives `Unencodable`, never an exception."""
    try:
        return _decode(node, 0)
    except (ValueError, TypeError, IndexError, KeyError, RecursionError, OverflowError):
        return assertions.Unencodable("undecodable")


def _decode(node: Any, depth: int) -> Any:
    if depth > 60 or not isinstance(node, list) or not node:
        raise ValueError("bad node")
    tag = node[0]
    if tag == "n":
        return None
    if tag == "b":
        if not isinstance(node[1], bool):
            raise ValueError("bad bool")
        return node[1]
    if tag == "i":
        return int(node[1])
    if tag == "f":
        return float(node[1])
    if tag == "c":
        return complex(float(node[1]), float(node[2]))
    if tag == "s":
        if not isinstance(node[1], str):
            raise ValueError("bad str")
        return node[1]
    if tag == "y":
        return bytes.fromhex(node[1])
    if tag in ("l", "t", "S", "F"):
        items = [_decode(x, depth + 1) for x in _sequence(node[1])]
        return {"l": list, "t": tuple, "S": set, "F": frozenset}[tag](items)
    if tag == "d":
        return {_decode(pair[0], depth + 1): _decode(pair[1], depth + 1) for pair in _pairs(node[1])}
    if tag == "?":
        return assertions.Unencodable(str(node[1]))
    raise ValueError("unknown tag")


def _sequence(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError("not a list")
    return value


def _pairs(value: Any) -> list[list[Any]]:
    if not isinstance(value, list) or any(not isinstance(p, list) or len(p) != 2 for p in value):
        raise ValueError("not pairs")
    return value


# ---- Docker -------------------------------------------------------------------------------------------------------


def docker_available(docker: str = "docker") -> bool:
    """True when `docker info` answers: the daemon is running."""
    try:
        done = subprocess.run([docker, "info"], capture_output=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def image_present(image: str = SANDBOX_IMAGE, docker: str = "docker") -> bool:
    """True when the pinned image is already on this machine (the sandbox never pulls)."""
    try:
        done = subprocess.run([docker, "image", "inspect", image], capture_output=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def docker_command(
    payload: Path, name: str, limits: SandboxLimits, image: str = SANDBOX_IMAGE, docker: str = "docker"
) -> list[str]:
    cpu = int(limits.cpu_s)
    return [
        docker, "run", "--rm", "--pull", "never",
        "--name", name, "--label", LABEL,
        "--network", "none",
        "--read-only",
        "--tmpfs", f"/work:rw,noexec,nosuid,size={limits.tmpfs_mb}m,uid=65534,gid=65534,mode=1777",
        "--workdir", "/work",
        "--memory", f"{limits.memory_mb}m", "--memory-swap", f"{limits.memory_mb}m",
        "--pids-limit", str(limits.pids),
        "--cpus", f"{limits.cpus:g}",
        "--ulimit", f"cpu={cpu}:{cpu}",
        "--ulimit", "fsize=1048576:1048576",
        "--ulimit", "nofile=64:64",
        "--ulimit", "core=0:0",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", CONTAINER_USER,
        "--log-driver", "none",
        "-v", f"{payload}:/task/payload.py:ro",
        image, "python", "-I", "-B", "/task/payload.py",
    ]  # fmt: skip


def _kill(docker: str, name: str) -> None:
    for args in (["kill", name], ["rm", "-f", name]):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run([docker, *args], capture_output=True, timeout=30, check=False)


def run_container(
    payload_text: str, limits: SandboxLimits, *, image: str = SANDBOX_IMAGE, docker: str = "docker"
) -> RawRun:
    """Run `payload_text` in a fresh container; return what it printed. `SandboxUnavailable` if Docker fails."""
    name = f"soup-sbx-{secrets.token_hex(8)}"
    with tempfile.TemporaryDirectory(prefix="soup-sbx-") as tmp:
        folder = Path(tmp).resolve()
        folder.chmod(0o755)
        payload = folder / "payload.py"
        payload.write_text(payload_text, encoding="utf-8")
        payload.chmod(0o444)
        start = time.monotonic()
        proc = subprocess.Popen(
            docker_command(payload, name, limits, image, docker),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        chunks: list[bytes] = []
        state = {"size": 0, "overflow": False}

        def drain() -> None:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    return
                if state["overflow"]:
                    continue
                chunks.append(chunk)
                state["size"] += len(chunk)
                if state["size"] > limits.output_bytes:
                    state["overflow"] = True
                    _kill(docker, name)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        timed_out = False
        try:
            proc.wait(timeout=limits.wall_clock_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if timed_out or proc.poll() is None or state["overflow"]:
                _kill(docker, name)
                proc.kill()
                proc.wait()
            reader.join(timeout=30)
        elapsed = time.monotonic() - start
    output = b"".join(chunks)
    if state["overflow"]:
        return RawRun("output_limit", proc.returncode, output, elapsed)
    if timed_out:
        return RawRun("timeout", proc.returncode, output, elapsed)
    if proc.returncode in _DOCKER_FAILED:
        raise SandboxUnavailable(
            f"docker run failed with exit code {proc.returncode}: {output[-400:].decode('utf-8', 'replace').strip()}. "
            f"Is the daemon running and is {image} on this machine (the sandbox never pulls)?"
        )
    if proc.returncode in _KILLED:
        return RawRun("killed", proc.returncode, output, elapsed)
    return RawRun("exited", proc.returncode, output, elapsed)


Runner = Callable[[str, SandboxLimits], RawRun]


def container_runner(*, image: str = SANDBOX_IMAGE, docker: str = "docker") -> Runner:
    def runner(payload_text: str, limits: SandboxLimits) -> RawRun:
        return run_container(payload_text, limits, image=image, docker=docker)

    return runner


# ---- the verdict --------------------------------------------------------------------------------------------------


def _parse_lines(stdout: bytes, nonce: str) -> list[list[Any]]:
    prefix = nonce + "\t"
    parsed: list[list[Any]] = []
    for line in stdout.decode("utf-8", "replace").split("\n"):
        if not line.startswith(prefix):
            continue
        try:
            fields = json.loads(line[len(prefix) :])
        except json.JSONDecodeError:
            parsed.append(["garbled"])
            continue
        parsed.append(fields if isinstance(fields, list) and fields else ["garbled"])
    return parsed


def evaluate(
    code: str,
    setup: str,
    tests: Sequence[str],
    *,
    limits: SandboxLimits | None = None,
    runner: Runner | None = None,
    nonce: str | None = None,
) -> CodeVerdict:
    """Does `code` pass the item's own assertions? They are split first (`UnsupportedAssertion` stops here)."""
    limits = SandboxLimits() if limits is None else limits
    runner = container_runner() if runner is None else runner
    nonce = secrets.token_hex(16) if nonce is None else nonce
    checks = assertions.parse_tests(tests)
    result = runner(build_payload(code, setup, checks, nonce), limits)
    size = len(result.stdout)
    if result.status in ("timeout", "output_limit", "killed"):
        return CodeVerdict(False, result.status, f"exit code {result.exit_code}", size, result.elapsed_s)
    lines = _parse_lines(result.stdout, nonce)
    for fields in lines:
        if fields[0] == "exec_error":
            return CodeVerdict(False, "exec_error", str(fields[1:2]), size, result.elapsed_s)
    values: dict[int, Any] = {}
    errors: dict[int, str] = {}
    done = False
    for fields in lines:
        kind = fields[0]
        if kind == "done":
            done = True
        elif kind in ("value", "error") and len(fields) >= 3 and isinstance(fields[1], int):
            index = fields[1]
            if index in values or index in errors:
                return CodeVerdict(False, "failed", f"test {index + 1}: duplicate result", size, result.elapsed_s)
            if kind == "value":
                values[index] = decode_value(fields[2])
            else:
                errors[index] = str(fields[2])
        else:
            return CodeVerdict(False, "failed", "unreadable result line", size, result.elapsed_s)
    if not done:
        return CodeVerdict(False, "no_result", "the container ended without its closing line", size, result.elapsed_s)
    for index, check in enumerate(checks):
        if index in errors:
            return CodeVerdict(False, "failed", f"test {index + 1} raised {errors[index]}", size, result.elapsed_s)
        if index not in values:
            return CodeVerdict(False, "failed", f"test {index + 1} has no result", size, result.elapsed_s)
        if not assertions.holds(check, values[index]):
            return CodeVerdict(False, "failed", f"test {index + 1} is not satisfied", size, result.elapsed_s)
    return CodeVerdict(True, "passed", "", size, result.elapsed_s)
