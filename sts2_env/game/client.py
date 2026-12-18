"""Line-oriented JSON client for the sts2-cli headless game (Sts2Headless.dll).

sts2-cli (MIT, https://github.com/wuhao21/sts2-cli) runs the real game code
without a screen.  It is an external dependency located by ``$STS2_CLI_DIR``;
none of its code is copied here.

One engine process serves one run: a second ``start_run`` in the same
process fails with "State is already set", so the env restarts the process
on every reset.  Reads go through a thread and a queue (no fcntl / select on
pipes) so this works on Windows.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import time
import subprocess
import threading
import weakref
from pathlib import Path


class GameEngineError(RuntimeError):
    """The engine process died, timed out, or reported an unrecoverable error."""


def find_cli_dir(cli_dir: str | os.PathLike | None = None) -> Path:
    raw = cli_dir or os.environ.get("STS2_CLI_DIR")
    if not raw:
        raise RuntimeError(
            "STS2_CLI_DIR is not set. Point it at a built sts2-cli checkout "
            "(see docs/GAME_BACKEND.md)."
        )
    path = Path(raw)
    if not path.is_dir():
        raise RuntimeError(f"STS2_CLI_DIR={raw!r} is not a directory")
    return path


def find_dll(cli_dir: Path) -> Path:
    dlls = sorted(cli_dir.glob("src/Sts2Headless/bin/*/*/Sts2Headless.dll"))
    if not dlls:
        raise RuntimeError(
            f"No Sts2Headless.dll under {cli_dir}/src/Sts2Headless/bin; "
            "run sts2-cli's setup.sh first (see docs/GAME_BACKEND.md)."
        )
    return dlls[0]


def _pump(stream, sink: queue.Queue) -> None:
    for line in stream:
        sink.put(line)
    sink.put(None)


class GameClient:
    """Start ``dotnet Sts2Headless.dll`` and exchange one JSON object per line."""

    def __init__(self, cli_dir: str | os.PathLike | None = None, timeout: float = 30.0):
        self.cli_dir = find_cli_dir(cli_dir)
        self.dll = find_dll(self.cli_dir)
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue | None = None
        self._finalizer = None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def start(self) -> dict:
        self.close()
        # The game runs on .NET 9 (its runtimeconfig pins 9.0.7). On a newer runtime the
        # bundled Harmony cannot patch, and the engine plays differently from the game.
        # STS2_DOTNET points at a .NET 9 dotnet.exe when the default one has no 9.x.
        self._proc = subprocess.Popen(
            [os.environ.get("STS2_DOTNET", "dotnet"), str(self.dll)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # STS2_ENGINE_LOG=path keeps the engine's diagnostics (debugging only)
            stderr=open(os.environ["STS2_ENGINE_LOG"], "a", encoding="utf-8") if os.environ.get("STS2_ENGINE_LOG") else subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(self.cli_dir),
        )
        self._finalizer = weakref.finalize(self, self._proc.kill)
        self._lines = queue.Queue()
        threading.Thread(target=_pump, args=(self._proc.stdout, self._lines), daemon=True).start()
        ready = self._read(max(self.timeout, 30.0))  # a start takes 1.2 s alone, several when 40 start together
        if ready.get("type") != "ready":
            self.close()
            raise GameEngineError(f"unexpected first message from engine: {ready}")
        return ready

    def request(self, cmd: dict) -> dict:
        if not self.alive:
            raise GameEngineError("engine process is not running")
        try:
            self._proc.stdin.write(json.dumps(cmd) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise GameEngineError(f"engine pipe closed: {exc}") from exc
        return self._read()

    def _read(self, timeout: float | None = None) -> dict:
        timeout = timeout or self.timeout
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self._dump_stacks()
                self.close(kill=True)  # it does not answer: it would not answer "quit" either (5 s more)
                raise GameEngineError(f"no engine response within {timeout:.0f}s") from None
            if line is None:
                self.close()
                raise GameEngineError("engine process exited")
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue  # engine log line that happens to start with "{"

    def _dump_stacks(self) -> None:
        """STS2_HANG_STACKS=<file>: before an engine that does not answer is killed, append where its
        threads are (Microsoft's dotnet-stack, if installed: dotnet tool install -g dotnet-stack)."""
        path = os.environ.get("STS2_HANG_STACKS")
        tool = shutil.which("dotnet-stack") or os.path.expanduser("~/.dotnet/tools/dotnet-stack.exe")
        if not path or self._proc is None or not os.path.exists(tool):
            return
        try:
            out = subprocess.run([tool, "report", "-p", str(self._proc.pid)], capture_output=True, text=True,
                                 timeout=30, encoding="utf-8", errors="replace").stdout
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} engine pid {self._proc.pid}{chr(10)}{out}{chr(10)}")
        except (OSError, subprocess.SubprocessError):
            pass

    def close(self, kill: bool = False) -> None:
        proc, self._proc = self._proc, None
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        if proc is None:
            return
        try:
            if kill:
                raise OSError("not asked to quit")
            if proc.poll() is None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=5)
        finally:
            try:
                proc.stdin.close()  # stdout is left to the reader thread, which ends at EOF
            except OSError:
                pass
