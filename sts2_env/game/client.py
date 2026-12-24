"""Line-oriented JSON client for the sts2-cli headless game (Sts2Headless.dll).

sts2-cli (MIT, https://github.com/wuhao21/sts2-cli) runs the real game code
without a screen.  It is an external dependency located by ``$STS2_CLI_DIR``;
none of its code is copied here.

One engine process serves one run: a second ``start_run`` in the same
process fails with "State is already set", so the env restarts the process
on every reset.  Windows has no timeout for reading a pipe: the thread that
asks reads the answer itself, and a watchdog thread ends an engine that takes
too long, which ends the read.
"""

from __future__ import annotations

import json
import os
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


_waiting: dict[GameClient, float] = {}  # clients that wait for an answer -> when to give up (time.monotonic())
_watchdog: threading.Thread | None = None


def _watch() -> None:
    while True:
        time.sleep(0.5)
        for client, end in list(_waiting.items()):
            if time.monotonic() > end and _waiting.pop(client, None) is not None:
                client._give_up()


class GameClient:
    """Start ``dotnet Sts2Headless.dll`` and exchange one JSON object per line."""

    def __init__(self, cli_dir: str | os.PathLike | None = None, timeout: float = 30.0):
        self.cli_dir = find_cli_dir(cli_dir)
        self.dll = find_dll(self.cli_dir)
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._gave_up = False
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
            bufsize=1 << 16,  # an answer (~19 KB) in one read
            cwd=str(self.cli_dir),
            env={**os.environ, "STS2_DELTA": "1"},  # see _fill
        )
        self._kept = {}
        self._finalizer = weakref.finalize(self, self._proc.kill)
        self._gave_up = False
        global _watchdog
        if _watchdog is None:
            _watchdog = threading.Thread(target=_watch, daemon=True)
            _watchdog.start()
        ready = self._read(max(self.timeout, 30.0))  # a start takes 1.2 s alone, several when 40 start together
        if ready.get("type") != "ready":
            self.close()
            raise GameEngineError(f"unexpected first message from engine: {ready}")
        return ready

    def request(self, cmd: dict) -> dict:
        if not self.alive:
            raise GameEngineError("engine process is not running")
        try:
            self._proc.stdin.write(json.dumps(cmd).encode() + b"\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise GameEngineError(f"engine pipe closed: {exc}") from exc
        return self._read()

    def _read(self, timeout: float | None = None) -> dict:
        timeout = timeout or self.timeout
        while True:
            _waiting[self] = time.monotonic() + timeout
            line = self._proc.stdout.readline()
            _waiting.pop(self, None)
            if not line:
                self.close(kill=True)
                raise GameEngineError(f"no engine response within {timeout:.0f}s" if self._gave_up else "engine process exited")
            if line.startswith(b"{"):
                try:
                    ans = json.loads(line.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue  # engine log line that happens to start with "{"
                self._fill(ans, ("draw_pile", "discard_pile", "exhaust_pile", "draw_order", "known_top"))
                self._fill(ans.get("player") or {}, ("deck", "relics"))
                if "blob" in ans:  # a fight's numbers for the network come behind the line (entities.from_engine)
                    ans["tokens"] = blob = bytearray(ans["blob"])
                    if self._proc.stdout.readinto(blob) < len(blob):
                        self.close(kill=True)
                        raise GameEngineError("engine process exited")
                return ans

    def _fill(self, d: dict, names: tuple) -> None:
        """STS2_DELTA: the engine sends 0 for a list that is the same as in its last answer that had it (the deck alone
        is 60% of an answer). An engine that does not know the setting sends the lists."""
        for k in names:
            v = d.get(k)
            if v is not None:
                if v == 0:
                    d[k] = self._kept[k]
                else:
                    self._kept[k] = v

    def _give_up(self) -> None:
        """The watchdog's: end the engine, so that the read of its answer ends."""
        self._gave_up = True
        self._dump_stacks()
        if self._proc is not None:
            self._proc.kill()

    def _dump_stacks(self) -> None:
        """STS2_HANG_STACKS=<file>: before an engine that does not answer is killed, append where its
        threads are (Microsoft's dotnet-stack, if installed: dotnet tool install -g dotnet-stack)."""
        path = os.environ.get("STS2_HANG_STACKS")
        tool = shutil.which("dotnet-stack") or os.path.expanduser("~/.dotnet/tools/dotnet-stack.exe")
        proc = self._proc  # another thread may close the client meanwhile
        if not path or proc is None or not os.path.exists(tool):
            return
        try:
            out = subprocess.run([tool, "report", "-p", str(proc.pid)], capture_output=True, text=True,
                                 timeout=30, encoding="utf-8", errors="replace").stdout
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} engine pid {proc.pid}{chr(10)}{out}{chr(10)}")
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
                proc.stdin.write(b'{"cmd": "quit"}\n')
                proc.stdin.flush()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=5)
        finally:
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
