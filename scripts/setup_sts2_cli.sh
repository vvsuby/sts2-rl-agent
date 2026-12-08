#!/usr/bin/env bash
# Builds the engine the entity pipeline was trained and tested on:
# sts2-cli fec723a + patches/sts2-cli-fec723a.patch, against the installed game,
# run on the .NET 9.0.7 runtime (on .NET 10 the engine starts but its Harmony
# patches fail silently).
# Needs: git, a .NET 9+ SDK on PATH (setup.sh builds with it), Python, Slay the Spire 2 via Steam.
# Usage (Git Bash, from anywhere):  scripts/setup_sts2_cli.sh [dest_dir] [game_dir]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-$repo/../sts2-cli}
rt=${STS2_DOTNET_DIR:-$repo/../.dotnet9}
patch=$repo/patches/sts2-cli-fec723a.patch

[ -d "$dest/.git" ] || git clone https://github.com/wuhao21/sts2-cli.git "$dest"
git -C "$dest" checkout -q fec723a
if ! git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$dest" apply "$patch"
fi

# setup.sh calls python3, which on Windows is often the Microsoft Store stub.
python3() { "${PYTHON:-python}" "$@"; }
export -f python3
# Its Mono.Cecil IL patcher targets net9.0; let it run on a newer runtime.
(cd "$dest" && DOTNET_ROLL_FORWARD=Major ./setup.sh ${2:+"$2"})

if [ ! -e "$rt/dotnet.exe" ] && [ ! -e "$rt/dotnet" ]; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
      powershell -NoProfile -ExecutionPolicy Bypass -Command \
        "& ([scriptblock]::Create((irm https://dot.net/v1/dotnet-install.ps1))) -Runtime dotnet -Version 9.0.7 -InstallDir '$(cygpath -w "$rt")'" ;;
    *) curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --runtime dotnet --version 9.0.7 --install-dir "$rt" ;;
  esac
fi

exe=$rt/dotnet; [ -e "$exe.exe" ] && exe=$exe.exe
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
echo
echo "Set these before training or testing:"
echo "  STS2_CLI_DIR=$(native "$(cd "$dest" && pwd)")"
echo "  STS2_DOTNET=$(native "$exe")"
echo "  PYTHONUTF8=1"
