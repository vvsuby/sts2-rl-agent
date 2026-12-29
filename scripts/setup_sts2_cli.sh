#!/usr/bin/env bash
# Builds the engine the entity pipeline was trained and tested on:
# sts2-cli fec723a + the patches listed below, against the installed game (v0.115.0; PATCHES="fec723a fast
# search tokens replay rules" for v0.111.1),
# run on the .NET 9.0.7 runtime (on .NET 10 the engine starts but its Harmony
# patches fail silently).
# Needs: git, a .NET 9+ SDK on PATH (setup.sh builds with it), Python, Slay the Spire 2 via Steam.
# Usage (Git Bash, from anywhere):  scripts/setup_sts2_cli.sh [dest_dir] [game_dir]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-$repo/../sts2-cli}
rt=${STS2_DOTNET_DIR:-$repo/../.dotnet9}
PATCHES=${PATCHES:-fec723a fast search tokens replay rules v115 memory order fingerprint rewards}  # one on top of the other

[ -d "$dest/.git" ] || git clone -c core.autocrlf=true https://github.com/wuhao21/sts2-cli.git "$dest"  # the patches expect CRLF
git -C "$dest" checkout -q fec723a
on() { patch -s -f -R -p1 --binary --dry-run -d "$dest" < "$repo/patches/sts2-cli-$1.patch" >/dev/null 2>&1; }
if ! on "${PATCHES##* }"; then  # the last one is not on yet
  git -C "$dest" diff --quiet 2>/dev/null || { echo "$dest was made by another version of this script. Delete that folder, or name a new one as the first argument." >&2; exit 1; }
  for p in $PATCHES; do
    if [ "$p" = fec723a ]; then git -C "$dest" apply "$repo/patches/sts2-cli-$p.patch"
    else patch -s -p1 --binary -d "$dest" < "$repo/patches/sts2-cli-$p.patch"; fi
  done
fi

# setup.sh calls python3, which on Windows is often the Microsoft Store stub.
python3() { "${PYTHON:-python}" "$@"; }
export -f python3
# Its Mono.Cecil IL patcher targets net9.0; let it run on a newer runtime.
(cd "$dest" && DOTNET_ROLL_FORWARD=Major ./setup.sh ${2:+"$2"})
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
# setup.sh builds Debug; the faster Release build takes its place (the client starts the first build it finds).
(cd "$dest" && dotnet build src/Sts2Headless/Sts2Headless.csproj -c Release -nologo -v q -p:FingerprintSource="$(native "$repo/real_game/Fingerprint.cs")" \
  && rm -r src/Sts2Headless/bin/Debug)

if [ ! -e "$rt/dotnet.exe" ] && [ ! -e "$rt/dotnet" ]; then
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
      powershell -NoProfile -ExecutionPolicy Bypass -Command \
        "& ([scriptblock]::Create((irm https://dot.net/v1/dotnet-install.ps1))) -Runtime dotnet -Version 9.0.7 -InstallDir '$(cygpath -w "$rt")'" ;;
    *) curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --runtime dotnet --version 9.0.7 --install-dir "$rt" ;;
  esac
fi

exe=$rt/dotnet; [ -e "$exe.exe" ] && exe=$exe.exe
cat > "$repo/env.sh" <<EOF
export STS2_CLI_DIR="$(native "$(cd "$dest" && pwd)")" STS2_DOTNET="$(native "$exe")" PYTHONUTF8=1
# as the results in results/ were measured: a fight without progress for 20 turns is lost; the rest is speed
export STS2_STALL=20 STS2_TOKENS=1 STS2_LEAN=1 STS2_REUSE_RUNS=500
EOF
echo
info="${2:-${STS2_GAME_DIR:-C:/Program Files (x86)/Steam/steamapps/common/Slay the Spire 2}}/release_info.json"
version=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' "$info" 2>/dev/null || true)
[ "$version" = v0.115.0 ] || echo "Note: the game is version ${version:-unknown}. The patches and the results in results/ are for v0.115.0."
echo "Done. In every new shell, before anything else:  source env.sh"
