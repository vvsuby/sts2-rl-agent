# Start scripts/train_entity.py in its own hidden process, so closing the terminal (or
# an assistant's shell cleanup) does not stop a long run. Output: <out>/stdout.log, <out>/pid.txt.
#
#   powershell -File scripts/launch_detached.ps1 ppo --out runs/teacher --resume --size teacher `
#       --init data/bc_teacher_moves.pt --shaping --anchor-coef 0.1 --envs 16 --steps 6e6
#
# Stop cleanly (finishes the current update, keeps last.pt):  New-Item runs/teacher/STOP
# Engine paths default to the setup_sts2_cli.sh locations next to the repo.
$repo = Split-Path -Parent $PSScriptRoot
if (-not $env:STS2_CLI_DIR) { $env:STS2_CLI_DIR = Join-Path (Split-Path -Parent $repo) "sts2-cli" }
if (-not $env:STS2_DOTNET) { $env:STS2_DOTNET = Join-Path (Split-Path -Parent $repo) ".dotnet9\dotnet.exe" }
$env:PYTHONUTF8 = "1"
$i = [array]::IndexOf($args, "--out")
if ($i -lt 0) { throw "--out <run folder> is required" }
$out = Join-Path $repo $args[$i + 1]
New-Item -ItemType Directory -Force $out | Out-Null
$p = Start-Process -FilePath (Join-Path $repo ".venv\Scripts\python.exe") `
    -ArgumentList (@("scripts/train_entity.py") + $args) -WorkingDirectory $repo -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $out "stdout.log") -RedirectStandardError (Join-Path $out "stderr.log") -PassThru
$p.Id | Out-File -Encoding ascii (Join-Path $out "pid.txt")
"started PID $($p.Id); progress: $out\log.jsonl; stop: New-Item $out\STOP"
