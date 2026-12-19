# Keep a detached training run going: whenever its process ends (RAM guard, crash) relaunch it with
# --resume, unless it stopped on a STOP file, reached --steps, or five relaunches in a row made no update.
#
#   Start-Process powershell -WindowStyle Hidden -ArgumentList "-ExecutionPolicy Bypass -File scripts/keep_running.ps1 ppo --out runs/long5 ..."
#
# Pass the same arguments as to launch_detached.ps1 (include --resume). Log: <out>/keep.log
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$out = $args[[array]::IndexOf($args, "--out") + 1]
$rows = { if (Test-Path "$out/log.jsonl") { (Get-Content "$out/log.jsonl" | Measure-Object -Line).Lines } else { 0 } }
$idle = 0
$before = & $rows
while ($true) {
    if (-not (Test-Path "$out/pid.txt") -or -not (Get-Process -Id ([int](Get-Content "$out/pid.txt")) -ErrorAction SilentlyContinue)) {
        $before = & $rows
        & powershell -ExecutionPolicy Bypass -File scripts/launch_detached.ps1 @args | Out-Null
        Start-Sleep 20
    }
    $id = [int](Get-Content "$out/pid.txt")
    while (Get-Process -Id $id -ErrorAction SilentlyContinue) { Start-Sleep 30 }
    $last = (Get-Content "$out/stdout.log" -Tail 2) -join " | "
    Add-Content "$out/keep.log" "$(Get-Date -Format s) pid $id ended: $last"
    # the next launch overwrites stderr.log: keep what this one died of (12-19: two crashes left no traceback)
    Copy-Item "$out/stderr.log" "$out/stderr.prev.log" -Force -ErrorAction SilentlyContinue
    if ($last -match "STOP file|DONE: --steps reached") { break }
    # The same, when another launch has replaced stdout.log before this loop looked (12-18: a monitor that
    # missed the STOP started the run again under a rebuild): the trainer leaves the stopped launch's pid
    # in STOPPED, and a run that someone else has started meanwhile is theirs to watch.
    if ((Test-Path "$out/STOPPED") -and ((Get-Content "$out/STOPPED" | Select-Object -First 1).Trim() -eq "$id")) { break }
    if (Test-Path "$out/pid.txt") {
        $now = [int](Get-Content "$out/pid.txt")
        if ($now -ne $id -and (Get-Process -Id $now -ErrorAction SilentlyContinue)) {
            Add-Content "$out/keep.log" "$(Get-Date -Format s) pid $now was started by another launch: leaving"
            break
        }
    }
    if ((& $rows) -gt $before) { $idle = 0 } else { $idle++ }
    # five: a start can fail when memory is short for a moment (Windows grows the page file only as it is asked to)
    if ($idle -ge 5) { Add-Content "$out/keep.log" "5 relaunches without an update: giving up"; break }
    Start-Sleep 120  # let memory settle
}
