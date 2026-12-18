#!/bin/bash
# Stop a run started with scripts/train_segments.sh, for good: the trainer saves and leaves after its current
# update, then the chain and the relaunch monitors of that run are ended (a monitor that outlives the stop
# starts the run again). The shell that calls this script is left alone (its command line names stop_run).
#
#   scripts/stop_run.sh long14          then start again with runs/long14/chain.sh
run=$1
cd "$(dirname "$0")/.."
out=runs/$run
touch $out/STOP
pid=$(cat $out/pid.txt 2>/dev/null)
for i in $(seq 1 90); do
  powershell -c "if (Get-Process -Id $pid -ErrorAction SilentlyContinue) { exit 1 }" && break
  sleep 2
done
powershell -c "Get-CimInstance Win32_Process -Filter \"Name='bash.exe' OR Name='powershell.exe'\" | Where-Object { \$_.CommandLine -match 'runs/$run/chain.sh|train_segments.sh $run |keep_running.ps1 ppo --out runs/$run ' -and \$_.CommandLine -notmatch 'stop_run' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
rm -f $out/STOP $out/chain.pid
echo "stopped: $(tail -1 $out/stdout.log | cut -c1-80); engines left: $(tasklist | grep -c dotnet.exe)"
