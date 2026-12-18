#!/bin/bash
# One training run in segments: train to each step target, evaluate, go on. Runs detached for days:
#
#   scripts/train_segments.sh long13 l13 "5e6 20e6 40e6" <train_entity.py ppo arguments without --out/--steps>
#
# Per segment: scripts/keep_running.ps1 (relaunches the trainer after a crash or the RAM guard) until
# "DONE: --steps reached", then the newest numbered checkpoint plays dev 300 at Ascension 10 and at
# Ascension 0 (scripts/eval_rules.py with no rule: floors, wins, and each run's deck size, upgrades and
# relics), compared run by run with $BASELINE and $BASELINE_A0. Writes runs/<run>/segments.log and
# runs/<run>/seg_<target>.done (a chain started again skips the targets that have one).
# Stop after the current segment: touch runs/<run>/STOPCHAIN; end the segment itself after its current
# update: touch runs/<run>/STOP as well.
run=$1; tag=$2; targets=$3; shift 3
cd "$(dirname "$0")/.."
root=$(cd .. && pwd)  # the engine sits beside the repository (scripts/setup_sts2_cli.sh)
export STS2_CLI_DIR=${STS2_CLI_DIR:-$root/sts2-cli} STS2_DOTNET=${STS2_DOTNET:-$root/.dotnet9/dotnet.exe} PYTHONUTF8=1
PY=.venv/Scripts/python.exe
BASELINE=${BASELINE:-results/eval/l12_ppo_29492637_dev300_forecast.json}
BASELINE_A0=${BASELINE_A0:-results/diag/20261218/a0_rule_none.json}
build() {  # mean deck size, upgraded cards and relics at the end of the runs of an eval_rules.py file
  $PY -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; n=len(r); print('  at the end of a run: deck %.1f cards, %.1f upgraded, %.1f relics' % tuple(sum(x[k] or 0 for x in r)/n for k in ('deck','upgraded','relics')))" $1
}
out=runs/$run
mkdir -p $out
exec >> $out/segments.log 2>&1
# one chain per run: two of them evaluate and relaunch at the same time (scripts/stop_run.sh ends a chain)
if [ -f $out/chain.pid ] && kill -0 "$(cat $out/chain.pid)" 2>/dev/null; then
  echo "=== $(date '+%m-%d %H:%M:%S') chain $(cat $out/chain.pid) already runs $run: not starting another"; exit 1
fi
echo $$ > $out/chain.pid
trap 'rm -f $out/chain.pid' EXIT
echo "=== $(date '+%m-%d %H:%M:%S') chain start: targets $targets; args: $*"
k=0
for T in $targets; do
  k=$((k + 1))
  [ -f $out/seg_$T.done ] && continue          # a chain started again skips what is done
  [ -f $out/STOPCHAIN ] && { echo "STOPCHAIN found before segment $k"; break; }
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k: to $T steps"
  powershell -c "Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy Bypass -File scripts/keep_running.ps1 ppo --out $out --resume $* --steps $T'"
  sleep 90                                      # the launch replaces stdout.log (and the last segment's DONE line)
  until grep -q "DONE: --steps reached" $out/stdout.log 2>/dev/null; do
    if grep -q "STOP file found" $out/stdout.log 2>/dev/null || tail -1 $out/keep.log 2>/dev/null | grep -q "giving up"; then
      echo "segment $k stopped before its target: $(tail -1 $out/keep.log 2>/dev/null | cut -c1-200)"; exit 1
    fi
    sleep 60
  done
  sleep 45                                      # the trainer and keep_running.ps1 leave
  ck=$(ls -t $out/ppo_*.pt | head -1); name=${tag}_$(basename $ck .pt)
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k trained; evaluating $ck"
  grep "^update=" $out/stdout.log | tail -1 | grep -o "update=[0-9]*\|steps=[0-9]*\|sps=[0-9.]*\|asc_[a-z_]*=[0-9.A-Za-z]*\|p_[a-z]*=[0-9.e-]*\|bias_[a-z]*=[0-9.e-]*\|approx_kl=[0-9.e-]*\| lr=[0-9.e-]*\| win=[0-9.]*\| floor=[0-9.]*" | tr '\n' ' '; echo
  # 10 workers: each imports torch, ~1.6 GB of commit on Windows, and 16 of them come close to the commit
  # limit of this PC. timeout: an evaluation that hangs must not hold the next segment up.
  timeout 2400 $PY scripts/eval_rules.py $ck 300 10 results/eval/${name}_dev300.json none 10 2>&1 | tail -1
  $PY scripts/paired.py $BASELINE results/eval/${name}_dev300.json
  build results/eval/${name}_dev300.json
  timeout 2400 $PY scripts/eval_rules.py $ck 300 10 results/eval/${name}_a0_dev300.json none 0 2>&1 | tail -1
  $PY scripts/paired.py $BASELINE_A0 results/eval/${name}_a0_dev300.json
  build results/eval/${name}_a0_dev300.json
  # engines of an evaluation that was cut short (only this project's: other dotnet processes are not ours)
  powershell -c "Get-CimInstance Win32_Process -Filter \"Name='dotnet.exe'\" | Where-Object { \$_.CommandLine -match 'Sts2Headless' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" > /dev/null 2>&1
  echo "$name" > $out/seg_$T.done
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k done"
done
echo "=== $(date '+%m-%d %H:%M:%S') chain end"
