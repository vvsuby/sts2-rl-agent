#!/bin/bash
# One training run in segments: train to each step target, evaluate, go on. Runs detached for days:
#
#   scripts/train_segments.sh long13 l13 "5e6 20e6 40e6" <train_entity.py ppo arguments without --out/--steps>
#
# Per segment: scripts/keep_running.ps1 (relaunches the trainer after a crash or the RAM guard) until
# "DONE: --steps reached", then the newest numbered checkpoint plays dev 300 at Ascension 10 and at
# Ascension 0 (scripts/eval_rules.py with no rule: floors, wins, and each run's deck size, upgrades and
# relics), compared run by run with $BASELINE and $BASELINE_A0; then $FIGHT_BASE plays the same Ascension 10
# runs with the new checkpoint in the fights only, which sets its fights apart from its other choices (one
# checkpoint alone, to the terminal:
# EVAL_ONLY=runs/long13/ppo_123.pt scripts/train_segments.sh long13 l13 ""). Writes runs/<run>/segments.log and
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
FIGHT_BASE=${FIGHT_BASE:-runs/long12/ppo_29492637.pt}  # the checkpoint $BASELINE is of
build() {  # mean deck size, upgraded cards and relics at the end of the runs of an eval_rules.py file
  $PY -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; n=len(r); print('  at the end of a run: deck %.1f cards, %.1f upgraded, %.1f relics' % tuple(sum(x[k] or 0 for x in r)/n for k in ('deck','upgraded','relics')))" $1
}
out=runs/$run
mkdir -p $out
EVAL_RUNS=${EVAL_RUNS:-300} EVAL_TIMEOUT=${EVAL_TIMEOUT:-5400}
sweep() {  # sweep <since>: what a cut-short evaluation leaves behind. Its workers play on without their parent,
  # each with an engine: end the workers started since <since> whose parent is gone, then the engines whose
  # parent is gone. A trainer's workers and engines have a living parent and are left alone.
  powershell -c "\$t = [datetime]'$1'; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'multiprocessing-fork' -and \$_.CreationDate -ge \$t -and -not (Get-Process -Id \$_.ParentProcessId -ErrorAction SilentlyContinue) } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }; Start-Sleep 2; Get-CimInstance Win32_Process -Filter \"Name='dotnet.exe'\" | Where-Object { \$_.CommandLine -match 'Sts2Headless' -and -not (Get-Process -Id \$_.ParentProcessId -ErrorAction SilentlyContinue) } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" > /dev/null 2>&1
}
ev() {  # ev <checkpoint> <result.json> <ascension> <baseline.json> [<checkpoint for the fights>]: dev runs with
  # no rule, compared run by run
  # 6 workers: each imports torch, ~1.6 GB of commit on Windows, and beside what else runs on this PC 10 of
  # them come close to its commit limit (12-18). An evaluation that hangs or dies is cut after 90 minutes and
  # tried once more, so it cannot hold the next segment up.
  local line try since
  for try in 1 2; do
    since=$(date '+%Y-%m-%dT%H:%M:%S')
    # to a file, not a pipe: workers left behind would hold a pipe open and this line would wait for them
    timeout $EVAL_TIMEOUT $PY scripts/eval_rules.py $1 $EVAL_RUNS ${EVAL_WORKERS:-6} $2 none $3 $5 > $out/eval.log 2>&1
    line=$(tail -1 $out/eval.log)
    echo "$line" | cut -c1-400
    case "$line" in rules*) $PY scripts/paired.py $4 $2; build $2; return 0;; esac
    sweep $since
    echo "  the evaluation gave no result (try $try of 2)"
  done
  return 1
}
if [ -n "$EVAL_ONLY" ]; then  # EVAL_ONLY=<checkpoint>: evaluate it as a segment would, to the terminal, and leave
  name=${tag}_$(basename $EVAL_ONLY .pt)
  ev $EVAL_ONLY results/eval/${name}_dev$EVAL_RUNS.json 10 $BASELINE
  ev $EVAL_ONLY results/eval/${name}_a0_dev$EVAL_RUNS.json 0 $BASELINE_A0
  [ -f "$FIGHT_BASE" ] && ev $FIGHT_BASE results/eval/${name}_fights_dev$EVAL_RUNS.json 10 $BASELINE $EVAL_ONLY
  exit
fi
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
  if [ -n "$AVG" ]; then  # AVG=10: the mean of the last 10 numbered checkpoints plays instead (scripts/avg_ckpt.py)
    avg=$out/avg${AVG}_$(basename $ck .pt | sed 's/^ppo_//').pt
    $PY scripts/avg_ckpt.py $avg $(ls -t $out/ppo_*.pt | head -$AVG | tac)
    ck=$avg; name=${tag}_$(basename $avg .pt)
  fi
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k trained; evaluating $ck"
  grep "^update=" $out/stdout.log | tail -1 | grep -o "update=[0-9]*\|steps=[0-9]*\|sps=[0-9.]*\|asc_[a-z_]*=[0-9.A-Za-z]*\|\bp_[a-z]*=[0-9.e-]*\|bias_[a-z]*=[0-9.e-]*\|boss2_win=[0-9.e-]*\|approx_kl=[0-9.e-]*\| lr=[0-9.e-]*\| win=[0-9.]*\| floor=[0-9.]*" | tr '\n' ' '; echo
  ev $ck results/eval/${name}_dev$EVAL_RUNS.json 10 $BASELINE
  [ -z "$SKIP_A0" ] && ev $ck results/eval/${name}_a0_dev$EVAL_RUNS.json 0 $BASELINE_A0
  [ -f "$FIGHT_BASE" ] && ev $FIGHT_BASE results/eval/${name}_fights_dev$EVAL_RUNS.json 10 $BASELINE $ck
  echo "$name" > $out/seg_$T.done
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k done"
done
echo "=== $(date '+%m-%d %H:%M:%S') chain end"
