#!/bin/bash
# One training run in segments: train to each step target, evaluate, go on. Runs detached for days:
#
#   scripts/train_segments.sh long13 l13 "5e6 20e6 40e6" <train_entity.py ppo arguments without --out/--steps>
#
# Per segment: scripts/keep_running.ps1 (relaunches the trainer after a crash or the RAM guard) until
# "DONE: --steps reached", then the newest numbered checkpoint plays dev 300 at Ascension 10 and dev 100
# at Ascension 0, compared run by run with $BASELINE. Writes runs/<run>/segments.log and
# runs/<run>/seg_<target>.done (a chain started again skips the targets that have one).
# Stop after the current segment: touch runs/<run>/STOPCHAIN; end the segment itself after its current
# update: touch runs/<run>/STOP as well.
run=$1; tag=$2; targets=$3; shift 3
cd "$(dirname "$0")/.."
root=$(cd .. && pwd)  # the engine sits beside the repository (scripts/setup_sts2_cli.sh)
export STS2_CLI_DIR=${STS2_CLI_DIR:-$root/sts2-cli} STS2_DOTNET=${STS2_DOTNET:-$root/.dotnet9/dotnet.exe} PYTHONUTF8=1
PY=.venv/Scripts/python.exe
BASELINE=${BASELINE:-results/eval/l12_ppo_29492637_dev300_forecast.json}
out=runs/$run
mkdir -p $out
exec >> $out/segments.log 2>&1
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
  $PY scripts/train_entity.py eval --ckpt $ck --episodes 300 --pool dev --workers 10 --reuse-engine --out results/eval/${name}_dev300_forecast.json 2>&1 | tail -2
  $PY scripts/paired.py $BASELINE results/eval/${name}_dev300_forecast.json
  $PY scripts/train_entity.py eval --ckpt $ck --episodes 100 --pool dev --workers 10 --reuse-engine --ascension 0 --out results/eval/${name}_a0_dev100.json 2>&1 | tail -2
  echo "$name" > $out/seg_$T.done
  echo "--- $(date '+%m-%d %H:%M:%S') segment $k done"
done
echo "=== $(date '+%m-%d %H:%M:%S') chain end"
