#!/usr/bin/env bash
# The 18 final runs (docs/decisions.md 2026-12-02), split over five VMs:
#   E3  swapavg-soft / swapavg-hard, seeds 0-2          (6 runs, evaluated on val, test, ood)
#   E2  dir q = 12.5% and 37.5%, seeds 0-5             (12 runs, evaluated on test, ood)
#
#   bash experiments/final_runs/run_group.sh --group 1 --plan-only   # list my runs, no GPU
#   bash experiments/final_runs/run_group.sh --smoke                 # 20-step check of the whole pipeline
#   bash experiments/final_runs/run_group.sh --group 1               # the real thing, in tmux
#
# Safe to re-run: finished work is skipped, an interrupted run resumes from its last checkpoint
# (every 30 min), and only this group's own run folders are ever uploaded. One failed run does not
# stop the others; the script then exits 1 and the same command retries what is missing.
# Without access to the team bucket (e.g. reproducing from the release), set NO_UPLOAD=1: inputs
# must then already be in data/ and runs/e1/ (bash scripts/download_artifacts.sh), and nothing is
# uploaded or downloaded.
set -uo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/experiments/e3_training_tables"

# condition:seed, in running order (SwapAvg first)
GROUP_1="swapavg-soft:0 swapavg-hard:2 dir-q12.5:0 dir-q37.5:0"
GROUP_2="swapavg-hard:0 dir-q12.5:3 dir-q37.5:3 dir-q12.5:5"
GROUP_3="swapavg-soft:1 dir-q12.5:4 dir-q37.5:4 dir-q37.5:5"
GROUP_4="swapavg-hard:1 dir-q12.5:1 dir-q37.5:1"
GROUP_5="swapavg-soft:2 dir-q12.5:2 dir-q37.5:2"

GROUP="" PLAN=0 SMOKE=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --group) GROUP="${2:-}"; shift 2 || exit 2 ;;
    --plan-only) PLAN=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown argument: $1"; sed -n '2,12p' "$0"; exit 2 ;;
  esac
done
if [ "$SMOKE" -eq 0 ] && ! [[ "$GROUP" =~ ^[1-5]$ ]]; then echo "--group must be 1, 2, 3, 4 or 5"; exit 2; fi

run_dir() {  # condition seed
  case "$1" in dir-*) echo "runs/e2/$1__s$2" ;; *) echo "runs/e3/$1__s$2" ;; esac
}
splits() { case "$1" in dir-*) echo "test ood" ;; *) echo "val test ood" ;; esac; }
dose() { case "$1" in dir-q12.5) echo 0.125 ;; dir-q37.5) echo 0.375 ;; esac; }
evaluated() {  # condition seed
  local sp
  for sp in $(splits "$1"); do [ -f "$(run_dir "$1" "$2")/eval/$sp/metrics.json" ] || return 1; done
}

if [ "$SMOKE" -eq 0 ]; then
  var="GROUP_$GROUP"; TASKS="${!var}"
  echo "Group $GROUP, commit $(git rev-parse --short HEAD):"
  for task in $TASKS; do
    c="${task%:*}" s="${task#*:}" state="to do"
    [ -f "$(run_dir "$c" "$s")/train_config.json" ] && state="trained, not evaluated"
    evaluated "$c" "$s" && state="done"
    echo "  $(run_dir "$c" "$s")  [$(splits "$c")]  $state"
  done
  [ "$PLAN" -eq 1 ] && exit 0
fi

# --- preflight -------------------------------------------------------------------------------
if [ "$SMOKE" -eq 0 ] && [ -n "$(git status --porcelain)" ]; then
  echo "Uncommitted or untracked files: the runs must come from a clean commit"; git status --short; exit 1
fi
if [ "$SMOKE" -eq 0 ] && [ -z "${TMUX:-}" ]; then echo "Run this inside tmux (tmux new -s final)"; exit 1; fi
nvidia-smi -L || { echo "no GPU visible: run this on your L4 VM"; exit 1; }
command -v g++ > /dev/null || { echo "g++ missing (vLLM needs it): sudo apt-get update && sudo apt-get install -y build-essential"; exit 1; }
# Only the bucket name is read from .env: nothing else in it may change the training environment.
BUCKET="${POSBIAS_GCS_BUCKET:-$(sed -n 's/^POSBIAS_GCS_BUCKET=//p' .env 2>/dev/null | tr -d '"\r' | tail -1)}"
BUCKET="${BUCKET:-gs://fme-team-bucket}"
NO_UPLOAD="${NO_UPLOAD:-0}"
uv sync --all-extras --frozen || { echo "environment install failed"; exit 1; }

# The exact inputs of the existing E1-E3 runs (hashes from runs/e3/soft-t1__s0/train_config.json).
PAIRS=data/pairs_v1.parquet TEACHER=data/teacher_v1/train.parquet
TEXT="runs/e1/text__s0/train_table.parquet runs/e1/text__s1/train_table.parquet runs/e1/text__s2/train_table.parquet"
for f in $PAIRS $TEACHER $TEXT; do
  mkdir -p "$(dirname "$f")"
  [ -f "$f" ] || gcloud storage cp "$BUCKET/$f" "$f" || { echo "cannot download $BUCKET/$f"; exit 1; }
done
{
  echo "f3b08e8eb626ef06cfb7279d610d327c74925ca7314470a746a7036eef88afa9  $PAIRS"
  echo "cd04f0c84c107faadceffc00db2767a0ad488350a50fc80c5e29aa9ce1b46248  $TEACHER"
  for f in $TEXT; do echo "da4adb817f35ce0e7f86245fdeca29ba1a80acfe5c8756db554dc525f39e14d4  $f"; done
} | sha256sum --check --quiet || { echo "input files differ from the ones E1-E3 used; stop"; exit 1; }

E3=experiments/e3_train_eval E2=experiments/e2_label_corruption

if [ "$SMOKE" -eq 1 ]; then
  root="runs/final_smoke/$(date -u +%Y%m%dT%H%M%SZ)"
  set -e
  for c in swapavg-soft swapavg-hard; do
    uv run --no-sync python -u $E3/train_e3.py --condition $c --seed 0 --steps 20 --runs-root "$root/e3"
    uv run --no-sync python -u $E3/eval_e3.py --condition $c --seed 0 --runs-root "$root/e3" --limit-pairs 16 --n-boot 100
  done
  uv run --no-sync python -u $E2/train_e2.py --mode dir --q 0.125 --seed 0 --steps 20 --runs-root "$root/e2"
  uv run --no-sync python -u $E2/eval_e2.py --runs-root "$root/e2" --runs dir-q12.5__s0 --splits ood
  echo "SMOKE OK: $root (a pipeline check, not a result; never uploaded)"
  exit 0
fi

LOG="runs/_final_logs/group-$GROUP"; mkdir -p "$LOG"
status() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG/status.txt"; }
upload() {
  [ "$NO_UPLOAD" = 1 ] && return 0
  gcloud storage rsync --recursive --exclude='(^|.*/)resume/.*' "$1" "$BUCKET/$1" \
    > "$LOG.upload-$(basename "$1").log" 2>&1 || { status "UPLOAD FAILED $1 (retried on the next run)"; return 1; }
}

train_one() {  # condition seed dir
  if [ -d "$3" ] && [ ! -f "$3/resume/resume_state.pt" ]; then
    # Died before the first checkpoint: nothing to resume. Keep the remains, start clean.
    mkdir -p runs/_partial && mv "$3" "runs/_partial/$(basename "$3")-$(date -u +%Y%m%dT%H%M%SZ)" || return 1
  fi
  case "$1" in
    dir-*)
      if [ -f "$3/resume/resume_state.pt" ]; then  # drop log rows after the checkpoint (train_e3 does this itself)
        uv run --no-sync python - "$3" <<'PY' || return 1
import json, sys, torch
from pathlib import Path
run = Path(sys.argv[1]); log = run / "train_log.jsonl"
step = torch.load(run / "resume/resume_state.pt", map_location="cpu", weights_only=False)["step"]
lines = log.read_text().splitlines()[:step]
assert [json.loads(x)["step"] for x in lines] == list(range(1, step + 1)), "log has gaps"
log.write_text("".join(x + "\n" for x in lines))
PY
      fi
      uv run --no-sync python -u $E2/train_e2.py --mode dir --q "$(dose "$1")" --seed "$2" ;;
    *) uv run --no-sync python -u $E3/train_e3.py --condition "$1" --seed "$2" ;;
  esac
}
eval_one() {  # condition seed dir
  case "$1" in
    dir-*) uv run --no-sync python -u $E2/eval_e2.py --runs "$(basename "$3")" ;;
    *) uv run --no-sync python -u $E3/eval_e3.py --condition "$1" --seed "$2" --skip-existing ;;
  esac
}

status "START group $GROUP commit $(git rev-parse HEAD)"
upload "$LOG" || { echo "cannot write to $BUCKET; see $LOG.upload-*.log"; exit 1; }  # before any GPU time
failed=()
for task in $TASKS; do
  c="${task%:*}" s="${task#*:}"; d="$(run_dir "$c" "$s")"; name="$(basename "$d")"
  # A new VM continues from whatever this group already uploaded.
  if [ ! -d "$d" ] && [ "$NO_UPLOAD" != 1 ] && gcloud storage ls "$BUCKET/$d/train_config.json" > /dev/null 2>&1; then
    mkdir -p "$d" && gcloud storage rsync --recursive "$BUCKET/$d" "$d" > "$LOG/download-$name.log" 2>&1 \
      || { status "FAILED download $name"; rm -rf "$d"; failed+=("$name"); continue; }
  fi
  if [ ! -f "$d/train_config.json" ]; then
    status "train $name"
    if ! train_one "$c" "$s" "$d" 2>&1 | tee -a "$LOG/train-$name.log"; then
      status "FAILED train $name"; failed+=("$name"); continue
    fi
    upload "$d"
  fi
  if ! evaluated "$c" "$s"; then
    status "eval $name"
    if ! eval_one "$c" "$s" "$d" 2>&1 | tee -a "$LOG/eval-$name.log"; then
      status "FAILED eval $name"; failed+=("$name"); continue
    fi
  fi
  if upload "$d"; then status "DONE $name"; else failed+=("$name"); fi
done

if [ "${#failed[@]}" -gt 0 ]; then status "INCOMPLETE: ${failed[*]} - run the same command again"; upload "$LOG"; exit 1; fi
status "ALL DONE group $GROUP - stop the VM"
upload "$LOG"
