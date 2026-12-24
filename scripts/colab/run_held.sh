#!/usr/bin/env bash
# Score trained ACT policies with the held-transfer rule on one Colab machine, then always release it.
# Usage: scripts/colab/run_held.sh [--cpu] [SEEDS...] (default seeds 0 1 2, on an L4).
# The job runs detached on the VM; this script only uploads, polls and downloads, and retries through
# network failures (VPN changes, Wi-Fi drops). Hard cap: MAX_HOURS of VM time (default 1.6).
# GPU_TYPES lists accelerators to try in order (default L4). A machine whose measured rate is above
# MAX_RATE units/h is released at once and that type is not tried again; the time cap then shrinks so
# rate x hours stays within BUDGET units.
# Bounded three ways, so a hung call, a dropped VPN or a dead laptop cannot leave a machine running:
# every colab call has a time limit (CALL_S); a process on the VM releases the VM itself at the cap plus
# GRACE_S (Colab's own runtime.unassign, no laptop needed); and a laptop watchdog stops it then too, or as
# soon as this script is gone.
# One notebook connection stays open while the job runs: Colab took back several GPU machines that had none
# for about 20-30 minutes (see RUNBOOK).
# Every finished batch is downloaded to .local/held/partial/; running the script again does only the rest.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
read -r -a GPUS <<<"${GPU_TYPES:-${GPU_TYPE:-L4}}"; DEVICE=cuda; EPISODES=50; BATCH=${BATCH:-10}  # T4 VMs have ~13 GB RAM: 25 simulators get OOM-killed
OUT=.local/held; PART=$OUT/partial; JOBARGS=()
if [ "${1:-}" = --cpu ]; then shift; GPUS=(cpu); DEVICE=cpu; EPISODES=2; BATCH=2; JOBARGS=(--wait-s 1500)
  PART=$OUT/partial-cpu; rm -rf "$PART"; fi
JOBARGS+=(--episodes "$EPISODES" --batch "$BATCH")
SEEDS=("${@:-0 1 2}"); read -r -a SEEDS <<<"${SEEDS[*]}"
MAX_HOURS=${MAX_HOURS:-1.6}; MAX_RATE=${MAX_RATE:-3.5}; BUDGET=${BUDGET:-3.5}
S=${SESSION:-pb-held}; COLAB_BIN=$(type -P colab)
mkdir -p "$PART"
say() { echo "$(date +%T) $*"; }
colab() { timeout -k 10 "${CALL_S:-300}" colab "$@"; }  # no call may hang (VPN drops, lost sockets)
vmpy() { local out; out=$(CALL_S=${EXEC_S:-90} colab exec -s "$S" 2>&1 <<<"$1") || return 1; echo "$out"; }
# MARKER CODE: resend the whole code until its output shows the marker (piped stdin is used up by try 1).
vmok() { local i; for i in $(seq 1 "${TRIES:-12}"); do vmpy "$2" | grep -q "$1" && return 0; sleep "${RETRY_S:-10}"; done; return 1; }
retry() { for i in $(seq 1 "${TRIES:-12}"); do "$@" && return 0; sleep "${RETRY_S:-10}"; done; return 1; }
balance() { colab usage 2>/dev/null | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p'; }

parts() { python3 scripts/colab/held_parts.py "$1" "$PART" "$2" "$EPISODES" "$BATCH" "${@:3}"; }
merge() {  # SEED: write its result file once every batch is on the laptop
  local dest=results/act-held-seed$1.json; [ "$DEVICE" = cpu ] && dest=$OUT/rehearse-seed$1.json
  parts merge "$1" "$dest"
}
todo=(); SKIP=()
for seed in "${SEEDS[@]}"; do
  if merge "$seed"; then say "seed $seed: all batches already here"; continue; fi
  todo+=("$seed"); read -r -a have <<<"$(parts list "$seed")"; SKIP+=("${have[@]}")
done
SEEDS=("${todo[@]}"); [ ${#SEEDS[@]} -eq 0 ] && exit 0
[ ${#SKIP[@]} -gt 0 ] && { say "already here: ${SKIP[*]}"; JOBARGS+=(--skip-batches "${SKIP[@]}"); }

before=$(retry balance)
awk -v b="$before" 'BEGIN{exit !(b>90)}' || { echo "balance '$before' is at or below 90" >&2; exit 1; }
say "balance $before, seeds ${SEEDS[*]}, device $DEVICE, cap ${MAX_HOURS} h"

rate_now() { colab usage 2>/dev/null | sed -n 's/^Usage rate: \([0-9.]*\).*/\1/p'; }
got=""
for try in $(seq 1 "${NEW_TRIES:-36}"); do  # a free machine: default up to about 3 hours of waiting
  for g in "${GPUS[@]}"; do
    flag=(--gpu "$g"); [ "$g" = cpu ] && flag=()
    colab new -s "$S" "${flag[@]}" >"$OUT/new.log" 2>&1 || continue
    rate=$(retry rate_now)
    if [ "$g" != cpu ] && ! awk -v r="$rate" -v m="$MAX_RATE" 'BEGIN{exit !(r>0 && r<=m)}'; then
      colab stop -s "$S" >/dev/null 2>&1 || true
      say "$g costs '${rate}' units/h, above $MAX_RATE: released, not trying $g again"
      read -r -a GPUS <<<"$(printf '%s ' "${GPUS[@]}" | sed "s/\b$g\b//")"; continue
    fi
    got=$g; break
  done
  [ -n "$got" ] && break
  [ ${#GPUS[@]} -eq 0 ] && { echo "every GPU type was above the rate cap" >&2; exit 1; }
  say "try $try: no machine among ${GPUS[*]} ($(tail -c 120 "$OUT/new.log" | tr '\n' ' '))"; sleep "${NEW_RETRY_S:-300}"
done
if [ -n "$got" ] && [ "$got" != cpu ]; then
  MAX_HOURS=$(awk -v h="$MAX_HOURS" -v b="$BUDGET" -v r="$rate" 'BEGIN{c=b/r; printf "%.2f", (c<h?c:h)}')
  say "got $got at $rate units/h, cap now $MAX_HOURS h (budget $BUDGET units)"
fi
colab sessions 2>/dev/null | grep -q "\[$S\]" || { echo "no machine" >&2; exit 1; }
start=$(date +%s)
life=$(awk -v h="$MAX_HOURS" -v g="${GRACE_S:-600}" 'BEGIN{printf "%d", h*3600+g}')
# Laptop watchdog: stops the machine at the deadline if this script hangs, or at once if it was killed
# (no EXIT trap then). It never outlives the script by more than its own stop calls.
setsid bash -c 'while kill -0 "$3" 2>/dev/null && [ "$(date +%s)" -lt "$4" ]; do sleep "$5"; done
for i in 1 2 3 4 5 6 7 8 9 10; do timeout 120 "$1" stop -s "$2" && exit; sleep 30; done' \
  watchdog "$COLAB_BIN" "$S" $$ $((start + life + 60)) "${WATCH_S:-10}" >/dev/null 2>&1 &
dog=$!
line=""
trap '[ -n "$line" ] && kill $line 2>/dev/null; colab stop -s "$S" >/dev/null 2>&1; kill -- -$dog 2>/dev/null; kill $dog 2>/dev/null' EXIT
# VM watchdog: the machine releases itself at the deadline, even with the laptop off or offline.
vmok WATCHDOG_STARTED "import subprocess, sys
code = 'import time; time.sleep($life); from google.colab import runtime; runtime.unassign()'
subprocess.Popen([sys.executable, '-c', code], start_new_session=True,
                 stdout=open('/content/watchdog.log', 'w'), stderr=subprocess.STDOUT)
print('WATCHDOG_STARTED')" || { say "could not start the VM watchdog, releasing"; exit 4; }
say "machine ready, releases itself after $life s"

vmok DIRS_OK "import os; [os.makedirs(f'/content/held/policy{s}/up', exist_ok=True) for s in (${SEEDS[*]/%/,})]
print('DIRS_OK')" || { say "could not create folders on the VM, releasing"; exit 3; }
retry colab upload -s "$S" scripts/colab/act_timing.py /content/act_timing.py
retry colab upload -s "$S" scripts/colab/held_parts.py /content/held_parts.py
retry colab upload -s "$S" scripts/colab/held_eval.py /content/held_eval.py
vmok JOB_STARTED "import os, subprocess, sys
if not os.path.exists('/content/held/job.log'):  # safe to resend: starts the job only once
    subprocess.Popen([sys.executable, '/content/held_eval.py', '--device', '$DEVICE', '--seeds', *'${SEEDS[*]}'.split(),
                      *'${JOBARGS[*]}'.split()], cwd='/content', start_new_session=True,
                     stdout=open('/content/held/job.log', 'w'), stderr=subprocess.STDOUT)
print('JOB_STARTED')" || { say "could not start the job, releasing"; exit 3; }
say "job started"

# colab exec exits 0 even when the Python code raises, so each step prints a marker that is checked here.

upload_policy() {  # SEED: upload in 8 MB parts, re-send missing or short parts, reassemble with a checksum
  local seed=$1 pol=.local/act/seed$1/policy up=$OUT/up$1 sum want have f out
  rm -rf "$up"; mkdir -p "$up"; split -b 8M -d -a 3 "$pol/model.safetensors" "$up/part-"
  sum=$(sha256sum "$pol/model.safetensors" | cut -c1-64)
  for f in "$pol"/*; do
    [ "$(basename "$f")" = model.safetensors ] && continue
    retry colab upload -s "$S" "$f" "/content/held/policy$seed/$(basename "$f")" >/dev/null || return 1
  done
  want=$(for f in "$up"/part-*; do echo "$(basename "$f") $(stat -c %s "$f")"; done)
  for round in 1 2 3 4; do
    have=$(retry vmpy "import os
d = '/content/held/policy$seed/up'
for n in sorted(os.listdir(d)): print('PART', n, os.path.getsize(os.path.join(d, n)))" | sed -n 's/^PART //p')
    missing=$(comm -23 <(sort <<<"$want") <(sort <<<"$have") | cut -d' ' -f1)
    [ -z "$missing" ] && break
    say "policy $seed: round $round, $(wc -w <<<"$missing") parts to send"
    for f in $missing; do TRIES=6 retry colab upload -s "$S" "$up/$f" "/content/held/policy$seed/up/$f" >/dev/null; done
  done
  [ -z "$missing" ] || { say "policy $seed: parts still missing after 4 rounds"; return 1; }
  # Safe to resend: a repeat after a lost answer finds READY and only confirms it.
  out=$(retry vmpy "import hashlib, pathlib, shutil
d = pathlib.Path('/content/held/policy$seed')
done = (d / 'READY').exists()
data = b'' if done else b''.join(p.read_bytes() for p in sorted((d / 'up').glob('part-*')))
if done:
    print('READY_OK')
elif hashlib.sha256(data).hexdigest() == '$sum':
    (d / 'model.safetensors').write_bytes(data)
    (d / 'READY').touch()
    shutil.rmtree(d / 'up')
    print('READY_OK')
else:
    print('CHECKSUM_BAD')")
  case "$out" in
    *READY_OK*) ;;
    *CHECKSUM_BAD*) say "policy $seed: checksum mismatch"; return 1;;
    *) say "policy $seed: no answer to the checksum step: $(tail -c 120 <<<"$out" | tr '\n' ' ')"; return 1;;
  esac
  rm -rf "$up"
}

for seed in "${SEEDS[@]}"; do
  upload_policy "$seed" || { say "upload of policy $seed failed, releasing"; exit 3; }
  say "policy $seed uploaded"
done

fetch() {  # download the finished batches listed in status.json that are not here yet
  local id name rc=0
  for id in $(python3 -c "import json;print(*json.load(open('$OUT/status.json'))['done'])"); do
    name=seed${id%:*}.b${id#*:}.json
    [ -f "$PART/$name" ] && continue
    if colab download -s "$S" "/content/held/out/$name" "$PART/$name.tmp" >/dev/null 2>&1; then
      mv "$PART/$name.tmp" "$PART/$name"; say "fetched $name"
    else rc=1; fi
  done
  return $rc
}

hold() {  # keep one cell busy so the notebook stays connected; from here on no other exec gets an answer
  timeout -k 10 $((start + life - $(date +%s))) "$COLAB_BIN" exec -s "$S" --timeout 0 >"$OUT/connection.log" 2>&1 \
    <<<"import time  # HOLD_CONNECTION
while True: print('.', end='', flush=True); time.sleep(10)" &
  line=$!
}
hold; say "holding one notebook connection"

state=""
while :; do
  kill -0 "$line" 2>/dev/null || { say "connection dropped, opening it again"; hold; }
  hours=$(awk -v s="$start" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}')
  if colab download -s "$S" /content/held/status.json "$OUT/status.json" >/dev/null 2>&1; then
    state=$(python3 -c "import json;print(json.load(open('$OUT/status.json'))['state'])")
    colab download -s "$S" /content/held/job.log "$OUT/job.log" >/dev/null 2>&1 || true  # survives a lost machine
    fetch || true
  elif ! colab sessions 2>/dev/null | grep -q "\[$S\]" && colab usage >/dev/null 2>&1; then
    say "machine lost"; exit 2
  fi
  say "$hours h: ${state:-no contact}"
  case "$state" in done|failed) break;; esac
  awk -v h="$hours" -v m="$MAX_HOURS" 'BEGIN{exit !(h>=m)}' && { say "time cap reached"; break; }
  sleep "${POLL_S:-60}"
done
[ -n "$state" ] && { TRIES=3 retry fetch || say "some finished batches could not be downloaded"; }
retry colab download -s "$S" /content/held/job.log "$OUT/job.log" >/dev/null || true
colab stop -s "$S" >/dev/null 2>&1 || true
say "released, balance $(retry balance), state $state"
rc=0
for seed in "${SEEDS[@]}"; do
  if merge "$seed"; then say "seed $seed complete"; else say "seed $seed incomplete, run again for the rest"; rc=1; fi
done
exit $rc
