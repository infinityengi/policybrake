#!/usr/bin/env bash
# Score trained ACT policies with the held-transfer rule on one Colab machine, then always release it.
# Usage: scripts/colab/run_held.sh [--cpu] [SEEDS...] (default seeds 0 1 2, on an L4).
# The job runs detached on the VM; this script only uploads, polls and downloads, and retries through
# network failures (VPN changes, Wi-Fi drops). Hard cap: MAX_HOURS of VM time (default 1.6).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPU=(--gpu "${GPU_TYPE:-L4}"); DEVICE=cuda; JOBARGS=()
if [ "${1:-}" = --cpu ]; then shift; GPU=(); DEVICE=cpu; JOBARGS=(--episodes 2 --batch 2 --wait-s 1500); fi
[ -n "${BATCH:-}" ] && JOBARGS+=(--batch "$BATCH")  # T4 VMs have ~13 GB RAM: 25 simulators get OOM-killed
SEEDS=("${@:-0 1 2}"); read -r -a SEEDS <<<"${SEEDS[*]}"
MAX_HOURS=${MAX_HOURS:-1.6}
S=pb-held
OUT=.local/held; mkdir -p "$OUT"
say() { echo "$(date +%T) $*"; }
retry() { for i in $(seq 1 "${TRIES:-12}"); do "$@" && return 0; sleep "${RETRY_S:-10}"; done; return 1; }
balance() { colab usage 2>/dev/null | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p'; }

before=$(retry balance)
awk -v b="$before" 'BEGIN{exit !(b>90)}' || { echo "balance '$before' is at or below 90" >&2; exit 1; }
say "balance $before, seeds ${SEEDS[*]}, device $DEVICE, cap ${MAX_HOURS} h"

for try in $(seq 1 36); do  # a free machine: up to 3 hours of waiting
  if colab new -s "$S" "${GPU[@]}" >"$OUT/new.log" 2>&1; then break; fi
  say "try $try: no machine ($(tail -c 120 "$OUT/new.log" | tr '\n' ' '))"; sleep "${NEW_RETRY_S:-300}"
done
colab sessions 2>/dev/null | grep -q "\[$S\]" || { echo "no machine" >&2; exit 1; }
trap 'colab stop -s "$S" >/dev/null 2>&1 || true' EXIT
start=$(date +%s)
say "machine ready"

mk="import os; [os.makedirs(f'/content/held/policy{s}/up', exist_ok=True) for s in (${SEEDS[*]/%/,})]"
echo "$mk" | retry colab exec -s "$S" >/dev/null
retry colab upload -s "$S" scripts/colab/act_timing.py /content/act_timing.py
retry colab upload -s "$S" scripts/colab/held_eval.py /content/held_eval.py
retry colab exec -s "$S" >/dev/null <<PY
import subprocess, sys
subprocess.Popen([sys.executable, "/content/held_eval.py", "--device", "$DEVICE", "--seeds", *"${SEEDS[*]}".split(),
                  *"${JOBARGS[*]}".split()], cwd="/content", start_new_session=True,
                 stdout=open("/content/held/job.log", "w"), stderr=subprocess.STDOUT)
PY
say "job started"

# colab exec exits 0 even when the Python code raises, so each step prints a marker that is checked here.
vmpy() { local out; out=$(colab exec -s "$S" 2>&1 <<<"$1") || return 1; echo "$out"; }

upload_policy() {  # SEED: upload in 8 MB parts, re-send missing or short parts, reassemble with a checksum
  local seed=$1 pol=.local/act/seed$1/policy up=$OUT/up$1 sum want have f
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
  vmpy "import hashlib, pathlib, shutil
d = pathlib.Path('/content/held/policy$seed')
data = b''.join(p.read_bytes() for p in sorted((d / 'up').glob('part-*')))
if hashlib.sha256(data).hexdigest() == '$sum':
    (d / 'model.safetensors').write_bytes(data)
    shutil.rmtree(d / 'up')
    (d / 'READY').touch()
    print('READY_OK')
else:
    print('CHECKSUM_BAD')" | grep -q READY_OK || { say "policy $seed: checksum mismatch"; return 1; }
  rm -rf "$up"
}

for seed in "${SEEDS[@]}"; do
  upload_policy "$seed" || { say "upload of policy $seed failed, releasing"; exit 3; }
  say "policy $seed uploaded"
done

state=""
while :; do
  hours=$(awk -v s="$start" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n-s)/3600}')
  if colab download -s "$S" /content/held/status.json "$OUT/status.json" >/dev/null 2>&1; then
    state=$(python3 -c "import json;print(json.load(open('$OUT/status.json'))['state'])")
    colab download -s "$S" /content/held/job.log "$OUT/job.log" >/dev/null 2>&1 || true  # survives a lost machine
    for seed in $(python3 -c "import json;print(*json.load(open('$OUT/status.json'))['done'])"); do
      [ -f "results/act-held-seed$seed.json" ] || { [ "$DEVICE" = cpu ] && dest=$OUT/rehearse-seed$seed.json || dest=results/act-held-seed$seed.json
        colab download -s "$S" "/content/held/out/seed$seed.json" "$dest" >/dev/null 2>&1 && say "fetched seed $seed"; }
    done
  elif ! colab sessions 2>/dev/null | grep -q "\[$S\]" && colab usage >/dev/null 2>&1; then
    say "machine lost"; exit 2
  fi
  say "$hours h: ${state:-no contact}"
  case "$state" in done|failed) break;; esac
  awk -v h="$hours" -v m="$MAX_HOURS" 'BEGIN{exit !(h>=m)}' && { say "time cap reached"; break; }
  sleep "${POLL_S:-60}"
done
retry colab download -s "$S" /content/held/job.log "$OUT/job.log" >/dev/null || true
colab stop -s "$S" >/dev/null 2>&1 || true
say "released, balance $(retry balance), state $state"
[ "$state" = done ]
