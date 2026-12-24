#!/usr/bin/env bash
# Run act_timing.py on a fresh Colab VM, then always release the VM. Spends compute units.
# First argument "rehearse": a tiny run on a CPU machine, to catch install and simulator errors cheaply.
# POLICY=diffusion times the diffusion policy instead of ACT.
# Limits: LIMIT_MIN (75) minutes of wall time here, a limit per stage inside the script, and the VM releases
# itself 10 minutes after LIMIT_MIN even if this laptop is off.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
MIN_BALANCE=${MIN_BALANCE:-90}
GPU=(--gpu L4)
POLICY=${POLICY:-act}; LIMIT_MIN=${LIMIT_MIN:-75}
OUT=results/$POLICY-timing.json
if [ "${1:-}" = rehearse ]; then
  shift
  GPU=()
  OUT=.local/colab/rehearsal.json
  set -- --device cpu --steps 6 --log-freq 1 --batch 2 --episodes 1 --max-episode-steps 40 "$@"
fi
set -- --policy "$POLICY" --release-after-s $(((LIMIT_MIN + 10) * 60)) "$@"
TRIES=${TRIES:-24}      # 24 tries, 5 minutes apart: about 2.5 hours of waiting
RETRY_S=${RETRY_S:-300}
S=pb-timing
LOG=.local/colab/$POLICY-timing-$(date +%Y%m%d-%H%M%S).log
mkdir -p "$(dirname "$LOG")"

balance() { colab usage | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p'; }
before=$(balance)
[ -n "$before" ] || { echo "cannot read the Colab balance" >&2; exit 1; }
awk -v b="$before" -v m="$MIN_BALANCE" 'BEGIN{exit !(b>m)}' || { echo "balance $before is at or below $MIN_BALANCE" >&2; exit 1; }

trap 'colab stop -s "$S" >/dev/null 2>&1 || true' EXIT
echo "balance before: $before, log: $LOG"
for ((try = 1; try <= TRIES; try++)); do
  rc=0
  timeout "${LIMIT_MIN}m" colab run "${GPU[@]}" -s "$S" --timeout 900 scripts/colab/act_timing.py "$@" >"$LOG" 2>&1 || rc=$?
  # Retry only when no GPU was assigned. Any other failure may have spent units, so stop there.
  if [ "$rc" -eq 0 ] || ! grep -q "HTTP 503 while allocating" "$LOG"; then break; fi
  echo "$(date +%T) try $try/$TRIES: no machine free"
  if [ "$try" -lt "$TRIES" ]; then sleep "$RETRY_S"; fi
done
colab stop -s "$S" >/dev/null 2>&1 || true
after=$(balance)
echo "exit $rc, balance after: $after"
line=$(sed -n 's/^RESULT_JSON //p' "$LOG" | tail -1)
[ -n "$line" ] || { tail -25 "$LOG"; exit 1; }
printf '%s' "$line" | python3 -c '
import json, sys
r = json.load(sys.stdin)
r["units_before"], r["units_after"] = float(sys.argv[1]), float(sys.argv[2])
print(json.dumps(r, indent=2))' "$before" "$after" > .local/colab/last-result.json
cat .local/colab/last-result.json
# Keep a failed run out of the tracked results.
if [ "$rc" -eq 0 ]; then cp .local/colab/last-result.json "$OUT"; fi
exit "$rc"
