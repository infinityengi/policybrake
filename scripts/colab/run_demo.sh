#!/usr/bin/env bash
# Record demo videos of a trained ACT policy on a Colab CPU machine, then always release it.
# Usage: scripts/colab/run_demo.sh SEED [EPISODES]. Costs a few hundredths of a unit; needs a 90 unit balance.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SEED=${1:?seed}; EPISODES=${2:-4}
POLICY=.local/act/seed$SEED/policy
OUT=.local/demo/seed$SEED
S=pb-demo
balance() { colab usage | sed -n 's/^Current balance: \([0-9.]*\).*/\1/p'; }
before=$(balance)
awk -v b="$before" 'BEGIN{exit !(b>90)}' || { echo "balance $before is at or below 90" >&2; exit 1; }
retry() { for i in 1 2 3 4 5; do "$@" && return 0; sleep 5; done; return 1; }

mkdir -p "$OUT/up"
rm -f "$OUT"/up/part-*
split -b 8M -d -a 3 "$POLICY/model.safetensors" "$OUT/up/part-"
sum=$(sha256sum "$POLICY/model.safetensors" | cut -c1-64)

trap 'colab stop -s "$S" >/dev/null 2>&1 || true' EXIT
echo "$(date +%T) balance $before, asking for a CPU machine"
colab new -s "$S"
# the contents API does not create folders
echo 'import os; [os.makedirs(d, exist_ok=True) for d in ("/content/demo/policy", "/content/demo/up")]' |
  colab exec -s "$S"
retry colab upload -s "$S" scripts/colab/act_timing.py /content/act_timing.py
retry colab upload -s "$S" scripts/colab/act_demo.py /content/act_demo.py
for f in "$POLICY"/*; do
  [ "$(basename "$f")" = model.safetensors ] || retry colab upload -s "$S" "$f" "/content/demo/policy/$(basename "$f")"
done
for f in "$OUT"/up/part-*; do retry colab upload -s "$S" "$f" "/content/demo/up/$(basename "$f")"; done
echo "$(date +%T) uploaded"
colab exec -s "$S" --timeout 0 <<PY
import hashlib, pathlib, subprocess, sys
parts = sorted(pathlib.Path("/content/demo/up").glob("part-*"))
data = b"".join(p.read_bytes() for p in parts)
assert hashlib.sha256(data).hexdigest() == "$sum", "checksum mismatch"
pathlib.Path("/content/demo/policy/model.safetensors").write_bytes(data)
r = subprocess.run([sys.executable, "/content/act_demo.py", "--episodes", "$EPISODES"], cwd="/content",
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-2500:])
PY
retry colab download -s "$S" /content/demo/demo.tar "$OUT/demo.tar"
colab stop -s "$S" >/dev/null 2>&1 || true
rm -rf "$OUT/up" "$OUT/demo"
tar -xf "$OUT/demo.tar" -C "$OUT"
echo "$(date +%T) done, balance $(balance), videos in $OUT/demo"
