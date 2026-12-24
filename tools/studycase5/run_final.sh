#!/usr/bin/env bash
# Reproduce the SC5 final gate: RDO-4 + per-asset sel-coarsen (green uses RDO-1), `weft pack`
# zstd -19, lossless unpack, quality vs source, and a FULL measured BC1/BC5/BC4 DDS chain.
# All scratch goes to $SC5_OUT (default /tmp/sc5-final). Run heavy steps through
# /home/rama/.orca/bots/poteto/skills/pc-resource-cap/run-capped.sh (add --gpu for the green training).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
W=${WEFT_BIN:-$REPO/target/release/weft}
OUT=${SC5_OUT:-/tmp/sc5-final}
CORPUS=${SC5_CORPUS:-/tmp/bench_corpus_4k}
RDO4=${RDO4_DIR:-$HOME/.cache/weft-bench/rdo4}
GREEN_WEFT=${GREEN_WEFT:-}
ASSETS=(metal_plate_02 bark_willow green_metal_rust fabric_pattern_07 cobblestone_floor_08 corrugated_iron)
declare -A MSE=(
  [metal_plate_02]=250 [bark_willow]=500 [fabric_pattern_07]=200
  [cobblestone_floor_08]=250 [corrugated_iron]=250
)
mkdir -p "$OUT/coarse" "$OUT/pack" "$OUT/rt" "$OUT/json" "$OUT/decoded"
export SC5_DECODE_DIR="$OUT/decoded"

# green_metal_rust: RDO-1 keeps base PSNR within 0.3 dB of baseline; RDO-4 does not.
if [ -n "$GREEN_WEFT" ]; then
  cp "$GREEN_WEFT" "$OUT/coarse/green_metal_rust.weft"
elif [ ! -f "$OUT/coarse/green_metal_rust.weft" ]; then
  "$W" import --material "$CORPUS/green_metal_rust/raw" \
    --out "$OUT/coarse/green_metal_rust.weft" --preset low --rdo-drop 1
fi

for a in metal_plate_02 bark_willow fabric_pattern_07 cobblestone_floor_08 corrugated_iron; do
  [ -f "$RDO4/$a.weft" ] || "$W" import --material "$CORPUS/$a/raw" \
    --out "$RDO4/$a.weft" --preset low --rdo-drop 4
  "$W" sel-coarsen "$RDO4/$a.weft" -o "$OUT/coarse/$a.weft" \
    --max-mse "${MSE[$a]}" --fit-endpoints
done

for a in "${ASSETS[@]}"; do
  "$W" pack "$OUT/coarse/$a.weft" -o "$OUT/pack/$a.weftp" --level 19 >/dev/null
  "$W" unpack "$OUT/pack/$a.weftp" -o "$OUT/rt/$a.weft" >/dev/null
  cmp "$OUT/coarse/$a.weft" "$OUT/rt/$a.weft"
  echo "roundtrip ok $a"
done

for a in "${ASSETS[@]}"; do
  python3 "$HERE/q5.py" "$a" "$OUT/coarse/$a.weft" final > "$OUT/json/quality_$a.json"
done
python3 "$HERE/btrans_exp.py" "$OUT/json/codec.json" "$OUT/coarse/"*.weft >/dev/null
SC5_TMP="$OUT/dds" python3 "$HERE/dds_chain.py" > "$OUT/json/dds_chain.log"

python3 - "$OUT" "$REPO" "${ASSETS[@]}" <<'PY'
import json, os, sys
out, repo, assets = sys.argv[1], sys.argv[2], sys.argv[3:]
base = json.load(open(os.path.join(repo, "docs/perf/ktx2-bc7-vs-weft.json")))
codec = {os.path.basename(x["file"])[:-5]: x for x in json.load(open(os.path.join(out, "json/codec.json")))}
dds = json.load(open(os.path.join(out, "dds/dds_chain_bc154.json")))
dds_sum = lambda c: sum(v for k, v in dds.items() if k.endswith("|" + c))
pack_sum = sum(os.path.getsize(os.path.join(out, "pack", a + ".weftp")) for a in assets)
k9_sum = sum(codec[a]["bt_k9"] for a in assets)
print(f"weft pack z19 = {pack_sum:,} B; BC1/5/4 FULL chain z19 = {dds_sum('z19'):,} B; ratio = {dds_sum('z19')/pack_sum:.3f}x")
print(f"weft btrans+K9 = {k9_sum:,} B; BC1/5/4 FULL chain K9 = {dds_sum('k9'):,} B; ratio = {dds_sum('k9')/k9_sum:.3f}x")
print("| asset | base PSNR delta (dB) | normal p99 delta (deg) | z19 ratio | K9 ratio |")
for a in assets:
    q = json.load(open(os.path.join(out, f"json/quality_{a}.json")))["quality"]
    b = base["assets"][a]["weft_baseline"]["quality"]
    z = sum(v for k, v in dds.items() if k.startswith(a + "|") and k.endswith("|z19"))
    k = sum(v for k, v in dds.items() if k.startswith(a + "|") and k.endswith("|k9"))
    p = os.path.getsize(os.path.join(out, "pack", a + ".weftp"))
    print(f"| {a} | {q['base_psnr']-b['base_psnr']:+.3f} | {q['normal_p99_deg']-b['normal_p99_deg']:+.3f} | {z/p:.2f}x | {k/codec[a]['bt_k9']:.2f}x |")
PY
