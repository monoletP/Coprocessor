#!/usr/bin/env bash
# The tpuv6e example's matrix unit on Spike, against a formula, and what it refuses; on tests/tpu/functional's machine
# (also with tpu_mxu_units: 2) and common.h. Called by tests/tpuv6e/run.sh.
# Usage: tests/tpuv6e/functional/run.sh <build-dir> <spike> <pk>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../../../setup/versions.env
source "$HERE/../../../setup/versions.env"
[ $# -ge 3 ] || { sed -n '2,4p' "${BASH_SOURCE[0]}" >&2; exit 2; }
BUILD=$(cd "$1" && pwd) || exit 2
SPIKE=$2 PK=$3
MODEL="$BUILD/libtpuv6e.so"
OUT="$BUILD/tpuv6e-functional"
MACHINE="$HERE/../../tpu/functional"
for needed in "$MODEL" "$SPIKE" "$PK" "$MACHINE/machine.yml" "$MACHINE/common.h"; do
  [ -e "$needed" ] || { echo "$needed: not found" >&2; exit 2; }
done
[ -d "$TOOLCHAIN_ROOT/bin" ] && PATH="$TOOLCHAIN_ROOT/bin:$PATH"
failed=0
rm -rf "$OUT" && mkdir -p "$OUT" || exit 2

# Where kernels.S is linked, and the range Spike runs in every lane.
KERNEL_BASE=0x2000000
KERNEL_RANGE=2000000:2100000

clang --target=riscv64 -march=rv64gcv_xsfvcp -c "$HERE/kernels.S" -o "$OUT/kernels.o" || { echo "FAIL  kernels.S does not build"; exit 2; }
riscv64-unknown-elf-gcc -O1 -Wall -Werror -static -march=rv64gc -mabi=lp64d -Wl,--section-start=.kernel=$KERNEL_BASE \
  -I "$MACHINE" "$HERE/mxu.c" "$OUT/kernels.o" -o "$OUT/mxu" || { echo "FAIL  mxu.c does not build"; exit 2; }

# on_model <name> -- <program> [arguments]: standard output to $OUT/<name>.out, on $MACHINE_YML if set.
on_model() {
  local name=$1; shift 2
  timeout 900 "$SPIKE" --extlib="$MODEL" --isa=rv64gcv_zfh_xcoprocessor --machine-config="${MACHINE_YML:-$MACHINE/machine.yml}" \
    --kernel-addr=$KERNEL_RANGE "$PK" "$OUT/$1" "${@:2}" < /dev/null > "$OUT/$name.out" 2> "$OUT/$name.err"
}

echo "-- the matrix unit, checked against a formula"
on_model mxu -- mxu; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  operands as two registers, words of singles and bfloat16, weights staged a half of the depth at a time and latched, each operand's upper half held apart in the v6e's orders, popped a half at a time: $(tail -n1 "$OUT/mxu.out") (exit $rc)"

# refused <which> <text>: the run ends there, with this on standard error.
refused() {
  local rc
  on_model "mxu-$1" -- mxu "$1"; rc=$?
  if [ "$rc" = 1 ] && grep -Fq -- "$2" "$OUT/mxu-$1.err" && ! grep -Fq "it ran" "$OUT/mxu-$1.out"; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  refused: $2 (exit $rc)"
}
echo "-- what the matrix unit does not carry out"
refused pop "tpu: vpop: 1 rows asked of the upper half, 0 computed"
refused matmul "tpu: vmatmul: no vmatprep of its upper half came before it"
refused push "tpu: vmatpush: no vmatprep of its upper half came before it"
refused rows "tpu: vmatpush: 1 rows, and the vmatprep before it held 2"
refused weights "tpu: vmatmul: no weight was pushed before it"
refused latch "tpu: vmatmul: no weights were latched before it, and it does not latch"
refused depth "tpu: vmatpush: field 3 names no half of the depth: [4:3] is 1 or 2"
refused push3 "tpu: vmatpush: [4:3] 3 is the v6e's vmatpush3, which is not modelled"
refused prep-weights "vcix_cp: vmatprep waits, and nothing in its unit moves any more"
refused prep-inputs "vcix_cp: vmatprep waits, and nothing in its unit moves any more"
refused words "tpu: vmatpush: its elements are words of 32 bits, not of 16"
refused pop-array "tpu: vpop: array 1, and the machine has 1 (tpu_mxu_units)"
refused pop-add "tpu: vpop: [3] adds array 1's rows, and the machine has 1 (tpu_mxu_units)"

on_model mxu-int8 -- mxu int8; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four int8 rows (format 1), a tile pushed four rows at a time and latched, a tile LANES deep, a tile pushed under vmatmuls that compute with the one before, popped as int32 (format 1), bit for bit: $(tail -n1 "$OUT/mxu-int8.out") (exit $rc)"
refused pop-singles "tpu: vpop: format 0 writes singles, and its row 0 is of int8 inputs"
refused pop-int32 "tpu: vpop: format 1 writes int32, and its row 0 is of float inputs"
refused pop-format "tpu: vpop: a result is a single or an int32 (format 0 or 1), and format 2 of 32 bits was asked"
refused int8-weights "tpu: vmatmul: inputs of int8, and the weights it computes with are not int8"
refused held-kind "tpu: vmatmul: words of E4M3, and the vmatprep before it held int8"

on_model mxu-e4m3 -- mxu e4m3; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four E4M3 rows (format 2), a tile pushed four rows at a time and latched: $(tail -n1 "$OUT/mxu-e4m3.out") (exit $rc)"

on_model mxu-e5m2 -- mxu e5m2; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  words of four E5M2 rows (format 2, rd[4]), a tile pushed four rows at a time and latched: $(tail -n1 "$OUT/mxu-e5m2.out") (exit $rc)"
refused e5m2-format "tpu: vmatprep: rd[4] names E5M2, and format 0 is no 8-bit float"

on_model mxu-mxfp4 -- mxu mxfp4; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  MXFP4 K=32, K=64 (32+256=288 & random), LATCH=0 A-scale change, and E8M0 NaN: $(tail -n1 "$OUT/mxu-mxfp4.out") (exit $rc)"
refused mx-vl "tpu: vmatprep_mx: MXFP4 takes 4 or 8 words (32 or 64 E2M1 elements), not 2"
refused mx-push "tpu: vmatpush_mx: no vmatprep_mx of its upper half came before it"
refused mx-latch "tpu: vmatmul_mx: no MXFP4 weights were latched before it, and it does not latch"
refused mx-rd4 "tpu: vmatpush_mx: rd[4] is reserved (latch is for vmatmul_mx only)"

echo "-- the matrix unit with tpu_mxu_units: 2"
{ cat "$MACHINE/machine.yml"; echo "tpu_mxu_units: 2"; } > "$OUT/machine-mxu2.yml"
MACHINE_YML="$OUT/machine-mxu2.yml" on_model mxu-arrays -- mxu arrays; rc=$?
if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
echo "  two arrays, each its own tile and its own held halves, named in sf.vc.iv's rd and sf.vc.v.i's rs2, popped the other way round: $(tail -n1 "$OUT/mxu-arrays.out") (exit $rc)"
for kind in arrays-add arrays-add-int8 arrays-add-mxfp4; do
  MACHINE_YML="$OUT/machine-mxu2.yml" on_model "mxu-$kind" -- mxu "$kind"; rc=$?
  if [ "$rc" = 0 ]; then printf 'PASS'; else printf 'FAIL'; failed=1; fi
  echo "  each array its own tile and input, one vpop of [3] from array 0 their sum (vpop.add of mxu0 and mxu1): $(tail -n1 "$OUT/mxu-$kind.out") (exit $rc)"
done
MACHINE_YML="$OUT/machine-mxu2.yml" refused array "tpu: vmatmul: array 2, and the machine has 2 (tpu_mxu_units)"

exit $failed
