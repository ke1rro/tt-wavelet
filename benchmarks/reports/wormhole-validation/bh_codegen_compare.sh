#!/bin/bash
# Check that a kernel change leaves Blackhole's compiled lifting compute kernels unchanged, without
# a Blackhole board.
#
#   bh_codegen_compare.sh OLD_REV NEW_REV VARIANT_DIR...
#
# VARIANT_DIR: an lwt_compute variant from the JIT cache of any architecture,
# ~/.cache/tt-metal-cache/<build>/kernels/lwt_compute/<hash>/, which holds the kernel's generated
# defines and descriptors. For each variant, revision and TRISC, the script builds the kernel as the
# TT-Metal JIT does for Blackhole compute (bh_hal.cpp, jit_build/build.cpp): -O3,
# -mcpu=tt-bh-tensix, -flto=1 -flto-partition=one, then an LTO link with the Blackhole
# kernel_trisc<N>.ld script. Without a Blackhole firmware build, the firmware's symbols resolve to 0
# and its exports to fixed addresses: the same for both revisions. It then compares the
# disassembly of the two ELFs. Exit status: 0 all identical, 1 some differ, 2 build failure.
#
# Environment: BUILD (default build-wh; its python/ttwt/resources supplies the generated scheme
# headers), KEEP=1 keeps the work directory.
set -u
OLD=$1
NEW=$2
shift 2
ROOT=$(git rev-parse --show-toplevel)
BUILD=${BUILD:-$ROOT/build-wh}
T=$ROOT/third_party/tt-metal
M=$T/tt_metal
BIN=$T/runtime/sfpi/compiler/bin
WORK=$(mktemp -d)
[ "${KEEP:-0}" = 1 ] || trap 'rm -rf "$WORK"' EXIT

FLAGS="-O3 -std=c++17 -ftt-nttp -ftt-constinit -ftt-consteval -ftt-no-dyninit -flto=1 \
-flto-partition=one -ffast-math -fno-finite-math-only -fsigned-zeros -fno-associative-math \
-fno-exceptions -fno-rtti -fno-use-cxa-atexit -Wall -Werror -Wno-error=deprecated-declarations \
-Wno-error=multistatement-macros -Wno-error=parentheses -Wno-error=unused-but-set-variable \
-Wno-unused-variable -Wno-unused-function --param=min-pagesize=0 -mcpu=tt-bh-tensix"
CK=$M/hw/ckernels/blackhole/metal
INC="-I$T -I$T/ttnn -I$T/ttnn/cpp -I$M -I$M/hw/inc -I$M/tt-llk/common -I$M/tt-llk/tools/include \
-I$M/hostdevcommon/api -I$M/api -I$T/runtime/sfpi/include -I$CK/common -I$CK/llk_io \
-I$M/hw/inc/internal/tt-1xx -I$M/hw/inc/internal/tt-1xx/blackhole \
-I$M/hw/inc/internal/tt-1xx/blackhole/noc -I$M/tt-llk/tt_llk_blackhole/common/inc \
-I$M/tt-llk/tt_llk_blackhole/llk_lib -I$CK/llk_api -I$CK/llk_api/llk_sfpu \
-I$M/hw/firmware/src/tt-1xx"
DEFS="-DNUM_DRAM_BANKS=8 -DNUM_L1_BANKS=110 -DIS_NOT_POW2_NUM_DRAM_BANKS=0 \
-DLOG_BASE_2_OF_NUM_L1_BANKS=7 -DPCIE_NOC_X=19 -DPCIE_NOC_Y=24 -DTENSIX_FIRMWARE -DLOCAL_MEM_EN=0 \
-DROUTING_FW_ENABLED -DPROGRAMMABLE_CORE_TYPE=0 -DARCH_BLACKHOLE -DDISPATCH_MESSAGE_ADDR=0 \
-DKERNEL_BUILD -DKERNEL_COMPILE_TIME_ARGS=0,1,2,3"
LFLAGS="-Wl,-z,max-page-size=16 -Wl,-z,common-page-size=16 -nostartfiles -Wno-stringop-overflow \
-Wl,--emit-relocs -Wl,--unresolved-symbols=ignore-all -Wl,--defsym=__fw_export_text_end=0x8000 \
-Wl,--defsym=__fw_export_ldm_end=0xFFB00440 $T/runtime/hw/lib/blackhole/substitutes.o"

# Resource trees: the build's resources (generated headers) with the kernels of each revision.
for rev in "$OLD" "$NEW"; do
  R=$WORK/res-$rev
  mkdir -p "$R"
  cp -r "$BUILD/python/ttwt/resources/." "$R/"
  git -C "$ROOT" archive "$rev" src/ttwt/device/kernels | tar -x -C "$WORK" --transform "s#^src/#res-$rev/#"
done

status=0
for V in "$@"; do
  V=${V%/}
  name=$(basename "$V")
  scheme=$(grep -oE 'schemes::[A-Za-z0-9_]+$' "$V/defines_generated.h" | head -1)
  for rev in "$OLD" "$NEW"; do
    R=$WORK/res-$rev
    D=$WORK/$name/$rev
    mkdir -p "$D/t"
    for f in chlkc_descriptors.h chlkc_isolate_sfpu.cpp chlkc_math.cpp chlkc_pack.cpp chlkc_unpack.cpp defines_generated.h; do
      sed -E "s#/[^\"]*/python/ttwt/resources#$R#g" "$V/$f" > "$D/$f"
    done
    for i in 0 1 2; do
      case $i in 0) U=UNPACK ;; 1) U=MATH ;; 2) U=PACK ;; esac
      # shellcheck disable=SC2086
      if ! (cd "$D/t" && "$BIN/riscv-tt-elf-g++" $FLAGS -I. -I.. $INC -I"$R/ttwt/device/kernels/compute" \
              -I"$R" $DEFS -DFULL_KERNEL_NAME=\"lwt_compute/x/\" -DPROCESSOR_INDEX=$((i + 2)) \
              -DUCK_CHLKC_$U -DCOMPILE_FOR_TRISC=$i -c -o trisc$i.o "$M/hw/firmware/src/tt-1xx/trisck.cc" &&
            "$BIN/riscv-tt-elf-g++" $FLAGS $LFLAGS -T"$T/runtime/hw/toolchain/blackhole/kernel_trisc$i.ld" \
              trisc$i.o -o trisc$i.elf) > "$D/trisc$i.log" 2>&1; then
        echo "$name $rev trisc$i: BUILD FAILED: $(grep -m1 'error' "$D/trisc$i.log")"
        status=2
        continue
      fi
      "$BIN/riscv-tt-elf-objdump" -d "$D/t/trisc$i.elf" | grep -v "file format" > "$D/trisc$i.dis"
    done
  done
  for i in 0 1 2; do
    a=$WORK/$name/$OLD/trisc$i.dis
    b=$WORK/$name/$NEW/trisc$i.dis
    [ -s "$a" ] && [ -s "$b" ] || continue
    if cmp -s "$a" "$b"; then
      echo "$name $scheme trisc$i: identical ($(grep -c . "$a") lines)"
    else
      echo "$name $scheme trisc$i: DIFFERS"
      [ "$status" -eq 0 ] && status=1
    fi
  done
done
exit $status
