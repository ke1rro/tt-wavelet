#!/bin/bash
# run_slice.sh LABEL BINARY RESOURCE_ROOT CONFIG [extra run_campaign.py args...]
# One matched campaign slice: mesh trace replay, wall timing, --verify, --batch 64 (later args win,
# e.g. --batch 2 for the large slice). Paths default to the layout used for this report.
set -u
LABEL=$1; BIN=$2; RES=$3; CFG=$4; shift 4
TTWT=${TTWT:-/home/user/tt-wavelet}          # tt-wavelet checkout (wavelets/ harness, tt-metal)
VENV=${VENV:-/home/user/ttwt-venv}           # Python with the harness requirements
RESULTS=${RESULTS:-/home/user/bh-small}      # runs/ and logs/ are created here
OUT=$RESULTS/runs/$LABEL
mkdir -p $OUT $RESULTS/logs
cd $TTWT/wavelets
TTWT_RESOURCE_ROOT=$RES $VENV/bin/python benchmarks/run_campaign.py --config $CFG \
  --backend tenstorrent --architecture blackhole --native-binary $BIN \
  --runtime-root $TTWT/third_party/tt-metal --dispatch-mode mesh_trace_replay \
  --timing-mode wall --batch 64 --verify --results-root $OUT "$@" > $RESULTS/logs/$LABEL.log 2>&1
echo "$LABEL exit=$?"
find $OUT -name verification.csv -exec grep -c ",pass," {} + < /dev/null | tail -1
find $OUT -name verification.csv -exec grep -hv ",pass," {} + < /dev/null | grep -v "^run_id" | head -5
