#!/bin/sh
set -eu

if [ "$#" -gt 2 ]; then
    echo "Usage: $0 [PACKED_FIXTURES [RESULT_DIR]]" >&2
    exit 2
fi

work=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
lib="$work/../starry-prep/lib"
fixtures=${1:-"$work/fixtures.f32pack"}
if [ "$#" -eq 2 ]; then
    results=$2
    mkdir -p "$results"
else
    results=$(mktemp -d "$work/targeted-run.XXXXXX")
fi

echo "Results: $results"
exec "$lib/ld-musl-riscv64.so.1" --library-path "$lib" "$work/act_packed_bench" prefetch \
    "$work/targeted/late34_encoder_ffn.cvimodel" "$fixtures" "$results/actions.f32" "$results/timings.csv"
