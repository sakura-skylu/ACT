#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 FIXTURE_DIR FRAME_COUNT PACKED_OUTPUT" >&2
    exit 2
fi

case "$2" in ''|*[!0-9]*) exit 2 ;; esac
test "$2" -gt 0
root=$1
count=$2
output=$3
temporary=$(mktemp "$output.XXXXXX")
trap 'rm -f -- "$temporary"' EXIT
trap 'exit 1' HUP INT TERM

(
    cd -- "$root"
    set --
    frame=0
    while [ "$frame" -lt "$count" ]; do
        fixture=$(printf 'frame_%06d' "$frame")
        set -- "$@" "$fixture/image.f32" "$fixture/state.f32" "$fixture/latent.f32"
        frame=$((frame + 1))
    done
    if ! stat -t "$@" | awk -v count="$count" '
        { expected = (NR % 3 == 1 ? 602112 : NR % 3 == 2 ? 8 : 128) }
        $2 != expected { print "Unexpected ACT tensor size: " $1; invalid = 1 }
        END { exit (invalid || NR != count * 3) }
    ' >&2; then
        echo "Invalid ACT fixture set" >&2
        exit 1
    fi
    cat "$@"
) > "$temporary"
mv -- "$temporary" "$output"
