#!/bin/sh
set -u
export PATH=/usr/sbin:/usr/bin:/sbin:/bin

base=/mnt/data/codex-act-20261117
work="$base/optimization-20261130"
e2e="$work/e2e"
lib="$base/starry-prep/lib"
log="$e2e/starry-e2e.log"

say_console() {
    echo "$1"
    if [ "${ACT_LINUX_SMOKE:-0}" != 1 ] && [ -w /dev/console ]; then
        echo "$1" > /dev/console 2>/dev/null || true
    fi
}

if [ "${ACT_LINUX_SMOKE:-0}" != 1 ]; then
    if [ -w "$e2e" ]; then
        exec > "$log" 2>&1
    else
        echo ACT_STARRY_E2E_LOG_NOT_WRITABLE
    fi
fi

run_model() {
    tag="$1"
    model="$2"
    outdir="$3"
    say_console "=== ACT_STARRY_E2E_MODEL $tag ==="
    ls -l "$model" || true
    LD_LIBRARY_PATH="$lib" "$e2e/act_e2e_infer" \
        --model "$model" \
        --params "$base/inputs/reference_params.json" \
        --runs 5 --warmup 1 \
        --case "frame_000000,$base/inputs/frame_000000.jpg,0.0:0.0,$base/fixtures_all/frame_000000/latent.f32,$outdir/${tag}_000000.f32,-" \
        --case "frame_000227,$base/inputs/frame_000227.jpg,0.0:0.0,$base/fixtures_all/frame_000227/latent.f32,$outdir/${tag}_000227.f32,-" \
        || {
            say_console "ACT_STARRY_E2E_RUN_FAIL ${tag}"
            sync
            return 1
        }
    cmp "$outdir/${tag}_000000.f32" "$e2e/${tag}_q15_000000.f32" || {
        say_console "ACT_STARRY_E2E_CMP_FAIL ${tag} frame_000000"
        sync
        return 1
    }
    cmp "$outdir/${tag}_000227.f32" "$e2e/${tag}_q15_000227.f32" || {
        say_console "ACT_STARRY_E2E_CMP_FAIL ${tag} frame_000227"
        sync
        return 1
    }
    say_console "ACT_STARRY_E2E_BITEXACT_MATCH ${tag}"
    sync
    return 0
}

validate() {
    test -c /dev/ion && test -c /dev/cvi-tpu0 || {
        say_console ACT_STARRY_E2E_TPU_DEVICE_MISSING
        return 1
    }
    outdir=$(mktemp -d /tmp/act-starry-e2e.XXXXXX) || {
        test "${ACT_LINUX_SMOKE:-0}" = 0 || return 1
        mount -t tmpfs -o size=4m tmpfs /tmp || return 1
        outdir=$(mktemp -d /tmp/act-starry-e2e.XXXXXX) || return 1
    }
    ls -l "$e2e/act_e2e_infer" || true
    rc=0
    run_model stage7 "$work/accuracy/act_backbone_stage7.cvimodel" "$outdir" || rc=1
    run_model late34_encoder_ffn "$work/targeted/late34_encoder_ffn.cvimodel" "$outdir" || rc=1
    say_console "=== ACT_STARRY_E2E_SHA256 ==="
    sha256sum "$e2e/act_e2e_infer" \
        "$work/accuracy/act_backbone_stage7.cvimodel" \
        "$work/targeted/late34_encoder_ffn.cvimodel" \
        "$base/inputs/frame_000000.jpg" \
        "$base/inputs/frame_000227.jpg" || true
    sync
    return "$rc"
}

say_console ACT_STARRY_E2E_INIT
uname -a
cat /proc/cmdline
ls -l /dev/ion /dev/cvi-tpu0
sync

if validate; then
    say_console ACT_STARRY_E2E_PASSED
    result=0
else
    say_console ACT_STARRY_E2E_FAILED
    result=1
fi

if [ "${ACT_LINUX_SMOKE:-0}" = 1 ]; then
    exit "$result"
fi

say_console ACT_STARRY_E2E_RESET
sync
/sbin/reboot -f
while :; do sleep 60; done
