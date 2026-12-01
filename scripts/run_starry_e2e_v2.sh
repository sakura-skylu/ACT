#!/bin/sh
set -u
export PATH=/usr/sbin:/usr/bin:/sbin:/bin

base=/mnt/data/codex-act-20261117
work="$base/optimization-20261130"
e2e="$work/e2e"
lib="$base/starry-prep/lib"
log="$e2e/starry-e2e-v2.log"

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
        echo ACT_STARRY_E2E_V2_LOG_NOT_WRITABLE
    fi
fi

run_model() {
    tag="$1"
    model="$2"
    outdir="$3"
    say_console "=== ACT_STARRY_E2E_V2_MODEL $tag (SERIAL) ==="
    ls -l "$model" || true
    LD_LIBRARY_PATH="$lib" "$e2e/act_e2e_infer_v2" \
        --model "$model" \
        --params "$base/inputs/reference_params.json" \
        --runs 5 --warmup 1 --repeat 2 \
        --case "frame_000000,$base/inputs/frame_000000.jpg,0.0:0.0,$base/fixtures_all/frame_000000/latent.f32,$outdir/${tag}_000000.f32,-" \
        --case "frame_000227,$base/inputs/frame_000227.jpg,0.0:0.0,$base/fixtures_all/frame_000227/latent.f32,$outdir/${tag}_000227.f32,-" \
        || {
            say_console "ACT_STARRY_E2E_V2_SERIAL_FAIL ${tag}"
            sync
            return 1
        }
    cmp "$outdir/${tag}_000000.f32" "$e2e/${tag}_v2_000000.f32" || {
        say_console "ACT_STARRY_E2E_V2_CMP_FAIL ${tag} frame_000000"
        sync
        return 1
    }
    cmp "$outdir/${tag}_000227.f32" "$e2e/${tag}_v2_000227.f32" || {
        say_console "ACT_STARRY_E2E_V2_CMP_FAIL ${tag} frame_000227"
        sync
        return 1
    }
    say_console "ACT_STARRY_E2E_V2_BITEXACT_MATCH ${tag}"

    say_console "=== ACT_STARRY_E2E_V2_MODEL $tag (PIPELINE 20 FRAMES) ==="
    LD_LIBRARY_PATH="$lib" "$e2e/act_e2e_infer_v2" \
        --model "$model" \
        --params "$base/inputs/reference_params.json" \
        --warmup 1 --repeat 10 --pipeline \
        --case "frame_000000,$base/inputs/frame_000000.jpg,0.0:0.0,$base/fixtures_all/frame_000000/latent.f32,$outdir/${tag}_pipe_000000.f32,-" \
        --case "frame_000227,$base/inputs/frame_000227.jpg,0.0:0.0,$base/fixtures_all/frame_000227/latent.f32,$outdir/${tag}_pipe_000227.f32,-" \
        || {
            say_console "ACT_STARRY_E2E_V2_PIPE_FAIL ${tag}"
            sync
            return 1
        }
    cmp "$outdir/${tag}_pipe_000000.f32" "$e2e/${tag}_v2_000000.f32" && \
    cmp "$outdir/${tag}_pipe_000227.f32" "$e2e/${tag}_v2_000227.f32" || {
        say_console "ACT_STARRY_E2E_V2_PIPE_CMP_FAIL ${tag}"
        sync
        return 1
    }
    say_console "ACT_STARRY_E2E_V2_PIPE_BITEXACT_MATCH ${tag}"
    sync
    return 0
}

validate() {
    test -c /dev/ion && test -c /dev/cvi-tpu0 || {
        say_console ACT_STARRY_E2E_V2_TPU_DEVICE_MISSING
        return 1
    }
    outdir=$(mktemp -d /tmp/act-starry-e2e-v2.XXXXXX) || {
        test "${ACT_LINUX_SMOKE:-0}" = 0 || return 1
        mount -t tmpfs -o size=4m tmpfs /tmp || return 1
        outdir=$(mktemp -d /tmp/act-starry-e2e-v2.XXXXXX) || return 1
    }
    ls -l "$e2e/act_e2e_infer_v2" || true
    rc=0
    run_model late34_encoder_ffn "$work/targeted/late34_encoder_ffn.cvimodel" "$outdir" || rc=1
    run_model late34_enc_all_dec0_ffn_dec012_attn "$work/round2/late34_enc_all_dec0_ffn_dec012_attn.cvimodel" "$outdir" || rc=1
    run_model late234_enc_all_dec01_ffn "$work/round2/late234_enc_all_dec01_ffn.cvimodel" "$outdir" || rc=1
    run_model late234_enc_all_dec012_ffn "$work/round2/late234_enc_all_dec012_ffn.cvimodel" "$outdir" || rc=1
    say_console "=== ACT_STARRY_E2E_V2_SHA256 ==="
    sha256sum "$e2e/act_e2e_infer_v2" \
        "$work/targeted/late34_encoder_ffn.cvimodel" \
        "$work/round2/late34_enc_all_dec0_ffn_dec012_attn.cvimodel" \
        "$work/round2/late234_enc_all_dec01_ffn.cvimodel" \
        "$work/round2/late234_enc_all_dec012_ffn.cvimodel" \
        "$base/inputs/frame_000000.jpg" \
        "$base/inputs/frame_000227.jpg" || true
    sync
    return "$rc"
}

say_console ACT_STARRY_E2E_V2_INIT
uname -a
cat /proc/cmdline
ls -l /dev/ion /dev/cvi-tpu0
sync

if validate; then
    say_console ACT_STARRY_E2E_V2_PASSED
    result=0
else
    say_console ACT_STARRY_E2E_V2_FAILED
    result=1
fi

if [ "${ACT_LINUX_SMOKE:-0}" = 1 ]; then
    exit "$result"
fi

say_console ACT_STARRY_E2E_V2_RESET
sync
/sbin/reboot -f
while :; do sleep 60; done
