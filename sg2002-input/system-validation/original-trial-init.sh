#!/bin/sh
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
base=/mnt/data/codex-act-20261117/starry-prep
trial=/mnt/data/codex-act-20261117/trial
output=/tmp/act-starry-trial
printf 'ACT_TRIAL_INIT pid=%s\n' "$$"
uname -a
cat /proc/cmdline
cat /proc/mounts

validate() {
    test -c /dev/ion && test -c /dev/cvi-tpu0 || {
        echo ACT_TRIAL_TPU_DEVICE_MISSING
        return 1
    }
    mkdir -p "$output" || return 1
    for frame in 000000 000227; do
        echo "ACT_TRIAL_FRAME $frame"
        "$trial/act_tpu_static" "$base/models/act_bf16.cvimodel" \
            "$base/fixtures/frame_$frame" "$output/bf16_$frame.f32" 3 || return 1
        "$base/bin/compare_f32" "$output/bf16_$frame.f32" "$base/expected/bf16_$frame.f32" || return 1
    done
}

if validate; then
    echo ACT_STARRY_SG2002_TPU_PASSED
else
    echo ACT_STARRY_SG2002_TPU_FAILED
fi
echo ACT_TRIAL_RESET
sleep 1
/sbin/reboot -f
while :; do sleep 60; done
