#!/bin/sh
set -u
export PATH=/usr/sbin:/usr/bin:/sbin:/bin

base=/mnt/data/codex-act-20261117
work="$base/optimization-20261130"
trial="$work/starry-stage7"

if [ "${ACT_LINUX_SMOKE:-0}" != 1 ]; then
    if [ -w "$trial" ]; then
        exec > "$trial/starry-stage7.log" 2>&1
    else
        echo ACT_STARRY_LOG_DIRECTORY_NOT_WRITABLE
    fi
fi

validate() {
    test -c /dev/ion && test -c /dev/cvi-tpu0 || {
        echo ACT_STARRY_TPU_DEVICE_MISSING
        return 1
    }
    output=$(mktemp -d /tmp/act-starry-stage7.XXXXXX) || {
        test "${ACT_LINUX_SMOKE:-0}" = 0 || return 1
        mount -t tmpfs -o size=4m tmpfs /tmp || return 1
        output=$(mktemp -d /tmp/act-starry-stage7.XXXXXX) || return 1
    }
    for frame in 000000 000227; do
        printf 'ACT_STAGE7_FRAME %s\n' "$frame"
        "$base/trial/act_tpu_static" "$work/accuracy/act_backbone_stage7.cvimodel" \
            "$base/fixtures_all/frame_$frame" "$output/$frame.f32" 3 || return 1
        cmp "$output/$frame.f32" "$trial/expected-$frame.f32" || return 1
    done
}

echo ACT_STAGE7_TRIAL_INIT
uname -a
cat /proc/cmdline
cat /proc/version
ls -l /dev/ion /dev/cvi-tpu0
sync
if validate; then
    echo ACT_STAGE7_TRIAL_PASSED
    result=0
else
    echo ACT_STAGE7_TRIAL_FAILED
    result=1
fi

if [ "${ACT_LINUX_SMOKE:-0}" = 1 ]; then
    exit "$result"
fi
echo ACT_STAGE7_TRIAL_RESET
sync
/sbin/reboot -f
while :; do sleep 60; done
