#ifndef ACT_VPSS_PROBE_H
#define ACT_VPSS_PROBE_H

#include <cvi_vb.h>
#include <cvi_vpss.h>
#include <stdint.h>

typedef struct {
    VPSS_GRP group;
    VB_POOL pool;
    VIDEO_FRAME_INFO_S output;
    int vb_initialized, created, enabled, attached, started, has_frame;
} ProbeVpss;

int probe_vpss_open(ProbeVpss *probe);
int probe_vpss_frame(ProbeVpss *probe, uint64_t input, uint64_t *output);
void probe_vpss_release(ProbeVpss *probe);
void probe_vpss_close(ProbeVpss *probe);

#endif
