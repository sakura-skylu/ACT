#include "vpss_probe.h"

#include <cvi_sys.h>
#include <stdio.h>

enum { SIDE = 224, STRIDE = 256, ALIGNMENT = 64, PLANE = SIDE * STRIDE };

static int check(const char *operation, int code)
{
    if (code)
        fprintf(stderr, "%s failed: %#x\n", operation, (unsigned int)code);
    return code;
}

#define CHECK(call) check(#call, (call))

int probe_vpss_open(ProbeVpss *probe)
{
    *probe = (ProbeVpss){.pool = VB_INVALID_POOLID};
    if (CHECK(CVI_SYS_Init()) || CHECK(CVI_VB_Init()))
        return -1;
    probe->vb_initialized = 1;
    probe->group = CVI_VPSS_GetAvailableGrp();
    if (probe->group < 0)
        return check("CVI_VPSS_GetAvailableGrp", probe->group);
    VPSS_GRP_ATTR_S group = {
        .u32MaxW = SIDE, .u32MaxH = SIDE, .enPixelFormat = PIXEL_FORMAT_RGB_888_PLANAR,
        .stFrameRate = {-1, -1}, .u8VpssDev = 0,
    };
    VPSS_CHN_ATTR_S channel = {
        .u32Width = SIDE, .u32Height = SIDE, .enVideoFormat = VIDEO_FORMAT_LINEAR,
        .enPixelFormat = PIXEL_FORMAT_RGB_888_PLANAR, .stFrameRate = {-1, -1}, .u32Depth = 1,
    };
    if (CHECK(CVI_VPSS_CreateGrp(probe->group, &group)))
        return -1;
    probe->created = 1;
    if (CHECK(CVI_VPSS_SetChnAttr(probe->group, 0, &channel)) ||
        CHECK(CVI_VPSS_SetChnAlign(probe->group, 0, ALIGNMENT)))
        return -1;
    VB_POOL_CONFIG_S pool = {
        .u32BlkSize = PLANE * 3, .u32BlkCnt = 2, .enRemapMode = VB_REMAP_MODE_NONE,
    };
    probe->pool = CVI_VB_CreatePool(&pool);
    if (probe->pool == VB_INVALID_POOLID)
        return check("CVI_VB_CreatePool", -1);
    if (CHECK(CVI_VPSS_AttachVbPool(probe->group, 0, probe->pool)))
        return -1;
    probe->attached = 1;
    if (CHECK(CVI_VPSS_EnableChn(probe->group, 0)))
        return -1;
    probe->enabled = 1;
    if (CHECK(CVI_VPSS_StartGrp(probe->group)))
        return -1;
    probe->started = 1;
    return 0;
}

int probe_vpss_frame(ProbeVpss *probe, uint64_t input, uint64_t *output)
{
    VIDEO_FRAME_INFO_S frame = {
        .stVFrame = {
            .u32Width = SIDE, .u32Height = SIDE, .enPixelFormat = PIXEL_FORMAT_RGB_888_PLANAR,
            .enVideoFormat = VIDEO_FORMAT_LINEAR, .enCompressMode = COMPRESS_MODE_NONE,
            .enDynamicRange = DYNAMIC_RANGE_SDR8,
            .u32Stride = {STRIDE, STRIDE, STRIDE},
            .u64PhyAddr = {input, input + PLANE, input + PLANE * 2},
            .u32Length = {PLANE, PLANE, PLANE},
        },
        .u32PoolId = VB_INVALID_POOLID,
    };
    if (CHECK(CVI_VPSS_SendFrame(probe->group, &frame, 1000)) ||
        CHECK(CVI_VPSS_GetChnFrame(probe->group, 0, &probe->output, 1000)))
        return -1;
    probe->has_frame = 1;
    const VIDEO_FRAME_S *got = &probe->output.stVFrame;
    printf("VPSS frame %ux%u format=%u stride=%u/%u/%u\n", got->u32Width, got->u32Height,
           got->enPixelFormat, got->u32Stride[0], got->u32Stride[1], got->u32Stride[2]);
    if (got->u32Width != SIDE || got->u32Height != SIDE ||
        got->enPixelFormat != PIXEL_FORMAT_RGB_888_PLANAR || got->enCompressMode != COMPRESS_MODE_NONE)
        return check("VPSS output format", -1);
    for (int plane = 0; plane < 3; ++plane)
        if (got->u32Stride[plane] != STRIDE || got->u32Length[plane] < PLANE ||
            got->u64PhyAddr[plane] != got->u64PhyAddr[0] + PLANE * plane)
            return check("VPSS plane stride/span/offset", -1);
    *output = got->u64PhyAddr[0];
    return *output ? 0 : -1;
}

void probe_vpss_release(ProbeVpss *probe)
{
    if (probe->has_frame) {
        CHECK(CVI_VPSS_ReleaseChnFrame(probe->group, 0, &probe->output));
        probe->has_frame = 0;
    }
}

void probe_vpss_close(ProbeVpss *probe)
{
    probe_vpss_release(probe);
    if (probe->started)
        CHECK(CVI_VPSS_StopGrp(probe->group));
    if (probe->enabled)
        CHECK(CVI_VPSS_DisableChn(probe->group, 0));
    if (probe->attached)
        CHECK(CVI_VPSS_DetachVbPool(probe->group, 0));
    if (probe->created)
        CHECK(CVI_VPSS_DestroyGrp(probe->group));
    if (probe->pool != VB_INVALID_POOLID)
        CHECK(CVI_VB_DestroyPool(probe->pool));
    if (probe->vb_initialized)
        CHECK(CVI_VB_Exit());
}
