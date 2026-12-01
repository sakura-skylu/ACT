#include <cviruntime.h>
#include <cviruntime_context.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACT_WITH_VPSS
#include "vpss_probe.h"
#endif

enum { ACTION_BYTES = 8 * 3 * sizeof(float), IMAGE_BYTES = 3 * 224 * 256 };

static int load(const char *directory, const char *name, void *buffer, size_t size)
{
    char path[512];
    int len = snprintf(path, sizeof(path), "%s/%s", directory, name);
    if (len < 0 || (size_t)len >= sizeof(path) || !buffer)
        return -1;
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return -1;
    }
    int success = fread(buffer, 1, size, file) == size && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    return success ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: %s ALIGNED_MODEL FIXTURE_A FIXTURE_B\n", argv[0]);
        return 2;
    }
    int status = 1;
    CVI_MODEL_HANDLE model = NULL;
    CVI_RT_HANDLE runtime = NULL;
    CVI_RT_MEM memory = NULL;
#ifdef ACT_WITH_VPSS
    ProbeVpss probe = {.pool = VB_INVALID_POOLID};
#endif
    CVI_TENSOR *inputs, *outputs;
    int32_t input_count, output_count;
    if (CVI_NN_RegisterModel(argv[1], &model) ||
        CVI_NN_GetInputOutputTensors(model, &inputs, &input_count, &outputs, &output_count)) {
        fprintf(stderr, "CVI model initialization failed\n");
        goto cleanup;
    }
    CVI_TENSOR *image = CVI_NN_GetTensorByName("image_raw", inputs, input_count);
    CVI_TENSOR *state = CVI_NN_GetTensorByName("state", inputs, input_count);
    CVI_TENSOR *latent = CVI_NN_GetTensorByName("latent", inputs, input_count);
    if (input_count != 3 || output_count != 1 || !image || !state || !latent ||
        image->fmt != CVI_FMT_UINT8 || !image->aligned ||
        CVI_NN_TensorSize(image) != IMAGE_BYTES ||
        state->fmt != CVI_FMT_FP32 || CVI_NN_TensorSize(state) != 2 * sizeof(float) ||
        latent->fmt != CVI_FMT_FP32 || CVI_NN_TensorSize(latent) != 32 * sizeof(float) ||
        outputs->fmt != CVI_FMT_FP32 || CVI_NN_TensorSize(outputs) != ACTION_BYTES) {
        fprintf(stderr, "Unexpected aligned RGB and FP32 state/latent tensor contract: image_bytes=%zu\n",
                image ? CVI_NN_TensorSize(image) : 0);
        goto cleanup;
    }
    unsigned char expected[2][ACTION_BYTES];
#ifdef ACT_WITH_VPSS
    if (probe_vpss_open(&probe))
        goto cleanup;
#endif
    for (int pass = 0; pass < 2; ++pass) {
        void *image_buffer = CVI_NN_TensorPtr(image);
        uint64_t physical = 0;
        if (pass) {
            if (CVI_RT_Init(&runtime))
                goto cleanup;
            memory = CVI_RT_MemAlloc(runtime, IMAGE_BYTES);
            if (!memory)
                goto cleanup;
            image_buffer = CVI_RT_MemGetVAddr(memory);
            physical = CVI_RT_MemGetPAddr(memory);
            if (!image_buffer || !physical) {
                fprintf(stderr, "Physical input allocation failed\n");
                goto cleanup;
            }
        }
        for (int frame = 0; frame < 2; ++frame) {
            const char *fixture = argv[2 + frame];
            if (load(fixture, "image.rgb", image_buffer, IMAGE_BYTES) ||
                load(fixture, "state.f32", CVI_NN_TensorPtr(state), 2 * sizeof(float)) ||
                load(fixture, "latent.f32", CVI_NN_TensorPtr(latent), 32 * sizeof(float))) {
                fprintf(stderr, "Input load failed at pass %d frame %d\n", pass, frame);
                goto cleanup;
            }
            if (pass) {
                uint64_t address = physical;
                if (CVI_RT_MemFlush(runtime, memory))
                    goto cleanup;
#ifdef ACT_WITH_VPSS
                if (probe_vpss_frame(&probe, physical, &address))
                    goto cleanup;
#endif
                if (CVI_NN_SetTensorPhysicalAddr(image, address)) {
                    fprintf(stderr, "Physical input binding failed\n");
                    goto cleanup;
                }
            }
            if (CVI_NN_Forward(model, inputs, input_count, outputs, output_count)) {
                fprintf(stderr, "CVI forward failed at pass %d frame %d\n", pass, frame);
                goto cleanup;
            }
#ifdef ACT_WITH_VPSS
            probe_vpss_release(&probe);
#endif
            void *result = CVI_NN_TensorPtr(outputs);
            if (!result)
                goto cleanup;
            if (!pass)
                memcpy(expected[frame], result, ACTION_BYTES);
            else if (memcmp(expected[frame], result, ACTION_BYTES)) {
                fprintf(stderr, "Physical and copy outputs differ at frame %d\n", frame);
                goto cleanup;
            }
        }
    }
    if (!memcmp(expected[0], expected[1], ACTION_BYTES)) {
        fprintf(stderr, "The two fixtures must produce different outputs\n");
        goto cleanup;
    }
#ifdef ACT_WITH_VPSS
    puts("VPSS_PHYSICAL_INPUT_MATCHES_COPY_FOR_TWO_FRAMES");
#else
    puts("ALIGNED_PHYSICAL_INPUT_MATCHES_COPY_FOR_TWO_FRAMES");
#endif
    status = 0;

cleanup:
    if (model && CVI_NN_CleanupModel(model))
        status = 1;
#ifdef ACT_WITH_VPSS
    probe_vpss_close(&probe);
#endif
    if (memory)
        CVI_RT_MemFree(runtime, memory);
    if (runtime && CVI_RT_DeInit(runtime))
        status = 1;
    return status;
}
