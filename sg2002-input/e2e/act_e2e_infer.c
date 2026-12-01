#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#include <cviruntime.h>

#define STBI_ONLY_JPEG
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "third_party/stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

enum {
    IMG_W = 224,
    IMG_H = 224,
    IMG_C = 3,
    IMAGE_FLOATS = IMG_C * IMG_H * IMG_W,
    STATE_FLOATS = 2,
    LATENT_FLOATS = 32,
    ACTION_STEPS = 8,
    ACTION_DIM = 3,
    ACTION_FLOATS = ACTION_STEPS * ACTION_DIM,
    MAX_CASES = 64
};

typedef struct {
    double state_q01[STATE_FLOATS];
    double state_q99[STATE_FLOATS];
    double action_q01[ACTION_DIM];
    double action_q99[ACTION_DIM];
    double image_mean[IMG_C];
    double image_std[IMG_C];
    float latent[LATENT_FLOATS];
} ActParams;

typedef struct {
    const char *frame_id;
    const char *image_path;
    double raw_state[STATE_FLOATS];
    const char *latent_path; /* NULL or "-" => use params.latent */
    const char *dump_out;    /* NULL or "-" => disabled */
    const char *dump_image;  /* NULL or "-" => disabled */
} InferCase;

static CVI_MODEL_HANDLE g_model = NULL;

static void cleanup_model(void)
{
    if (g_model) {
        CVI_NN_CleanupModel(g_model);
        g_model = NULL;
    }
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static long long get_file_size(const char *path)
{
    struct stat st;
    if (!path || stat(path, &st) != 0)
        return -1;
    return (long long)st.st_size;
}

static long long get_peak_rss_kib(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return -1;
    return (long long)ru.ru_maxrss;
}

typedef struct {
    long long mem_total_kib;
    long long mem_free_kib;
    long long mem_avail_kib;
    long long cached_kib;
    long long anon_kib;
} MemInfo;

static bool read_meminfo(MemInfo *mi)
{
    mi->mem_total_kib = -1;
    mi->mem_free_kib = -1;
    mi->mem_avail_kib = -1;
    mi->cached_kib = -1;
    mi->anon_kib = -1;
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp)
        return false;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        long long val = -1;
        if (sscanf(line, "MemTotal: %lld kB", &val) == 1)
            mi->mem_total_kib = val;
        else if (sscanf(line, "MemFree: %lld kB", &val) == 1)
            mi->mem_free_kib = val;
        else if (sscanf(line, "MemAvailable: %lld kB", &val) == 1)
            mi->mem_avail_kib = val;
        else if (sscanf(line, "Cached: %lld kB", &val) == 1)
            mi->cached_kib = val;
        else if (sscanf(line, "AnonPages: %lld kB", &val) == 1)
            mi->anon_kib = val;
    }
    fclose(fp);
    return mi->mem_total_kib >= 0;
}

static long long get_ion_bytes(void)
{
    FILE *fp = fopen("/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary", "r");
    if (!fp)
        return -1;
    char line[256];
    long long bytes = -1;
    while (fgets(line, sizeof(line), fp)) {
        const char *used = strstr(line, "used:");
        if (used && sscanf(used, "used:%lld", &bytes) == 1)
            break;
    }
    fclose(fp);
    return bytes;
}

static void init_default_params(ActParams *p)
{
    p->state_q01[0] = -0.07900000363588333;
    p->state_q01[1] = 0.0;
    p->state_q99[0] = 0.20000000298023224;
    p->state_q99[1] = 0.20000000298023224;

    p->action_q01[0] = -0.10000000149011612;
    p->action_q01[1] = 0.0;
    p->action_q01[2] = 0.0;
    p->action_q99[0] = 0.20000000298023224;
    p->action_q99[1] = 0.20000000298023224;
    p->action_q99[2] = 0.0;

    p->image_mean[0] = 0.485;
    p->image_mean[1] = 0.456;
    p->image_mean[2] = 0.406;
    p->image_std[0] = 0.229;
    p->image_std[1] = 0.224;
    p->image_std[2] = 0.225;

    memset(p->latent, 0, sizeof(p->latent));
}

static bool parse_json_array_double(const char *json, const char *key, double *out, int count)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *pos = strstr(json, pat);
    if (!pos)
        return false;
    pos = strchr(pos, '[');
    if (!pos)
        return false;
    pos++;
    for (int i = 0; i < count; ++i) {
        while (*pos && (isspace((unsigned char)*pos) || *pos == ','))
            pos++;
        char *end = NULL;
        double val = strtod(pos, &end);
        if (end == pos)
            return false;
        out[i] = val;
        pos = end;
    }
    return true;
}

static bool load_params_json(const char *path, ActParams *p)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return false;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return false;
    }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 1024 * 1024) {
        fclose(fp);
        return false;
    }
    rewind(fp);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return false;
    }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        return false;
    }
    buf[sz] = '\0';

    double lat_d[LATENT_FLOATS];
    bool ok = parse_json_array_double(buf, "state_q01", p->state_q01, STATE_FLOATS) &&
              parse_json_array_double(buf, "state_q99", p->state_q99, STATE_FLOATS) &&
              parse_json_array_double(buf, "action_q01", p->action_q01, ACTION_DIM) &&
              parse_json_array_double(buf, "action_q99", p->action_q99, ACTION_DIM) &&
              parse_json_array_double(buf, "image_mean", p->image_mean, IMG_C) &&
              parse_json_array_double(buf, "image_std", p->image_std, IMG_C) &&
              parse_json_array_double(buf, "latent", lat_d, LATENT_FLOATS);
    free(buf);
    if (!ok)
        return false;
    for (int i = 0; i < LATENT_FLOATS; ++i)
        p->latent[i] = (float)lat_d[i];
    return true;
}

static bool read_f32_file(const char *path, float *dst, size_t count)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return false;
    size_t got = fread(dst, sizeof(float), count, fp);
    fclose(fp);
    return got == count;
}

static bool write_f32_file(const char *path, const float *src, size_t count)
{
    FILE *fp = fopen(path, "wb");
    if (!fp)
        return false;
    size_t put = fwrite(src, sizeof(float), count, fp);
    fclose(fp);
    return put == count;
}

/*
 * Pillow-compatible separable anti-aliased bilinear (triangle filter) resize
 * using Q15 fixed-point weights + 256-entry ImageNet normalization LUT.
 */
static void compute_bilinear_coeffs_q15(int in_size, int out_size,
                                        int *bounds, int32_t *kk_q15, int *ksize_out)
{
    double scale = (double)in_size / (double)out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 1.0 * filterscale;
    int ksize = (int)ceil(support) * 2 + 1;
    *ksize_out = ksize;

    for (int xx = 0; xx < out_size; ++xx) {
        double center = (xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0)
            xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size)
            xmax = in_size;
        int count = xmax - xmin;
        double sum = 0.0;
        double tmp_w[32];
        for (int i = 0; i < count; ++i) {
            double x = ((double)(i + xmin) - center + 0.5) / filterscale;
            if (x < 0.0)
                x = -x;
            double w = x < 1.0 ? (1.0 - x) : 0.0;
            tmp_w[i] = w;
            sum += w;
        }
        int32_t *k = &kk_q15[xx * ksize];
        int32_t qsum = 0;
        for (int i = 0; i < count; ++i) {
            double nw = (sum > 0.0) ? (tmp_w[i] / sum) : 0.0;
            int32_t qw = (int32_t)llround(nw * 32768.0);
            k[i] = qw;
            qsum += qw;
        }
        if (count > 0 && qsum != 32768)
            k[count / 2] += (32768 - qsum);
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = count;
    }
}

static inline uint8_t clamp_q15_u8(int32_t v)
{
    int32_t iv = (v + 16384) >> 15;
    if (iv < 0)
        return 0;
    if (iv > 255)
        return 255;
    return (uint8_t)iv;
}

static bool preprocess_image_rgb_to_nchw(const uint8_t *rgb, int src_w, int src_h,
                                         const ActParams *params, float *dst_nchw)
{
    int h_ksize = 0, v_ksize = 0;
    double h_scale = (double)src_w / (double)IMG_W;
    double v_scale = (double)src_h / (double)IMG_H;
    int h_kmax = (int)ceil(h_scale < 1.0 ? 1.0 : h_scale) * 2 + 1;
    int v_kmax = (int)ceil(v_scale < 1.0 ? 1.0 : v_scale) * 2 + 1;
    if (h_kmax > 32 || v_kmax > 32)
        return false;

    int *h_bounds = malloc((size_t)IMG_W * 2 * sizeof(int));
    int32_t *h_kk = malloc((size_t)IMG_W * (size_t)h_kmax * sizeof(int32_t));
    int *v_bounds = malloc((size_t)IMG_H * 2 * sizeof(int));
    int32_t *v_kk = malloc((size_t)IMG_H * (size_t)v_kmax * sizeof(int32_t));
    uint8_t *tmp = malloc((size_t)src_h * (size_t)IMG_W * 3);
    if (!h_bounds || !h_kk || !v_bounds || !v_kk || !tmp) {
        free(h_bounds);
        free(h_kk);
        free(v_bounds);
        free(v_kk);
        free(tmp);
        return false;
    }

    compute_bilinear_coeffs_q15(src_w, IMG_W, h_bounds, h_kk, &h_ksize);
    compute_bilinear_coeffs_q15(src_h, IMG_H, v_bounds, v_kk, &v_ksize);

    /* Pass 1: horizontal resize (src_w x src_h -> IMG_W x src_h) */
    for (int y = 0; y < src_h; ++y) {
        const uint8_t *src_row = rgb + (size_t)y * (size_t)src_w * 3;
        uint8_t *dst_row = tmp + (size_t)y * (size_t)IMG_W * 3;
        for (int x = 0; x < IMG_W; ++x) {
            int xmin = h_bounds[x * 2 + 0];
            int count = h_bounds[x * 2 + 1];
            const int32_t *k = &h_kk[x * h_ksize];
            int32_t r = 0, g = 0, b = 0;
            const uint8_t *px = src_row + (size_t)xmin * 3;
            for (int i = 0; i < count; ++i, px += 3) {
                int32_t w = k[i];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            dst_row[x * 3 + 0] = clamp_q15_u8(r);
            dst_row[x * 3 + 1] = clamp_q15_u8(g);
            dst_row[x * 3 + 2] = clamp_q15_u8(b);
        }
    }

    /* Precompute 256-entry LUT per channel for ImageNet normalization */
    float lut_r[256], lut_g[256], lut_b[256];
    const double inv255 = 1.0 / 255.0;
    for (int v = 0; v < 256; ++v) {
        double fv = (double)v * inv255;
        lut_r[v] = (float)((fv - params->image_mean[0]) / params->image_std[0]);
        lut_g[v] = (float)((fv - params->image_mean[1]) / params->image_std[1]);
        lut_b[v] = (float)((fv - params->image_mean[2]) / params->image_std[2]);
    }

    /* Pass 2: vertical resize (IMG_W x src_h -> IMG_W x IMG_H) + LUT normalize to NCHW */
    const size_t plane = (size_t)IMG_H * (size_t)IMG_W;
    float *plane_r = dst_nchw;
    float *plane_g = dst_nchw + plane;
    float *plane_b = dst_nchw + 2 * plane;
    const size_t stride = (size_t)IMG_W * 3;

    for (int y = 0; y < IMG_H; ++y) {
        int ymin = v_bounds[y * 2 + 0];
        int count = v_bounds[y * 2 + 1];
        const int32_t *k = &v_kk[y * v_ksize];
        size_t row_off = (size_t)y * (size_t)IMG_W;
        for (int x = 0; x < IMG_W; ++x) {
            int32_t r = 0, g = 0, b = 0;
            const uint8_t *px = tmp + (size_t)ymin * stride + (size_t)x * 3;
            for (int i = 0; i < count; ++i, px += stride) {
                int32_t w = k[i];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            plane_r[row_off + (size_t)x] = lut_r[clamp_q15_u8(r)];
            plane_g[row_off + (size_t)x] = lut_g[clamp_q15_u8(g)];
            plane_b[row_off + (size_t)x] = lut_b[clamp_q15_u8(b)];
        }
    }

    free(h_bounds);
    free(h_kk);
    free(v_bounds);
    free(v_kk);
    free(tmp);
    return true;
}

static void normalize_state(const double raw[STATE_FLOATS], const ActParams *p,
                            float out[STATE_FLOATS])
{
    for (int i = 0; i < STATE_FLOATS; ++i) {
        double span = p->state_q99[i] - p->state_q01[i];
        if (span == 0.0)
            span = 1e-8;
        out[i] = (float)(2.0 * (raw[i] - p->state_q01[i]) / span - 1.0);
    }
}

static void denormalize_actions(const float norm[ACTION_FLOATS], const ActParams *p,
                                double phys[ACTION_STEPS][ACTION_DIM])
{
    for (int t = 0; t < ACTION_STEPS; ++t) {
        for (int d = 0; d < ACTION_DIM; ++d) {
            double span = p->action_q99[d] - p->action_q01[d];
            if (span == 0.0)
                span = 1e-8;
            phys[t][d] = p->action_q01[d] + ((double)norm[t * ACTION_DIM + d] + 1.0) * 0.5 * span;
        }
    }
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile(double *sorted, int n, double p)
{
    if (n <= 0)
        return 0.0;
    if (n == 1)
        return sorted[0];
    double idx = (p / 100.0) * (double)(n - 1);
    int lo = (int)floor(idx);
    int hi = (int)ceil(idx);
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static bool parse_state_pair(const char *s, double out[STATE_FLOATS])
{
    return sscanf(s, "%lf,%lf", &out[0], &out[1]) == 2 ||
           sscanf(s, "%lf:%lf", &out[0], &out[1]) == 2;
}

static bool parse_case_arg(char *arg, InferCase *c)
{
    /* Format: frame_id,image_path,s0:s1,latent_path_or_dash,dump_out_or_dash[,dump_image_or_dash] */
    char *parts[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    int n = 0;
    char *p = arg;
    while (p && n < 6) {
        parts[n++] = p;
        char *comma = strchr(p, ',');
        if (!comma)
            break;
        *comma = '\0';
        p = comma + 1;
    }
    if (n < 3)
        return false;
    c->frame_id = parts[0];
    c->image_path = parts[1];
    if (!parse_state_pair(parts[2], c->raw_state))
        return false;
    c->latent_path = (n >= 4 && strcmp(parts[3], "-") != 0 && parts[3][0] != '\0') ? parts[3] : NULL;
    c->dump_out = (n >= 5 && strcmp(parts[4], "-") != 0 && parts[4][0] != '\0') ? parts[4] : NULL;
    c->dump_image = (n >= 6 && strcmp(parts[5], "-") != 0 && parts[5][0] != '\0') ? parts[5] : NULL;
    return true;
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s --model MODEL.cvimodel [--params reference_params.json]\n"
            "     [--runs N] [--warmup W] [--dead-zone TAU]\n"
            "     (--image IMG.jpg --state S0,S1 [--latent LAT.f32] [--frame-id ID] [--dump-out OUT.f32] [--dump-image IMG.f32]\n"
            "      | --case ID,IMG.jpg,S0:S1,LAT_OR_-,OUT_OR_-[,IMG_OUT_OR_-] ...)\n",
            prog);
}

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *params_path = NULL;
    int runs = 3;
    int warmup = 1;
    double dead_zone = 0.005;

    InferCase single = {
        .frame_id = "frame_000000",
        .image_path = NULL,
        .raw_state = {0.0, 0.0},
        .latent_path = NULL,
        .dump_out = NULL,
        .dump_image = NULL,
    };
    bool has_single_state = false;
    InferCase cases[MAX_CASES];
    int case_count = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (!strcmp(argv[i], "--params") && i + 1 < argc) {
            params_path = argv[++i];
        } else if (!strcmp(argv[i], "--runs") && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--dead-zone") && i + 1 < argc) {
            dead_zone = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--frame-id") && i + 1 < argc) {
            single.frame_id = argv[++i];
        } else if (!strcmp(argv[i], "--image") && i + 1 < argc) {
            single.image_path = argv[++i];
        } else if (!strcmp(argv[i], "--state") && i + 1 < argc) {
            if (!parse_state_pair(argv[++i], single.raw_state)) {
                fprintf(stderr, "Invalid --state argument\n");
                return EXIT_FAILURE;
            }
            has_single_state = true;
        } else if (!strcmp(argv[i], "--latent") && i + 1 < argc) {
            single.latent_path = argv[++i];
        } else if (!strcmp(argv[i], "--dump-out") && i + 1 < argc) {
            single.dump_out = argv[++i];
        } else if (!strcmp(argv[i], "--dump-image") && i + 1 < argc) {
            single.dump_image = argv[++i];
        } else if (!strcmp(argv[i], "--case") && i + 1 < argc) {
            if (case_count >= MAX_CASES || !parse_case_arg(argv[++i], &cases[case_count])) {
                fprintf(stderr, "Invalid --case argument\n");
                return EXIT_FAILURE;
            }
            case_count++;
        } else {
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (single.image_path) {
        if (case_count >= MAX_CASES) {
            fprintf(stderr, "Too many cases\n");
            return EXIT_FAILURE;
        }
        (void)has_single_state;
        cases[case_count++] = single;
    }

    if (!model_path || case_count == 0 || runs < 1 || warmup < 0) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    ActParams params;
    init_default_params(&params);
    if (params_path && !load_params_json(params_path, &params)) {
        fprintf(stderr, "Failed to load params JSON: %s\n", params_path);
        return EXIT_FAILURE;
    }

    struct utsname uts;
    if (uname(&uts) != 0) {
        memset(&uts, 0, sizeof(uts));
        strcpy(uts.sysname, "unknown");
    }

    long long bin_bytes = get_file_size("/proc/self/exe");
    if (bin_bytes < 0)
        bin_bytes = get_file_size(argv[0]);
    long long model_bytes = get_file_size(model_path);

    printf("ACT_E2E_META os=\"%s %s %s %s\" binary_bytes=%lld model_path=%s model_bytes=%lld runs=%d warmup=%d dead_zone=%.6f\n",
           uts.sysname, uts.nodename, uts.release, uts.machine,
           bin_bytes, model_path, model_bytes, runs, warmup, dead_zone);
    fflush(stdout);

    MemInfo mi_before;
    bool has_meminfo = read_meminfo(&mi_before);
    if (has_meminfo) {
        printf("ACT_E2E_MEM_BEFORE total_kib=%lld free_kib=%lld avail_kib=%lld cached_kib=%lld anon_kib=%lld\n",
               mi_before.mem_total_kib, mi_before.mem_free_kib, mi_before.mem_avail_kib,
               mi_before.cached_kib, mi_before.anon_kib);
        fflush(stdout);
    }

    double t_load0 = now_ms();
    if (CVI_NN_RegisterModel(model_path, &g_model) != CVI_RC_SUCCESS) {
        fprintf(stderr, "CVI_NN_RegisterModel failed: %s\n", model_path);
        return EXIT_FAILURE;
    }
    atexit(cleanup_model);

    CVI_TENSOR *inputs = NULL, *outputs = NULL;
    int32_t input_count = 0, output_count = 0;
    if (CVI_NN_GetInputOutputTensors(g_model, &inputs, &input_count,
                                     &outputs, &output_count) != CVI_RC_SUCCESS) {
        fprintf(stderr, "CVI_NN_GetInputOutputTensors failed\n");
        return EXIT_FAILURE;
    }
    CVI_TENSOR *t_image = CVI_NN_GetTensorByName("image", inputs, input_count);
    CVI_TENSOR *t_state = CVI_NN_GetTensorByName("state", inputs, input_count);
    CVI_TENSOR *t_latent = CVI_NN_GetTensorByName("latent", inputs, input_count);
    if (!t_image || !t_state || !t_latent || output_count != 1 ||
        t_image->fmt != CVI_FMT_FP32 || t_state->fmt != CVI_FMT_FP32 ||
        t_latent->fmt != CVI_FMT_FP32 || outputs->fmt != CVI_FMT_FP32 ||
        CVI_NN_TensorSize(t_image) != IMAGE_FLOATS * sizeof(float) ||
        CVI_NN_TensorSize(t_state) != STATE_FLOATS * sizeof(float) ||
        CVI_NN_TensorSize(t_latent) != LATENT_FLOATS * sizeof(float) ||
        CVI_NN_TensorSize(outputs) != ACTION_FLOATS * sizeof(float)) {
        fprintf(stderr, "Unexpected ACT tensor contract\n");
        return EXIT_FAILURE;
    }
    float *buf_image = (float *)CVI_NN_TensorPtr(t_image);
    float *buf_state = (float *)CVI_NN_TensorPtr(t_state);
    float *buf_latent = (float *)CVI_NN_TensorPtr(t_latent);
    float *buf_action = (float *)CVI_NN_TensorPtr(outputs);
    if (!buf_image || !buf_state || !buf_latent || !buf_action) {
        fprintf(stderr, "Null tensor pointer\n");
        return EXIT_FAILURE;
    }
    double load_ms = now_ms() - t_load0;
    long long ion_after_load = get_ion_bytes();
    MemInfo mi_loaded;
    bool has_mi_loaded = read_meminfo(&mi_loaded);
    if (ion_after_load >= 0) {
        printf("ACT_E2E_MODEL_LOADED load_ms=%.3f ion_bytes=%lld peak_rss_kib=%lld",
               load_ms, ion_after_load, get_peak_rss_kib());
    } else {
        printf("ACT_E2E_MODEL_LOADED load_ms=%.3f ion_bytes=unavailable peak_rss_kib=%lld",
               load_ms, get_peak_rss_kib());
    }
    if (has_meminfo && has_mi_loaded) {
        printf(" mem_avail_delta_kib=%lld mem_free_kib=%lld mem_avail_kib=%lld cached_kib=%lld",
               mi_before.mem_avail_kib - mi_loaded.mem_avail_kib,
               mi_loaded.mem_free_kib, mi_loaded.mem_avail_kib, mi_loaded.cached_kib);
    }
    printf("\n");
    fflush(stdout);

    double *fwd_times = malloc((size_t)runs * sizeof(double));
    if (!fwd_times) {
        fprintf(stderr, "Out of memory\n");
        return EXIT_FAILURE;
    }

    for (int ci = 0; ci < case_count; ++ci) {
        const InferCase *c = &cases[ci];
        double t_pre0 = now_ms();
        int src_w = 0, src_h = 0, src_ch = 0;
        uint8_t *rgb = stbi_load(c->image_path, &src_w, &src_h, &src_ch, 3);
        if (!rgb || src_w <= 0 || src_h <= 0) {
            fprintf(stderr, "Failed to decode image %s: %s\n",
                    c->image_path, stbi_failure_reason());
            free(fwd_times);
            return EXIT_FAILURE;
        }
        if (!preprocess_image_rgb_to_nchw(rgb, src_w, src_h, &params, buf_image)) {
            stbi_image_free(rgb);
            fprintf(stderr, "Image preprocessing failed for %s\n", c->image_path);
            free(fwd_times);
            return EXIT_FAILURE;
        }
        stbi_image_free(rgb);
        normalize_state(c->raw_state, &params, buf_state);
        if (c->latent_path) {
            if (!read_f32_file(c->latent_path, buf_latent, LATENT_FLOATS)) {
                fprintf(stderr, "Failed to read latent file: %s\n", c->latent_path);
                free(fwd_times);
                return EXIT_FAILURE;
            }
        } else {
            memcpy(buf_latent, params.latent, LATENT_FLOATS * sizeof(float));
        }
        double preprocess_ms = now_ms() - t_pre0;

        if (c->dump_image && !write_f32_file(c->dump_image, buf_image, IMAGE_FLOATS)) {
            fprintf(stderr, "Failed to write dump_image: %s\n", c->dump_image);
            free(fwd_times);
            return EXIT_FAILURE;
        }

        for (int w = 0; w < warmup; ++w) {
            if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                fprintf(stderr, "CVI_NN_Forward warmup failed\n");
                free(fwd_times);
                return EXIT_FAILURE;
            }
        }

        double fwd_sum = 0.0;
        for (int r = 0; r < runs; ++r) {
            double tf0 = now_ms();
            if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                fprintf(stderr, "CVI_NN_Forward failed on run %d\n", r);
                free(fwd_times);
                return EXIT_FAILURE;
            }
            double dt = now_ms() - tf0;
            fwd_times[r] = dt;
            fwd_sum += dt;
        }
        double fwd_mean_ms = fwd_sum / (double)runs;
        qsort(fwd_times, (size_t)runs, sizeof(double), cmp_double);
        double fwd_p95_ms = percentile(fwd_times, runs, 95.0);

        double t_post0 = now_ms();
        double phys[ACTION_STEPS][ACTION_DIM];
        denormalize_actions(buf_action, &params, phys);
        double left_vel = phys[0][0];
        double right_vel = phys[0][1];
        double gripper = phys[0][2];
        double turn_delta = right_vel - left_vel;
        const char *steering = (turn_delta > dead_zone) ? "LEFT" :
                               (turn_delta < -dead_zone) ? "RIGHT" : "STRAIGHT";
        double postprocess_ms = now_ms() - t_post0;
        double e2e_ms = preprocess_ms + fwd_mean_ms + postprocess_ms;

        if (c->dump_out && !write_f32_file(c->dump_out, buf_action, ACTION_FLOATS)) {
            fprintf(stderr, "Failed to write dump_out: %s\n", c->dump_out);
            free(fwd_times);
            return EXIT_FAILURE;
        }

        long long ion_now = get_ion_bytes();
        long long rss_kib = get_peak_rss_kib();
        printf("ACT_E2E_FRAME id=%s img_src=%dx%d raw_state=%.4f,%.4f norm_state=%.6f,%.6f "
               "preprocess_ms=%.3f forward_mean_ms=%.3f forward_p95_ms=%.3f postprocess_ms=%.3f e2e_ms=%.3f "
               "step0_left_vel=%.6f step0_right_vel=%.6f step0_gripper=%.6f step0_turn_delta=%+.6f steering=%s "
               "peak_rss_kib=%lld ",
               c->frame_id, src_w, src_h, c->raw_state[0], c->raw_state[1],
               buf_state[0], buf_state[1],
               preprocess_ms, fwd_mean_ms, fwd_p95_ms, postprocess_ms, e2e_ms,
               left_vel, right_vel, gripper, turn_delta, steering, rss_kib);
        if (ion_now >= 0)
            printf("ion_bytes=%lld\n", ion_now);
        else
            printf("ion_bytes=unavailable\n");
        fflush(stdout);
    }

    free(fwd_times);
    cleanup_model();
    long long ion_final = get_ion_bytes();
    MemInfo mi_after;
    bool has_mi_after = read_meminfo(&mi_after);
    if (ion_final >= 0)
        printf("ACT_E2E_DONE ion_bytes_after_cleanup=%lld peak_rss_kib=%lld", ion_final, get_peak_rss_kib());
    else
        printf("ACT_E2E_DONE ion_bytes_after_cleanup=unavailable peak_rss_kib=%lld", get_peak_rss_kib());
    if (has_meminfo && has_mi_after) {
        printf(" mem_avail_after_kib=%lld mem_avail_retained_kib=%lld cached_after_kib=%lld",
               mi_after.mem_avail_kib, mi_before.mem_avail_kib - mi_after.mem_avail_kib,
               mi_after.cached_kib);
    }
    printf("\n");
    return EXIT_SUCCESS;
}
