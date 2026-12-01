#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <semaphore.h>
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
#define STBI_NO_STDIO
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

typedef struct {
    int src_w;
    int src_h;
    int h_ksize;
    int v_ksize;
    int h_bounds[IMG_W * 2];
    int v_bounds[IMG_H * 2];
    int32_t *h_kk;
    int32_t *v_kk;
    uint8_t *tmp;
    uint8_t *io_buf;
    size_t io_cap;
    float lut_r[256];
    float lut_g[256];
    float lut_b[256];
    bool lut_ready;
} PreprocCache;

typedef struct {
    bool valid;
    int case_idx;
    int src_w;
    int src_h;
    double io_ms;
    double jpeg_ms;
    double decode_ms;
    double resize_norm_ms;
    float *image_f32;
    uint8_t *image_u8;
    float state[STATE_FLOATS];
    float latent[LATENT_FLOATS];
} StagedInput;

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

/* StarryOS exposes global allocator usage breakdown via /proc/meminfo2 */
static long long read_starry_dma_bytes(void)
{
    FILE *fp = fopen("/proc/meminfo2", "r");
    if (!fp)
        return -1;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    if (n == 0)
        return -1;
    buf[n] = '\0';
    const char *p = strstr(buf, "Dma:");
    if (!p)
        p = strstr(buf, "dma:");
    if (!p)
        return -1;
    p += 4;
    while (*p && isspace((unsigned char)*p))
        p++;
    char *end = NULL;
    long long val = strtoll(p, &end, 10);
    if (end == p)
        return -1;
    /* Handle optional KiB/MiB suffix if ever formatted with units */
    while (*end && isspace((unsigned char)*end))
        end++;
    if (strncmp(end, "KiB", 3) == 0 || strncmp(end, "kB", 2) == 0)
        val *= 1024;
    else if (strncmp(end, "MiB", 3) == 0 || strncmp(end, "MB", 2) == 0)
        val *= 1024 * 1024;
    return val;
}

static long long get_ion_bytes(void)
{
    static const char *paths[] = {
        "/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary",
        "/proc/ion",
    };
    for (size_t pi = 0; pi < sizeof(paths) / sizeof(paths[0]); ++pi) {
        FILE *fp = fopen(paths[pi], "r");
        if (!fp)
            continue;
        char line[256];
        long long bytes = -1;
        while (fgets(line, sizeof(line), fp)) {
            const char *used = strstr(line, "used:");
            if (used && sscanf(used, "used:%lld", &bytes) == 1)
                break;
        }
        fclose(fp);
        if (bytes >= 0)
            return bytes;
    }
    return -1;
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

static bool read_file_cached(const char *path, PreprocCache *cache, size_t *out_len)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > 16 * 1024 * 1024) {
        close(fd);
        return false;
    }
    size_t sz = (size_t)st.st_size;
    if (cache->io_cap < sz) {
        size_t new_cap = sz < 65536 ? 65536 : sz;
        uint8_t *nb = realloc(cache->io_buf, new_cap);
        if (!nb) {
            close(fd);
            return false;
        }
        cache->io_buf = nb;
        cache->io_cap = new_cap;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, cache->io_buf + got, sz - got);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        got += (size_t)n;
    }
    close(fd);
    if (got != sz)
        return false;
    *out_len = got;
    return true;
}

static bool read_f32_file(const char *path, float *dst, size_t count)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return false;
    size_t want = count * sizeof(float);
    size_t got = 0;
    uint8_t *p = (uint8_t *)dst;
    while (got < want) {
        ssize_t n = read(fd, p + got, want - got);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        got += (size_t)n;
    }
    close(fd);
    return got == want;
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
 * using Q15 fixed-point weights + precomputed 256-entry ImageNet LUT.
 * Reusable cache eliminates per-frame malloc/free and kernel recomputation,
 * while specialized count=2/3/4 row-order loops keep C906 L1D sequential.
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

static void preproc_cache_init(PreprocCache *cache, const ActParams *params)
{
    memset(cache, 0, sizeof(*cache));
    const double inv255 = 1.0 / 255.0;
    for (int v = 0; v < 256; ++v) {
        double fv = (double)v * inv255;
        cache->lut_r[v] = (float)((fv - params->image_mean[0]) / params->image_std[0]);
        cache->lut_g[v] = (float)((fv - params->image_mean[1]) / params->image_std[1]);
        cache->lut_b[v] = (float)((fv - params->image_mean[2]) / params->image_std[2]);
    }
    cache->lut_ready = true;
}

static void preproc_cache_free(PreprocCache *cache)
{
    free(cache->h_kk);
    free(cache->v_kk);
    free(cache->tmp);
    free(cache->io_buf);
    cache->h_kk = NULL;
    cache->v_kk = NULL;
    cache->tmp = NULL;
    cache->io_buf = NULL;
    cache->io_cap = 0;
    cache->src_w = 0;
    cache->src_h = 0;
}

static bool preproc_cache_prepare(PreprocCache *cache, int src_w, int src_h)
{
    if (cache->src_w == src_w && cache->src_h == src_h &&
        cache->h_kk && cache->v_kk && cache->tmp) {
        return true;
    }

    double h_scale = (double)src_w / (double)IMG_W;
    double v_scale = (double)src_h / (double)IMG_H;
    int h_kmax = (int)ceil(h_scale < 1.0 ? 1.0 : h_scale) * 2 + 1;
    int v_kmax = (int)ceil(v_scale < 1.0 ? 1.0 : v_scale) * 2 + 1;
    if (h_kmax > 32 || v_kmax > 32)
        return false;

    free(cache->h_kk);
    free(cache->v_kk);
    free(cache->tmp);
    cache->h_kk = malloc((size_t)IMG_W * (size_t)h_kmax * sizeof(int32_t));
    cache->v_kk = malloc((size_t)IMG_H * (size_t)v_kmax * sizeof(int32_t));
    cache->tmp = malloc((size_t)src_h * (size_t)IMG_W * 3);
    if (!cache->h_kk || !cache->v_kk || !cache->tmp) {
        preproc_cache_free(cache);
        return false;
    }

    compute_bilinear_coeffs_q15(src_w, IMG_W, cache->h_bounds, cache->h_kk, &cache->h_ksize);
    compute_bilinear_coeffs_q15(src_h, IMG_H, cache->v_bounds, cache->v_kk, &cache->v_ksize);
    cache->src_w = src_w;
    cache->src_h = src_h;
    return true;
}

static inline uint8_t clamp_q15_u8(int32_t v)
{
    int32_t iv = (v + 16384) >> 15;
    if ((uint32_t)iv > 255u)
        return iv < 0 ? 0 : 255;
    return (uint8_t)iv;
}

static void resize_pass1_horizontal(const uint8_t * restrict rgb, int src_w, int src_h,
                                    const PreprocCache * restrict cache,
                                    uint8_t * restrict tmp)
{
    const int h_ksize = cache->h_ksize;
    const int * restrict h_bounds = cache->h_bounds;
    const int32_t * restrict h_kk = cache->h_kk;
    const size_t src_stride = (size_t)src_w * 3;
    const size_t dst_stride = (size_t)IMG_W * 3;

    for (int y = 0; y < src_h; ++y) {
        const uint8_t * restrict src_row = rgb + (size_t)y * src_stride;
        uint8_t * restrict dst_row = tmp + (size_t)y * dst_stride;
        for (int x = 0; x < IMG_W; ++x) {
            int xmin = h_bounds[x * 2 + 0];
            int count = h_bounds[x * 2 + 1];
            const int32_t * restrict k = h_kk + x * h_ksize;
            const uint8_t * restrict px = src_row + (size_t)xmin * 3;
            int32_t r, g, b;
            if (count == 3) {
                int32_t w0 = k[0], w1 = k[1], w2 = k[2];
                r = px[0] * w0 + px[3] * w1 + px[6] * w2;
                g = px[1] * w0 + px[4] * w1 + px[7] * w2;
                b = px[2] * w0 + px[5] * w1 + px[8] * w2;
            } else if (count == 4) {
                int32_t w0 = k[0], w1 = k[1], w2 = k[2], w3 = k[3];
                r = px[0] * w0 + px[3] * w1 + px[6] * w2 + px[9] * w3;
                g = px[1] * w0 + px[4] * w1 + px[7] * w2 + px[10] * w3;
                b = px[2] * w0 + px[5] * w1 + px[8] * w2 + px[11] * w3;
            } else {
                r = g = b = 0;
                for (int i = 0; i < count; ++i, px += 3) {
                    int32_t w = k[i];
                    r += px[0] * w;
                    g += px[1] * w;
                    b += px[2] * w;
                }
            }
            dst_row[x * 3 + 0] = clamp_q15_u8(r);
            dst_row[x * 3 + 1] = clamp_q15_u8(g);
            dst_row[x * 3 + 2] = clamp_q15_u8(b);
        }
    }
}

static bool preprocess_image_rgb_to_nchw_cached(const uint8_t * restrict rgb, int src_w, int src_h,
                                                PreprocCache * restrict cache,
                                                float * restrict dst_nchw)
{
    if (!preproc_cache_prepare(cache, src_w, src_h))
        return false;

    resize_pass1_horizontal(rgb, src_w, src_h, cache, cache->tmp);

    /* Pass 2: row-major vertical resize + ImageNet LUT normalize into cached NCHW */
    const size_t plane = (size_t)IMG_H * (size_t)IMG_W;
    float * restrict plane_r = dst_nchw;
    float * restrict plane_g = dst_nchw + plane;
    float * restrict plane_b = dst_nchw + 2 * plane;
    const float * restrict lut_r = cache->lut_r;
    const float * restrict lut_g = cache->lut_g;
    const float * restrict lut_b = cache->lut_b;
    const size_t stride = (size_t)IMG_W * 3;
    const int v_ksize = cache->v_ksize;
    const uint8_t * restrict tmp = cache->tmp;

    for (int y = 0; y < IMG_H; ++y) {
        int ymin = cache->v_bounds[y * 2 + 0];
        int count = cache->v_bounds[y * 2 + 1];
        const int32_t * restrict k = cache->v_kk + y * v_ksize;
        float * restrict out_r = plane_r + (size_t)y * (size_t)IMG_W;
        float * restrict out_g = plane_g + (size_t)y * (size_t)IMG_W;
        float * restrict out_b = plane_b + (size_t)y * (size_t)IMG_W;

        if (count == 2) {
            int32_t w0 = k[0], w1 = k[1];
            const uint8_t * restrict r0 = tmp + (size_t)ymin * stride;
            const uint8_t * restrict r1 = r0 + stride;
            for (int x = 0; x < IMG_W; ++x, r0 += 3, r1 += 3) {
                out_r[x] = lut_r[clamp_q15_u8(r0[0] * w0 + r1[0] * w1)];
                out_g[x] = lut_g[clamp_q15_u8(r0[1] * w0 + r1[1] * w1)];
                out_b[x] = lut_b[clamp_q15_u8(r0[2] * w0 + r1[2] * w1)];
            }
        } else if (count == 3) {
            int32_t w0 = k[0], w1 = k[1], w2 = k[2];
            const uint8_t * restrict r0 = tmp + (size_t)ymin * stride;
            const uint8_t * restrict r1 = r0 + stride;
            const uint8_t * restrict r2 = r1 + stride;
            for (int x = 0; x < IMG_W; ++x, r0 += 3, r1 += 3, r2 += 3) {
                out_r[x] = lut_r[clamp_q15_u8(r0[0] * w0 + r1[0] * w1 + r2[0] * w2)];
                out_g[x] = lut_g[clamp_q15_u8(r0[1] * w0 + r1[1] * w1 + r2[1] * w2)];
                out_b[x] = lut_b[clamp_q15_u8(r0[2] * w0 + r1[2] * w1 + r2[2] * w2)];
            }
        } else {
            for (int x = 0; x < IMG_W; ++x) {
                int32_t r = 0, g = 0, b = 0;
                const uint8_t *px = tmp + (size_t)ymin * stride + (size_t)x * 3;
                for (int i = 0; i < count; ++i, px += stride) {
                    int32_t w = k[i];
                    r += px[0] * w;
                    g += px[1] * w;
                    b += px[2] * w;
                }
                out_r[x] = lut_r[clamp_q15_u8(r)];
                out_g[x] = lut_g[clamp_q15_u8(g)];
                out_b[x] = lut_b[clamp_q15_u8(b)];
            }
        }
    }
    return true;
}

static bool preprocess_image_rgb_to_u8_cached(const uint8_t * restrict rgb, int src_w, int src_h,
                                              PreprocCache * restrict cache,
                                              bool planar,
                                              uint8_t * restrict dst_u8)
{
    if (!preproc_cache_prepare(cache, src_w, src_h))
        return false;

    resize_pass1_horizontal(rgb, src_w, src_h, cache, cache->tmp);

    const size_t plane = (size_t)IMG_H * (size_t)IMG_W;
    const size_t stride = (size_t)IMG_W * 3;
    const int v_ksize = cache->v_ksize;
    const uint8_t * restrict tmp = cache->tmp;

    for (int y = 0; y < IMG_H; ++y) {
        int ymin = cache->v_bounds[y * 2 + 0];
        int count = cache->v_bounds[y * 2 + 1];
        const int32_t * restrict k = cache->v_kk + y * v_ksize;
        uint8_t * restrict out_r = planar ? (dst_u8 + (size_t)y * IMG_W) : NULL;
        uint8_t * restrict out_g = planar ? (dst_u8 + plane + (size_t)y * IMG_W) : NULL;
        uint8_t * restrict out_b = planar ? (dst_u8 + 2 * plane + (size_t)y * IMG_W) : NULL;
        uint8_t * restrict out_pk = planar ? NULL : (dst_u8 + (size_t)y * stride);

        if (!planar && count == 2) {
            int32_t w0 = k[0], w1 = k[1];
            const uint8_t * restrict r0 = tmp + (size_t)ymin * stride;
            const uint8_t * restrict r1 = r0 + stride;
            uint8_t * restrict dst = out_pk;
            for (int x = 0; x < IMG_W; ++x, r0 += 3, r1 += 3, dst += 3) {
                dst[0] = clamp_q15_u8(r0[0] * w0 + r1[0] * w1);
                dst[1] = clamp_q15_u8(r0[1] * w0 + r1[1] * w1);
                dst[2] = clamp_q15_u8(r0[2] * w0 + r1[2] * w1);
            }
            continue;
        } else if (!planar && count == 3) {
            int32_t w0 = k[0], w1 = k[1], w2 = k[2];
            const uint8_t * restrict r0 = tmp + (size_t)ymin * stride;
            const uint8_t * restrict r1 = r0 + stride;
            const uint8_t * restrict r2 = r1 + stride;
            uint8_t * restrict dst = out_pk;
            for (int x = 0; x < IMG_W; ++x, r0 += 3, r1 += 3, r2 += 3, dst += 3) {
                dst[0] = clamp_q15_u8(r0[0] * w0 + r1[0] * w1 + r2[0] * w2);
                dst[1] = clamp_q15_u8(r0[1] * w0 + r1[1] * w1 + r2[1] * w2);
                dst[2] = clamp_q15_u8(r0[2] * w0 + r1[2] * w1 + r2[2] * w2);
            }
            continue;
        }

        for (int x = 0; x < IMG_W; ++x) {
            int32_t r = 0, g = 0, b = 0;
            const uint8_t *px = tmp + (size_t)ymin * stride + (size_t)x * 3;
            for (int i = 0; i < count; ++i, px += stride) {
                int32_t w = k[i];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            uint8_t ur = clamp_q15_u8(r);
            uint8_t ug = clamp_q15_u8(g);
            uint8_t ub = clamp_q15_u8(b);
            if (planar) {
                out_r[x] = ur;
                out_g[x] = ug;
                out_b[x] = ub;
            } else {
                out_pk[x * 3 + 0] = ur;
                out_pk[x * 3 + 1] = ug;
                out_pk[x * 3 + 2] = ub;
            }
        }
    }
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

static bool stage_case_input(const InferCase *c, int case_idx,
                             const ActParams *params, PreprocCache *cache,
                             bool img_is_u8, bool img_u8_planar,
                             StagedInput *out)
{
    out->valid = false;
    out->case_idx = case_idx;

    double t0 = now_ms();
    size_t jpeg_len = 0;
    if (!read_file_cached(c->image_path, cache, &jpeg_len)) {
        fprintf(stderr, "Failed to read image file %s\n", c->image_path);
        return false;
    }
    double t_io = now_ms();
    int src_w = 0, src_h = 0, src_ch = 0;
    uint8_t *rgb = stbi_load_from_memory(cache->io_buf, (int)jpeg_len, &src_w, &src_h, &src_ch, 3);
    double t1 = now_ms();
    if (!rgb || src_w <= 0 || src_h <= 0) {
        fprintf(stderr, "Failed to decode image %s: %s\n",
                c->image_path, stbi_failure_reason());
        return false;
    }

    bool ok;
    if (img_is_u8) {
        ok = preprocess_image_rgb_to_u8_cached(rgb, src_w, src_h, cache, img_u8_planar, out->image_u8);
    } else {
        ok = preprocess_image_rgb_to_nchw_cached(rgb, src_w, src_h, cache, out->image_f32);
    }
    stbi_image_free(rgb);
    if (!ok) {
        fprintf(stderr, "Image preprocessing failed for %s\n", c->image_path);
        return false;
    }
    normalize_state(c->raw_state, params, out->state);
    if (c->latent_path) {
        if (!read_f32_file(c->latent_path, out->latent, LATENT_FLOATS)) {
            fprintf(stderr, "Failed to read latent file: %s\n", c->latent_path);
            return false;
        }
    } else {
        memcpy(out->latent, params->latent, LATENT_FLOATS * sizeof(float));
    }
    double t2 = now_ms();

    out->src_w = src_w;
    out->src_h = src_h;
    out->io_ms = t_io - t0;
    out->jpeg_ms = t1 - t_io;
    out->decode_ms = t1 - t0;
    out->resize_norm_ms = t2 - t1;
    out->valid = true;
    return true;
}

/* Producer thread context for --pipeline-mt (2-slot double-buffered CPU/TPU overlap) */
typedef struct {
    const InferCase *cases;
    int case_count;
    int total_frames;
    const ActParams *params;
    PreprocCache *cache;
    bool img_is_u8;
    bool img_u8_planar;
    StagedInput slots[2];
    sem_t free_sem[2];
    sem_t ready_sem[2];
    bool abort_flag;
} MtPipelineCtx;

static void sem_wait_retry(sem_t *s)
{
    while (sem_wait(s) != 0 && errno == EINTR) {}
}

static void *mt_preprocess_worker(void *arg)
{
    MtPipelineCtx *ctx = (MtPipelineCtx *)arg;
    for (int step = 0; step < ctx->total_frames; ++step) {
        int slot_id = step & 1;
        sem_wait_retry(&ctx->free_sem[slot_id]);
        if (ctx->abort_flag)
            break;
        int ci = step % ctx->case_count;
        bool ok = stage_case_input(&ctx->cases[ci], ci, ctx->params, ctx->cache,
                                   ctx->img_is_u8, ctx->img_u8_planar, &ctx->slots[slot_id]);
        ctx->slots[slot_id].valid = ok;
        sem_post(&ctx->ready_sem[slot_id]);
        if (!ok)
            break;
    }
    return NULL;
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s --model MODEL.cvimodel [--params reference_params.json]\n"
            "     [--runs N] [--warmup W] [--dead-zone TAU]\n"
            "     [--pipeline] [--repeat R]\n"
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
    int repeat = 1;
    double dead_zone = 0.005;
    bool use_pipeline = false;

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
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--dead-zone") && i + 1 < argc) {
            dead_zone = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--pipeline") || !strcmp(argv[i], "--pipeline-mt")) {
            use_pipeline = true;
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

    if (!model_path || case_count == 0 || runs < 1 || warmup < 0 || repeat < 1) {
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

    long long bin_bytes = get_file_size(argv[0]);
    if (bin_bytes < 0)
        bin_bytes = get_file_size("/proc/self/exe");
    long long model_bytes = get_file_size(model_path);

    printf("ACT_E2E_META os=\"%s %s %s %s\" binary_bytes=%lld model_path=%s model_bytes=%lld "
           "runs=%d warmup=%d repeat=%d pipeline=%s dead_zone=%.6f\n",
           uts.sysname, uts.nodename, uts.release, uts.machine,
           bin_bytes, model_path, model_bytes, runs, warmup, repeat,
           use_pipeline ? "mt" : "serial",
           dead_zone);
    fflush(stdout);

    MemInfo mi_before;
    bool has_meminfo = read_meminfo(&mi_before);
    long long dma_before = read_starry_dma_bytes();
    if (has_meminfo) {
        printf("ACT_E2E_MEM_BEFORE total_kib=%lld free_kib=%lld avail_kib=%lld cached_kib=%lld anon_kib=%lld",
               mi_before.mem_total_kib, mi_before.mem_free_kib, mi_before.mem_avail_kib,
               mi_before.cached_kib, mi_before.anon_kib);
        if (dma_before >= 0)
            printf(" starry_dma_bytes=%lld", dma_before);
        printf("\n");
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
    if (!t_image)
        t_image = CVI_NN_GetTensorByName("image_raw", inputs, input_count);
    CVI_TENSOR *t_state = CVI_NN_GetTensorByName("state", inputs, input_count);
    CVI_TENSOR *t_latent = CVI_NN_GetTensorByName("latent", inputs, input_count);
    if (!t_image || !t_state || !t_latent || output_count != 1 ||
        t_state->fmt != CVI_FMT_FP32 || t_latent->fmt != CVI_FMT_FP32 ||
        outputs->fmt != CVI_FMT_FP32 ||
        CVI_NN_TensorSize(t_state) != STATE_FLOATS * sizeof(float) ||
        CVI_NN_TensorSize(t_latent) != LATENT_FLOATS * sizeof(float) ||
        CVI_NN_TensorSize(outputs) != ACTION_FLOATS * sizeof(float)) {
        fprintf(stderr, "Unexpected ACT state/latent/output tensor contract\n");
        return EXIT_FAILURE;
    }

    bool img_is_u8 = false;
    bool img_u8_planar = false;
    if (t_image->fmt == CVI_FMT_FP32 && CVI_NN_TensorSize(t_image) == IMAGE_FLOATS * sizeof(float)) {
        img_is_u8 = false;
    } else if (t_image->fmt == CVI_FMT_UINT8 && CVI_NN_TensorSize(t_image) == IMAGE_FLOATS) {
        img_is_u8 = true;
        img_u8_planar = (t_image->pixel_format == CVI_NN_PIXEL_RGB_PLANAR ||
                         t_image->pixel_format == CVI_NN_PIXEL_BGR_PLANAR ||
                         t_image->pixel_format == CVI_NN_PIXEL_PLANAR ||
                         (t_image->shape.dim_size == 4 && t_image->shape.dim[1] == 3));
    } else {
        fprintf(stderr, "Unexpected image tensor fmt=%d size=%zu\n",
                (int)t_image->fmt, CVI_NN_TensorSize(t_image));
        return EXIT_FAILURE;
    }

    void *buf_image_raw = CVI_NN_TensorPtr(t_image);
    float *buf_state = (float *)CVI_NN_TensorPtr(t_state);
    float *buf_latent = (float *)CVI_NN_TensorPtr(t_latent);
    float *buf_action = (float *)CVI_NN_TensorPtr(outputs);
    if (!buf_image_raw || !buf_state || !buf_latent || !buf_action) {
        fprintf(stderr, "Null tensor pointer\n");
        return EXIT_FAILURE;
    }
    const size_t img_bytes = CVI_NN_TensorSize(t_image);

    double load_ms = now_ms() - t_load0;
    long long ion_after_load = get_ion_bytes();
    long long dma_loaded = read_starry_dma_bytes();
    MemInfo mi_loaded;
    bool has_mi_loaded = read_meminfo(&mi_loaded);
    if (ion_after_load >= 0) {
        printf("ACT_E2E_MODEL_LOADED load_ms=%.3f ion_bytes=%lld peak_rss_kib=%lld img_fmt=%s",
               load_ms, ion_after_load, get_peak_rss_kib(), img_is_u8 ? "uint8" : "fp32");
    } else {
        printf("ACT_E2E_MODEL_LOADED load_ms=%.3f ion_bytes=unavailable peak_rss_kib=%lld img_fmt=%s",
               load_ms, get_peak_rss_kib(), img_is_u8 ? "uint8" : "fp32");
    }
    if (has_meminfo && has_mi_loaded) {
        printf(" mem_avail_delta_kib=%lld mem_free_kib=%lld mem_avail_kib=%lld cached_kib=%lld",
               mi_before.mem_avail_kib - mi_loaded.mem_avail_kib,
               mi_loaded.mem_free_kib, mi_loaded.mem_avail_kib, mi_loaded.cached_kib);
    }
    if (dma_loaded >= 0) {
        printf(" starry_dma_bytes=%lld", dma_loaded);
        if (dma_before >= 0)
            printf(" starry_dma_delta_bytes=%lld", dma_loaded - dma_before);
    }
    printf("\n");
    fflush(stdout);

    PreprocCache cache;
    preproc_cache_init(&cache, &params);

    if (!use_pipeline) {
        /* Standard serial mode: per-frame detailed metrics + repeated forward timing */
        double *fwd_times = malloc((size_t)runs * sizeof(double));
        void *stage_img = malloc(img_bytes);
        if (!fwd_times || !stage_img) {
            fprintf(stderr, "Out of memory\n");
            free(fwd_times);
            free(stage_img);
            preproc_cache_free(&cache);
            return EXIT_FAILURE;
        }
        StagedInput staged;
        memset(&staged, 0, sizeof(staged));
        staged.image_f32 = img_is_u8 ? NULL : (float *)stage_img;
        staged.image_u8 = img_is_u8 ? (uint8_t *)stage_img : NULL;

        for (int rep = 0; rep < repeat; ++rep) {
            for (int ci = 0; ci < case_count; ++ci) {
                const InferCase *c = &cases[ci];
                if (!stage_case_input(c, ci, &params, &cache, img_is_u8, img_u8_planar, &staged)) {
                    free(fwd_times);
                    free(stage_img);
                    preproc_cache_free(&cache);
                    return EXIT_FAILURE;
                }
                double t_cp0 = now_ms();
                memcpy(buf_image_raw, stage_img, img_bytes);
                memcpy(buf_state, staged.state, sizeof(staged.state));
                memcpy(buf_latent, staged.latent, sizeof(staged.latent));
                double copy_in_ms = now_ms() - t_cp0;
                double preprocess_ms = staged.decode_ms + staged.resize_norm_ms + copy_in_ms;

                if (rep == 0 && c->dump_image && !img_is_u8 &&
                    !write_f32_file(c->dump_image, staged.image_f32, IMAGE_FLOATS)) {
                    fprintf(stderr, "Failed to write dump_image: %s\n", c->dump_image);
                    free(fwd_times);
                    free(stage_img);
                    preproc_cache_free(&cache);
                    return EXIT_FAILURE;
                }

                for (int w = 0; w < warmup; ++w) {
                    if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                        fprintf(stderr, "CVI_NN_Forward warmup failed\n");
                        free(fwd_times);
                        free(stage_img);
                        preproc_cache_free(&cache);
                        return EXIT_FAILURE;
                    }
                }

                double fwd_sum = 0.0;
                for (int r = 0; r < runs; ++r) {
                    double tf0 = now_ms();
                    if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                        fprintf(stderr, "CVI_NN_Forward failed on run %d\n", r);
                        free(fwd_times);
                        free(stage_img);
                        preproc_cache_free(&cache);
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
                float local_action[ACTION_FLOATS];
                memcpy(local_action, buf_action, sizeof(local_action));
                double phys[ACTION_STEPS][ACTION_DIM];
                denormalize_actions(local_action, &params, phys);
                double left_vel = phys[0][0];
                double right_vel = phys[0][1];
                double gripper = phys[0][2];
                double turn_delta = right_vel - left_vel;
                const char *steering = (turn_delta > dead_zone) ? "LEFT" :
                                       (turn_delta < -dead_zone) ? "RIGHT" : "STRAIGHT";
                double postprocess_ms = now_ms() - t_post0;
                double e2e_ms = preprocess_ms + fwd_mean_ms + postprocess_ms;

                if (rep == 0 && c->dump_out &&
                    !write_f32_file(c->dump_out, local_action, ACTION_FLOATS)) {
                    fprintf(stderr, "Failed to write dump_out: %s\n", c->dump_out);
                    free(fwd_times);
                    free(stage_img);
                    preproc_cache_free(&cache);
                    return EXIT_FAILURE;
                }

                long long ion_now = get_ion_bytes();
                long long rss_kib = get_peak_rss_kib();
                printf("ACT_E2E_FRAME id=%s img_src=%dx%d raw_state=%.4f,%.4f norm_state=%.6f,%.6f "
                       "io_ms=%.3f jpeg_ms=%.3f decode_ms=%.3f resize_norm_ms=%.3f copy_in_ms=%.3f preprocess_ms=%.3f "
                       "forward_mean_ms=%.3f forward_p95_ms=%.3f postprocess_ms=%.3f e2e_ms=%.3f "
                       "step0_left_vel=%.6f step0_right_vel=%.6f step0_gripper=%.6f step0_turn_delta=%+.6f steering=%s "
                       "peak_rss_kib=%lld ",
                       c->frame_id, staged.src_w, staged.src_h, c->raw_state[0], c->raw_state[1],
                       staged.state[0], staged.state[1],
                       staged.io_ms, staged.jpeg_ms, staged.decode_ms, staged.resize_norm_ms, copy_in_ms, preprocess_ms,
                       fwd_mean_ms, fwd_p95_ms, postprocess_ms, e2e_ms,
                       left_vel, right_vel, gripper, turn_delta, steering, rss_kib);
                if (ion_now >= 0)
                    printf("ion_bytes=%lld\n", ion_now);
                else
                    printf("ion_bytes=unavailable\n");
                fflush(stdout);
            }
        }
        free(fwd_times);
        free(stage_img);
    } else {
        /* Multi-threaded 2-slot double-buffered overlap: worker preprocesses frame i+1 while main blocks in CVI_NN_Forward(i) */
        int total_frames = case_count * repeat;
        void *stage_img[2] = {malloc(img_bytes), malloc(img_bytes)};
        double *frame_ms = malloc((size_t)total_frames * sizeof(double));
        if (!stage_img[0] || !stage_img[1] || !frame_ms) {
            fprintf(stderr, "Out of memory\n");
            free(stage_img[0]);
            free(stage_img[1]);
            free(frame_ms);
            preproc_cache_free(&cache);
            return EXIT_FAILURE;
        }
        MtPipelineCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.cases = cases;
        ctx.case_count = case_count;
        ctx.total_frames = total_frames;
        ctx.params = &params;
        ctx.cache = &cache;
        ctx.img_is_u8 = img_is_u8;
        ctx.img_u8_planar = img_u8_planar;
        for (int s = 0; s < 2; ++s) {
            ctx.slots[s].image_f32 = img_is_u8 ? NULL : (float *)stage_img[s];
            ctx.slots[s].image_u8 = img_is_u8 ? (uint8_t *)stage_img[s] : NULL;
            sem_init(&ctx.free_sem[s], 0, 1);
            sem_init(&ctx.ready_sem[s], 0, 0);
        }

        /* Warmup */
        if (!stage_case_input(&cases[0], 0, &params, &cache, img_is_u8, img_u8_planar, &ctx.slots[0])) {
            free(stage_img[0]);
            free(stage_img[1]);
            free(frame_ms);
            preproc_cache_free(&cache);
            return EXIT_FAILURE;
        }
        memcpy(buf_image_raw, stage_img[0], img_bytes);
        memcpy(buf_state, ctx.slots[0].state, sizeof(ctx.slots[0].state));
        memcpy(buf_latent, ctx.slots[0].latent, sizeof(ctx.slots[0].latent));
        for (int w = 0; w < warmup; ++w) {
            if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                fprintf(stderr, "Warmup failed\n");
                free(stage_img[0]);
                free(stage_img[1]);
                free(frame_ms);
                preproc_cache_free(&cache);
                return EXIT_FAILURE;
            }
        }

        pthread_t worker;
        double pipe_t0 = now_ms();
        if (pthread_create(&worker, NULL, mt_preprocess_worker, &ctx) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            free(stage_img[0]);
            free(stage_img[1]);
            free(frame_ms);
            preproc_cache_free(&cache);
            return EXIT_FAILURE;
        }

        double sum_wait_pre = 0.0, sum_copy = 0.0, sum_fwd = 0.0;
        bool ok = true;
        for (int step = 0; step < total_frames; ++step) {
            double fs0 = now_ms();
            int slot_id = step & 1;
            double tw0 = now_ms();
            sem_wait_retry(&ctx.ready_sem[slot_id]);
            sum_wait_pre += now_ms() - tw0;
            if (!ctx.slots[slot_id].valid) {
                ok = false;
                break;
            }
            const InferCase *c = &cases[ctx.slots[slot_id].case_idx];
            double tc0 = now_ms();
            memcpy(buf_image_raw, stage_img[slot_id], img_bytes);
            memcpy(buf_state, ctx.slots[slot_id].state, sizeof(ctx.slots[slot_id].state));
            memcpy(buf_latent, ctx.slots[slot_id].latent, sizeof(ctx.slots[slot_id].latent));
            sum_copy += now_ms() - tc0;
            /* Release slot immediately so worker preprocesses step+1 during TPU forward! */
            sem_post(&ctx.free_sem[slot_id]);

            double tf0 = now_ms();
            if (CVI_NN_Forward(g_model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
                fprintf(stderr, "CVI_NN_Forward failed at step %d\n", step);
                ok = false;
                break;
            }
            sum_fwd += now_ms() - tf0;

            float local_action[ACTION_FLOATS];
            memcpy(local_action, buf_action, sizeof(local_action));
            double phys[ACTION_STEPS][ACTION_DIM];
            denormalize_actions(local_action, &params, phys);
            double turn_delta = phys[0][1] - phys[0][0];
            const char *steering = (turn_delta > dead_zone) ? "LEFT" :
                                   (turn_delta < -dead_zone) ? "RIGHT" : "STRAIGHT";
            if (step < case_count && c->dump_out &&
                !write_f32_file(c->dump_out, local_action, ACTION_FLOATS)) {
                ok = false;
                break;
            }
            frame_ms[step] = now_ms() - fs0;
            if (step < case_count) {
                printf("ACT_E2E_PIPE_SAMPLE step=%d id=%s step0_turn_delta=%+.6f steering=%s step_ms=%.3f\n",
                       step, c->frame_id, turn_delta, steering, frame_ms[step]);
            }
        }
        double total_ms = now_ms() - pipe_t0;
        ctx.abort_flag = true;
        sem_post(&ctx.free_sem[0]);
        sem_post(&ctx.free_sem[1]);
        pthread_join(worker, NULL);
        for (int s = 0; s < 2; ++s) {
            sem_destroy(&ctx.free_sem[s]);
            sem_destroy(&ctx.ready_sem[s]);
        }
        if (!ok) {
            free(stage_img[0]);
            free(stage_img[1]);
            free(frame_ms);
            preproc_cache_free(&cache);
            return EXIT_FAILURE;
        }
        qsort(frame_ms, (size_t)total_frames, sizeof(double), cmp_double);
        printf("ACT_E2E_PIPELINE mode=mt frames=%d total_ms=%.3f mean_frame_ms=%.3f fps=%.2f "
               "p50_ms=%.3f p95_ms=%.3f mean_wait_pre_ms=%.3f mean_copy_ms=%.3f mean_fwd_ms=%.3f\n",
               total_frames, total_ms, total_ms / total_frames, total_frames * 1000.0 / total_ms,
               percentile(frame_ms, total_frames, 50.0), percentile(frame_ms, total_frames, 95.0),
               sum_wait_pre / total_frames, sum_copy / total_frames, sum_fwd / total_frames);
        fflush(stdout);
        free(stage_img[0]);
        free(stage_img[1]);
        free(frame_ms);
    }

    preproc_cache_free(&cache);
    cleanup_model();
    long long ion_final = get_ion_bytes();
    long long dma_after = read_starry_dma_bytes();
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
    if (dma_after >= 0) {
        printf(" starry_dma_after_bytes=%lld", dma_after);
        if (dma_before >= 0)
            printf(" starry_dma_retained_bytes=%lld", dma_after - dma_before);
    }
    printf("\n");
    return EXIT_SUCCESS;
}
