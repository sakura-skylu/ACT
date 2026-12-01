#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cviruntime.h>

enum { IMAGE = 0, STATE, LATENT, INPUT_COUNT, SLOT_COUNT = 2, WARMUP = 5 };
enum { IMAGE_FLOATS = 3 * 224 * 224, STATE_FLOATS = 2, LATENT_FLOATS = 32,
       ACTION_FLOATS = 8 * 3 };

typedef struct {
    float image[IMAGE_FLOATS];
    float state[STATE_FLOATS];
    float latent[LATENT_FLOATS];
} Frame;

_Static_assert(sizeof(Frame) == 602248, "Unexpected packed ACT frame layout");

typedef struct {
    sem_t free;
    sem_t ready;
    bool read_ok;
    Frame frame;
} Slot;

typedef struct {
    int fd;
    int frames;
    atomic_bool stopping;
    Slot slots[SLOT_COUNT];
} Reader;

static CVI_MODEL_HANDLE model;

static double now_ms(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1000.0 + time.tv_nsec / 1000000.0;
}

static bool read_all(int fd, void *buffer, size_t size)
{
    unsigned char *position = buffer;
    while (size) {
        ssize_t received = read(fd, position, size);
        if (received < 0 && errno == EINTR)
            continue;
        if (received <= 0)
            return false;
        position += received;
        size -= (size_t)received;
    }
    return true;
}

static void wait_slot(sem_t *semaphore)
{
    int rc;
    do {
        rc = sem_wait(semaphore);
    } while (rc && errno == EINTR);
    if (rc) {
        perror("sem_wait");
        abort();
    }
}

static void *prefetch_frames(void *argument)
{
    Reader *reader = argument;
    for (int index = 0; index < reader->frames; ++index) {
        Slot *slot = &reader->slots[index % SLOT_COUNT];
        wait_slot(&slot->free);
        if (atomic_load(&reader->stopping))
            break;
        slot->read_ok = read_all(reader->fd, &slot->frame, sizeof(slot->frame));
        sem_post(&slot->ready);
        if (!slot->read_ok)
            break;
    }
    return NULL;
}

static void cleanup_model(void)
{
    if (model)
        CVI_NN_CleanupModel(model);
}

static bool bind_tensors(CVI_TENSOR *inputs, int input_count,
                         CVI_TENSOR *outputs, int output_count,
                         void *buffers[INPUT_COUNT], float **actions)
{
    const char *names[] = {"image", "state", "latent"};
    const size_t sizes[] = {sizeof(((Frame *)0)->image), sizeof(((Frame *)0)->state),
                            sizeof(((Frame *)0)->latent)};
    if (input_count != INPUT_COUNT || output_count != 1 ||
        outputs->fmt != CVI_FMT_FP32 ||
        CVI_NN_TensorSize(outputs) != ACTION_FLOATS * sizeof(float))
        return false;
    *actions = CVI_NN_TensorPtr(outputs);
    for (int i = 0; i < INPUT_COUNT; ++i) {
        CVI_TENSOR *tensor = CVI_NN_GetTensorByName(names[i], inputs, input_count);
        if (!tensor || tensor->fmt != CVI_FMT_FP32 ||
            CVI_NN_TensorSize(tensor) != sizes[i])
            return false;
        buffers[i] = CVI_NN_TensorPtr(tensor);
        if (!buffers[i])
            return false;
    }
    return *actions != NULL;
}

static bool read_into_tensors(int fd, void *buffers[INPUT_COUNT])
{
    return read_all(fd, buffers[IMAGE], IMAGE_FLOATS * sizeof(float)) &&
           read_all(fd, buffers[STATE], STATE_FLOATS * sizeof(float)) &&
           read_all(fd, buffers[LATENT], LATENT_FLOATS * sizeof(float));
}

static void copy_into_tensors(const Frame *frame, void *buffers[INPUT_COUNT])
{
    memcpy(buffers[IMAGE], frame->image, sizeof(frame->image));
    memcpy(buffers[STATE], frame->state, sizeof(frame->state));
    memcpy(buffers[LATENT], frame->latent, sizeof(frame->latent));
}

static long long ion_bytes(void)
{
    FILE *summary = fopen("/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary", "r");
    if (!summary)
        return -1;
    char line[256];
    long long bytes = -1;
    while (fgets(line, sizeof(line), summary)) {
        const char *used = strstr(line, "used:");
        if (used && sscanf(used, "used:%lld", &bytes) == 1)
            break;
    }
    fclose(summary);
    return bytes;
}

int main(int argc, char **argv)
{
    if (argc != 6 || (strcmp(argv[1], "direct") && strcmp(argv[1], "prefetch"))) {
        fprintf(stderr, "Usage: %s direct|prefetch MODEL PACKED_INPUT OUTPUT_F32 TIMINGS_CSV\n", argv[0]);
        return EXIT_FAILURE;
    }
    bool prefetch = !strcmp(argv[1], "prefetch");
    int fd = open(argv[3], O_RDONLY);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) ||
        info.st_size <= 0 || info.st_size % (off_t)sizeof(Frame) ||
        info.st_size / (off_t)sizeof(Frame) > INT32_MAX) {
        fprintf(stderr, "Invalid packed ACT input: %s\n", argv[3]);
        return EXIT_FAILURE;
    }
    int frame_count = (int)(info.st_size / sizeof(Frame));
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    CVI_TENSOR *inputs, *outputs;
    int32_t input_count, output_count;
    void *buffers[INPUT_COUNT];
    float *actions;
    double load_start = now_ms();
    if (CVI_NN_RegisterModel(argv[2], &model) != CVI_RC_SUCCESS) {
        fprintf(stderr, "Could not register %s\n", argv[2]);
        return EXIT_FAILURE;
    }
    atexit(cleanup_model);
    if (CVI_NN_GetInputOutputTensors(model, &inputs, &input_count,
                                     &outputs, &output_count) != CVI_RC_SUCCESS ||
        !bind_tensors(inputs, input_count, outputs, output_count, buffers, &actions)) {
        fprintf(stderr, "Unexpected ACT FP32 tensor contract\n");
        return EXIT_FAILURE;
    }
    double model_load_ms = now_ms() - load_start;
    if (!read_into_tensors(fd, buffers) || lseek(fd, 0, SEEK_SET) < 0) {
        fprintf(stderr, "Could not load warmup frame\n");
        return EXIT_FAILURE;
    }
    for (int i = 0; i < WARMUP; ++i) {
        if (CVI_NN_Forward(model, inputs, input_count, outputs, output_count) != CVI_RC_SUCCESS) {
            fprintf(stderr, "TPU warmup failed\n");
            return EXIT_FAILURE;
        }
    }

    FILE *output = fopen(argv[4], "wb");
    FILE *times = fopen(argv[5], "w");
    if (!output || !times) {
        perror("open ACT benchmark output");
        return EXIT_FAILURE;
    }
    fprintf(times, "frame,input_wait_and_fill_ms,forward_ms\n");

    Reader *reader = NULL;
    pthread_t thread;
    if (prefetch) {
        reader = calloc(1, sizeof(*reader));
        if (!reader) {
            perror("allocate prefetch slots");
            return EXIT_FAILURE;
        }
        reader->fd = fd;
        reader->frames = frame_count;
        atomic_init(&reader->stopping, false);
        for (int i = 0; i < SLOT_COUNT; ++i) {
            if (sem_init(&reader->slots[i].free, 0, 1) ||
                sem_init(&reader->slots[i].ready, 0, 0)) {
                perror("initialize prefetch slots");
                return EXIT_FAILURE;
            }
        }
    }
    double batch_start = now_ms();
    if (reader) {
        int rc = pthread_create(&thread, NULL, prefetch_frames, reader);
        if (rc) {
            fprintf(stderr, "Start prefetch worker: %s\n", strerror(rc));
            return EXIT_FAILURE;
        }
    }
    int result = EXIT_SUCCESS;
    double forward_total = 0;
    double input_total = 0;
    for (int index = 0; index < frame_count; ++index) {
        double input_start = now_ms();
        bool read_ok;
        if (reader) {
            Slot *slot = &reader->slots[index % SLOT_COUNT];
            wait_slot(&slot->ready);
            read_ok = slot->read_ok;
            if (read_ok)
                copy_into_tensors(&slot->frame, buffers);
            sem_post(&slot->free);
        } else {
            read_ok = read_into_tensors(fd, buffers);
        }
        double forward_start = now_ms();
        if (!read_ok || CVI_NN_Forward(model, inputs, input_count, outputs, output_count)
                        != CVI_RC_SUCCESS) {
            fprintf(stderr, "Read or inference failed at frame %d\n", index);
            result = EXIT_FAILURE;
            break;
        }
        double forward_ms = now_ms() - forward_start;
        double input_ms = forward_start - input_start;
        forward_total += forward_ms;
        input_total += input_ms;
        for (int j = 0; j < ACTION_FLOATS; ++j) {
            if (!isfinite(actions[j])) {
                fprintf(stderr, "Nonfinite output at frame %d\n", index);
                result = EXIT_FAILURE;
                break;
            }
        }
        if (result != EXIT_SUCCESS ||
            fwrite(actions, sizeof(float), ACTION_FLOATS, output) != ACTION_FLOATS ||
            fprintf(times, "%d,%.6f,%.6f\n", index, input_ms, forward_ms) < 0) {
            result = EXIT_FAILURE;
            break;
        }
        if ((index + 1) % 100 == 0) {
            printf("progress=%d/%d\n", index + 1, frame_count);
            fflush(stdout);
        }
    }
    double batch_ms = now_ms() - batch_start;
    if (reader) {
        atomic_store(&reader->stopping, true);
        for (int i = 0; i < SLOT_COUNT; ++i)
            sem_post(&reader->slots[i].free);
        pthread_join(thread, NULL);
        for (int i = 0; i < SLOT_COUNT; ++i) {
            sem_destroy(&reader->slots[i].ready);
            sem_destroy(&reader->slots[i].free);
        }
        free(reader);
    }
    int output_status = fclose(output);
    int times_status = fclose(times);
    close(fd);
    if (result != EXIT_SUCCESS || output_status || times_status)
        return EXIT_FAILURE;

    struct rusage usage;
    long peak_rss = getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
    long long ion_used = ion_bytes();
    int cleanup_status = CVI_NN_CleanupModel(model);
    model = NULL;
    printf("frames=%d warmup=%d model_load_ms=%.6f batch_ms=%.6f "
           "mean_frame_ms=%.6f fps=%.6f input_wait_and_fill_ms=%.6f "
           "forward_mean_ms=%.6f peak_rss_kib=%ld ion_before_bytes=%lld "
           "ion_after_bytes=%lld\n",
           frame_count, WARMUP, model_load_ms, batch_ms, batch_ms / frame_count,
           frame_count * 1000.0 / batch_ms, input_total / frame_count,
           forward_total / frame_count, peak_rss, ion_used, ion_bytes());
    return cleanup_status == CVI_RC_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
