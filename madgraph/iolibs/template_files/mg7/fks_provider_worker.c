/* The worker process of the UMAMI libraries of the Fortran provider: fks_provider
 * started by fks_provider_umami.cpp as fks_provider worker <directory>
 * <param_card>. fks_provider.f evaluates the blocks. */
#include "fks_provider_worker.h"

/* fks_provider.f; the last argument of provider_init is the hidden length of the
 * string */
void provider_init_(const char* param_card, size_t length);
void provider_first_configuration_(const int* configuration);
void provider_worker_prepare_(const int* configuration);
void provider_worker_record_(const int* count, const int* inputs, const double* input);
void provider_worker_point_(
    const int* block,
    const int* configuration,
    const int* pair_count,
    const int* pairs,
    const double* input,
    double* output
);

static FksWorkerHeader* header;

static const double* input_row(int row) {
    return (const double*)((char*)header + FKS_WORKER_ROWS_OFFSET) +
        (size_t)row * header->control.inputs;
}

static void point(const double* input, double* output) {
    provider_worker_point_(
        &header->block,
        &header->configuration,
        &header->pair_count,
        header->pairs,
        input,
        output
    );
}

static void prepare(int command) {
    provider_worker_prepare_(&header->configuration);
    if (command == WORKER_WARM_UP) {
        /* the rows of the library stay as they are */
        double* unused = malloc((size_t)header->control.outputs * sizeof(double));
        if (!unused) {
            worker_fail("out of memory");
        }
        for (int i = 0; i < header->warm_up_calls; ++i) {
            point(header->warm_up, unused);
        }
        free(unused);
    } else if (command != WORKER_EVALUATE) {
        worker_fail("unknown command");
    } else if (header->block == FKS_VIRTUAL && header->batch) {
        const WorkerControl* control = &header->control;
        const int count = control->count - control->first;
        provider_worker_record_(&count, &control->inputs, input_row(control->first));
    }
}

static void evaluate(int row) {
    const WorkerControl* control = &header->control;
    double* output = (double*)input_row(control->capacity);
    point(input_row(row), output + (size_t)row * control->outputs);
}

/* called by the main program of fks_provider.f with a null-terminated directory */
void fks_worker_run_(
    const char* directory,
    const char* param_card,
    size_t directory_length,
    size_t param_card_length
) {
    (void)directory_length;
    header = (FksWorkerHeader*)worker_open(directory, FKS_WORKER_PROTOCOL);
    provider_init_(param_card, param_card_length);
    provider_first_configuration_(&header->first_configuration);
    exit(worker_serve(&header->control, prepare, evaluate));
}
