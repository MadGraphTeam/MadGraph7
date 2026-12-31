/* The interface between a worker process of the Fortran provider (fks_provider.f,
 * fks_provider_worker.c) and its UMAMI libraries (fks_provider_umami.cpp): the
 * shared memory of worker_process.h, whose rows depend on the block of a request
 * (provider_worker_point of fks_provider.f). The inputs follow this header, the
 * outputs the inputs, control.inputs and control.outputs doubles per row. */
#ifndef FKS_PROVIDER_WORKER_H
#define FKS_PROVIDER_WORKER_H 1

#include "worker_process.h"

#define FKS_WORKER_PROTOCOL 4
#define FKS_WORKER_MAX_PAIRS 128
/* 15 legs and a scale */
#define FKS_WORKER_MAX_INPUTS 61

/* the blocks, with the numbers of fks_provider.f */
enum {
    FKS_REAL = 2,
    FKS_BORN = 3,
    FKS_VIRTUAL = 5,
    FKS_EXTRA = 7,
    FKS_SCALE = 9,
    FKS_EW_SUDAKOV = 11,
    FKS_MASSES = 16
};

typedef struct {
    WorkerControl control;
    /* the FKS configuration (from 1) of the blocks that depend on none, one of the
     * flavor class of the worker */
    int first_configuration;
    /* the block of the request and its FKS configuration (from 1, 0 for none) */
    int block, configuration;
    /* the pairs of legs of the real process whose linked Born FKS_BORN gives */
    int pair_count, pairs[2 * FKS_WORKER_MAX_PAIRS];
    /* whether the rows of FKS_VIRTUAL may be evaluated together
     * (provider_worker_record), not after a crash, to find the point */
    int batch;
    /* the point of WORKER_WARM_UP and how often it is evaluated */
    int warm_up_calls;
    double warm_up[FKS_WORKER_MAX_INPUTS];
} FksWorkerHeader;

/* offset of the rows in the shared memory */
#define FKS_WORKER_ROWS_OFFSET ((sizeof(FksWorkerHeader) + 63) / 64 * 64)

#endif
