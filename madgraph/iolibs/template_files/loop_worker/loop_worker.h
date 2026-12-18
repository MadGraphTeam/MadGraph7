/* The interface between the MadLoop worker process (loop_worker.c) and the UMAMI
 * library that drives it (loop_umami.cpp): a shared memory block and a socket.
 *
 * The library fills `input` rows and sends one byte; the worker evaluates the rows
 * [first, count), raises `done` after each, and sends one byte back. */
#ifndef LOOP_WORKER_H
#define LOOP_WORKER_H 1

#include "loop_worker_process.h"

#define WORKER_MAGIC 0x4d4c5750
#define WORKER_PROTOCOL 2
#define WORKER_SOCKET_FD 3
#define WORKER_MEMORY_FD 4
/* exit status of a worker that was not used for WORKER_IDLE_SECONDS */
#define WORKER_EXIT_IDLE 42
#define WORKER_IDLE_SECONDS 300
/* COLLIER's cache and the helicity filter of the Born (after 20 calls) are learned
 * on the first calls and change the last digits: every worker does so on one point */
#define WORKER_WARM_UP_CALLS ( WORKER_LOOP_INDUCED ? 4 : 24 )

enum
{
  WORKER_EVALUATE = 1,
  WORKER_WARM_UP = 2
};

/* status of a point, worst last */
enum
{
  LOOP_STABLE = 0,    /* stable in double precision */
  LOOP_RESCUED = 1,   /* stable at higher precision */
  LOOP_UNCERTAIN = 2, /* accuracy not established */
  LOOP_FAILED = 3,    /* unstable at every precision, or not finite */
  LOOP_STATUS_COUNT = 4
};

/* input row: momenta (E, px, py, pz) of each leg, alpha_s, mu_r (0: sqrt(s)), and for
 * a loop-induced process the 1-based helicity to evaluate (0: all) */
#define WORKER_INPUTS ( 4 * WORKER_NEXTERNAL + 3 )

/* output row: status, accuracy, and
 * - loop-induced: |M|^2 of each helicity (not averaged over the initial ones),
 *   the weight of each diagram and of each color flow
 * - virtual: Born, finite part, single and double pole */
#define WORKER_OUT_STATUS 0
#define WORKER_OUT_ACCURACY 1
#define WORKER_OUT_VALUES 2
#if WORKER_LOOP_INDUCED
#define WORKER_OUT_AMP2 ( WORKER_OUT_VALUES + WORKER_NCOMB )
#define WORKER_OUT_JAMP2 ( WORKER_OUT_AMP2 + WORKER_NDIAGRAMS )
#define WORKER_OUTPUTS ( WORKER_OUT_JAMP2 + WORKER_NFLOWS )
#else
#define WORKER_OUTPUTS ( WORKER_OUT_VALUES + 4 )
#endif

typedef struct
{
  int magic, protocol, inputs, outputs, capacity;
  int command, first, count;
  int done;
  /* per helicity: 0 to skip it, else the 1-based helicity it is equal to */
  int helicity_map[WORKER_NCOMB];
  double masses[WORKER_NEXTERNAL];
  /* input row of the warm-up */
  double warm_up[WORKER_INPUTS];
} WorkerHeader;

/* offset of the rows in the shared memory: inputs, then outputs */
#define WORKER_ROWS_OFFSET ( ( sizeof( WorkerHeader ) + 63 ) / 64 * 64 )

#endif
