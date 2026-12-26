// Copyright (C) 2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The parameters that running.py evolves with the strong coupling, in the blocks
// the couplings of this process use (running_blocks, madmatrix/model_handling.py):
// what RunningEvolution.h evaluates them at the extra scale of each event with.
// Generated for a process whose couplings use them only.

#ifndef RUNNINGBLOCKS_H
#define RUNNINGBLOCKS_H 1

#define MADMATRIX_RUNNING_PROCESS 1

#include "Parameters.h"

namespace madmatrix
{
  namespace RunningBlocks
  {
    // The param card blocks whose scales the parameters evolve from
    constexpr int nscale = %(nscale)d;
    constexpr const char* scaleBlocks[nscale] = { %(scale_blocks)s };
    // The blocks: the number of their parameters, and their scale (in scaleBlocks)
    constexpr int nblock = %(nblock)d;
    constexpr int blockSize[nblock] = { %(block_size)s };
    constexpr int blockScale[nblock] = { %(block_scale)s };
    // Their parameters, block after block: the value at the scale of the block, and
    // the index among the parameters G2COUP takes event by event
    constexpr int nparam = %(nparam)d;
    constexpr double Parameters::*cardValue[nparam] = { %(card_value)s };
    constexpr int irunning[nparam] = { %(irunning)s };
    // M1 and M2 of the blocks, block after block, each row major: the entries that
    // are not zero, at the given parameters
    constexpr int nentry = %(nentry)d;
    inline void
    setMatrices( [[maybe_unused]] const Parameters& parameters, double* m1, double* m2 )
    {
%(entries)s
    }
  }
}

#endif // RUNNINGBLOCKS_H
