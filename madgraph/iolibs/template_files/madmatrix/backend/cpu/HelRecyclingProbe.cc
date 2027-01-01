// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// The --hel_recycling probe of a process (make HRPROBE=1 hrprobe.exe, run by
// madmatrix/hel_recycling_filter.py): the plain matrix element, whose
// initialisation evaluates the good-helicity scan and prints the helicities
// and the amplitudes that vanish (MG_HR_PROBE in SigmaKin.cc and umami.cc).
// One translation unit: a small process spends most of its compile time on the
// headers, which its files would each read again.
//==========================================================================

#include "color_sum.cc"
#include "umami.cc"

#include "CPPProcess.cc"
#include "SigmaKin.cc"

#include <iostream>

#ifndef MG_HR_PROBE
#error "HelRecyclingProbe.cc is for HRPROBE=1"
#endif

int
main( int argc, char** argv )
{
  UmamiHandle handle = nullptr;
  const UmamiStatus status = umami_initialize( &handle, argc > 1 ? argv[1] : "../../Cards/param_card.dat" );
  if( status != UMAMI_SUCCESS )
  {
    std::cerr << "ERROR! umami_initialize failed: " << (int)status << std::endl;
    return 1;
  }
  umami_free( handle );
  return 0;
}
