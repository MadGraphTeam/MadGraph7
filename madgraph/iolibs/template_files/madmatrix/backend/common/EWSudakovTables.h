// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// The types of the tables of EWSudakovData.h, which madmatrix/nlo_ewsudakov.py
// writes and EWSudakov.cc reads.

#ifndef MADMATRIX_EWSUDAKOVTABLES_H
#define MADMATRIX_EWSUDAKOVTABLES_H 1

#include "EWSudakovUnit.h"
#include "Parameters.h"

namespace madmatrix
{
  namespace EWSudakovData
  {
    // A contribution to a squared order: the amplitude order of an amplitude and
    // that of the base amplitude it interferes with (the conjugate one)
    struct OrderPair
    {
      int order;
      int baseOrder;
    };

    // count entries of an array, from first on
    struct Range
    {
      int first;
      int count;
    };

    // A base amplitude: the Born, or the Born with longitudinal W and Z bosons
    // replaced by their Goldstone bosons
    struct Base
    {
      EWSudakovUnitFactory make; // nullptr: the Born, which is the library itself
      unsigned int legs;         // the replaced legs: bit k is leg k, counted from 0
      int ncolor;
      int norders;               // amplitude orders
      int colour;                // its colour matrix, ncolor x ncolor, from this entry of colour[] on
      Range lo1;                 // the pairs of amplitude orders of LO1, and of LO2: of orderPairs[]
      Range lo2;
    };

    // A change of the masses of one or two external legs, counted from 1 (0: none)
    struct Move
    {
      int nlegs;
      int legs[2];
      fpmodel Parameters::*from[2];
      fpmodel Parameters::*to[2];
    };

    // A partner amplitude: a base amplitude with one or two legs replaced
    struct Partner
    {
      EWSudakovUnitFactory make;
      int type;    // 1: C^ew, 2: I^Z once, 3: I^Z twice, 4: I^+ I^- (UMAMI_META_EW_SUDAKOV_INTERFERENCES)
      int base;    // of bases[]
      int legs[2]; // counted from 1 (0: none), with the PDG code each one changes to
      int pdgs[2];
      int ncolor;
      int norders;
      int colour;  // the matrix (colours of the base) x (colours of this amplitude), of colour[]
      int move;    // of moves[]
      Range lo1;   // of orderPairs[]
    };
  }
}

#endif // MADMATRIX_EWSUDAKOVTABLES_H
