// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// The SIMD page of each event of a batch (assign_pages, for umami.cc), and the
// error of a kernel that is given another layout (JampsPreamble.h).
//==========================================================================
#ifndef FLAVORPAGES_H
#define FLAVORPAGES_H 1

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace madmatrix
{
  // Sort a batch by flavor only when that adds less than one page in this many.
  // A page of several flavors reads its couplings lane by lane, which makes the
  // plain kernels up to 27 % slower, but sorting can leave an incomplete page per
  // flavor: too many in a small batch, such as those of an NLO run.
  constexpr std::size_t min_pages_per_added_page = 16;

  // Give each event of a batch its lane, and return the number of lanes: a whole
  // number of pages. In a sorted batch every page holds one flavor and
  // permutation[event] is the lane of an event. In an unsorted one the events
  // keep their order and permutation is empty.
  //
  // The sorting key is the REDUCED flavor (id % flavor_count), not the extended
  // id (cross * flavor_count + flavor): the crossing is applied per event by the
  // momentum gather, so a page may mix crossings, and only the reduced flavor is
  // a valid index of the arrays below.
  //
  // one_flavor_only: the kernels cannot run a page of several flavors, so that
  // the batch is sorted whatever this adds.
  template<std::size_t flavor_count>
  std::size_t
  assign_pages( const unsigned int* flavor_ids, // null: every event has flavor 0
                std::size_t count,
                std::size_t page_size,
                bool one_flavor_only,
                std::vector<std::size_t>& permutation )
  {
    permutation.clear();
    const std::size_t pages = ( count + page_size - 1 ) / page_size;
    if( flavor_count == 1 || !flavor_ids ) return pages * page_size;

    std::size_t events[flavor_count] = {};
    for( std::size_t event = 0; event < count; ++event ) ++events[flavor_ids[event] % flavor_count];
    std::size_t flavors = 0, sorted_pages = 0;
    for( const std::size_t n : events )
    {
      flavors += n > 0;
      sorted_pages += ( n + page_size - 1 ) / page_size;
    }
    const bool cheap = ( sorted_pages - pages ) * min_pages_per_added_page < pages;
    if( flavors <= 1 || !( one_flavor_only || cheap ) ) return pages * page_size;

    permutation.resize( count );
    std::size_t next_page = 0;
    std::size_t open_page[flavor_count] = {}; // the page that a flavor is filling
    std::size_t filled[flavor_count] = {};    // its number of events (0: none is open)
    for( std::size_t event = 0; event < count; ++event )
    {
      const std::size_t flavor = flavor_ids[event] % flavor_count;
      if( filled[flavor] == 0 ) open_page[flavor] = next_page++;
      permutation[event] = open_page[flavor] * page_size + filled[flavor];
      filled[flavor] = ( filled[flavor] + 1 ) % page_size;
    }
    return sorted_pages * page_size;
  }

  // Events of several flavors on a page of a build without
  // MADMATRIX_MIXED_FLAVOR_PAGES (HelRecyclingBuild.h): the kernels would give
  // each of them the matrix element of the flavor of the first one.
  [[noreturn]] __attribute__( ( cold, noinline ) ) inline void
  mixed_flavor_page_error()
  {
    std::cerr << "ERROR! a SIMD page holds several flavors, but this build only evaluates pages of one flavor" << std::endl;
    std::abort();
  }
}

#endif // FLAVORPAGES_H
