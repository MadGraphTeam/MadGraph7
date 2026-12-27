################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""Helicity recycling in the MadMatrix libraries of an NLO output made with
--me_exporter=mg7 (SubProcesses/PMM_*).

The recycled code, its filter and the probe that measures it are those of a
leading-order output (madmatrix/hel_recycling_filter.py). At output every
directory keeps the plain code and gets the recipe of the recycled one
(ProcessExporterMadMatrixNLOReal._defer_hel_recycling). This is the launch-time
half: the NLO run interface calls update() once the param_card of the run is
known, and before it builds anything. Two run-card entries choose which
libraries are recycled, one for each group of directories below.

What differs from a leading-order launch:
  - a library keeps its name whatever its filter. Every executable of an NLO
    run is a new process that opens the libraries of the last build, and the
    build rules of the P* directories see that the files of a library changed;
  - a run can go back to the plain code, which update() writes for a directory
    whose entry is off;
  - the matrix elements can be evaluated in the rest frame of final-state
    particles (me_frame), where the beams are not along z: the filter is then
    measured on points of such frames too.
"""

import glob
import logging
import os
import re

from madmatrix import hel_recycling_filter

pjoin = os.path.join

logger = logging.getLogger('madgraph.madmatrix.hel_recycling')

# the run-card entry of each group of libraries, and the names of its
# directories: the reals, and what is evaluated at a Born phase-space point
# (the Borns, with their colour links and spin correlations, and the other
# counterterms). The C++ virtual (PMM_B<n>_V) has no recycled code.
GROUPS = {'hel_recycling_real': re.compile(r'PMM_B\d+_R\d+$'),
          'hel_recycling_born': re.compile(r'PMM_B\d+_(?:B|C\d+)$')}


def directories(me_dir, flag):
    """The directories, relative to me_dir, of the libraries of the output that
    the run-card entry flag recycles: those with a recipe."""
    paths = glob.glob(pjoin(me_dir, 'SubProcesses', 'PMM_*', hel_recycling_filter.RECIPE))
    names = sorted(os.path.basename(os.path.dirname(path)) for path in paths)
    return [pjoin('SubProcesses', name) for name in names if GROUPS[flag].match(name)]


def not_recyclable(me_dir, flag):
    """The number of libraries of flag that have no recipe: several amplitude
    orders, parameters that running.py evolves (hel_recycling_refusal), EW
    Sudakov amplitudes or a particle of spin 3/2 or 2 (nlo_output_options)."""
    names = [os.path.basename(path) for path in
             glob.glob(pjoin(me_dir, 'SubProcesses', 'PMM_*'))]
    return len([name for name in names if GROUPS[flag].match(name)]) - \
        len(directories(me_dir, flag))


def recycled(me_dir, flag):
    """The directories of flag whose files are those of a recycled build."""
    states = {pdir: hel_recycling_filter.read_state(pjoin(me_dir, pdir))
              for pdir in directories(me_dir, flag)}
    return [pdir for pdir, state in states.items() if state and state.get('recycled')]


class _DirectoryLog(object):
    """The messages of hel_recycling_filter, one per directory, for the debug
    log: an NLO output has tens of them. Its warnings stay."""

    def __init__(self, log):
        self.info = log.debug
        self.warning = log.warning


def update(me_dir, flags, card, generic_frame=False, nb_core=None, log=None,
           build_probes=None):
    """Write the code that the libraries of the NLO output me_dir are built
    from: for the entries that are true in flags ({run-card entry: value}), the
    recycled one for the filter of the param_card card, else the plain one.
    Nothing is written, and so nothing rebuilt, for a directory that is right
    already. generic_frame: the beams of the matrix elements are not along z.
    build_probes: what compiles the probes (builder in
    hel_recycling_filter.ProbeTree), called once for the two groups of
    libraries together. Returns the directories whose code changed."""
    log = log or logger
    groups = {flag: directories(me_dir, flag) for flag in GROUPS}
    recycle = [pdir for flag in GROUPS if flags.get(flag) for pdir in groups[flag]]
    plain = [pdir for flag in GROUPS if not flags.get(flag) for pdir in groups[flag]]
    if recycle:
        log.info('Helicity recycling: looking for the helicities and the amplitudes that '
                 'vanish in %d matrix-element libraries...', len(recycle))
    changed = []
    for cards, pdirs in (([card], recycle), (None, plain)):
        if pdirs:
            changed += hel_recycling_filter.update(
                me_dir, cards, pdirs, nb_core=nb_core, log=_DirectoryLog(log),
                generic_frame=generic_frame, library_tags=False, build_probes=build_probes)
    for flag, pdirs in groups.items():
        new = [pdir for pdir in pdirs if pdir in changed]
        if pdirs and flags.get(flag):
            log.info('%s: %d of %d matrix-element libraries use helicity recycling, '
                     '%d to compile again', flag, len(recycled(me_dir, flag)),
                     len(pdirs), len(new))
            refused = not_recyclable(me_dir, flag)
            if refused:
                log.info('%s: not used by %d other libraries, which cannot be recycled '
                         '(several amplitude orders, or parameters that running.py '
                         'evolves)', flag, refused)
        elif new:
            log.info('%s = False: %d matrix-element libraries to compile again without '
                     'helicity recycling', flag, len(new))
    return changed
