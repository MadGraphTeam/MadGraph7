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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Physical processes behind the flavour rows of a grouped NLO output."""

import os
import re


def born_processes_of_rows(p_dir, index):
    """{row: PDGs of its physical Born processes}, from fks_info.inc

    ``index`` is the array that gives the row of each FKS configuration, for
    example VIRTUAL_FLAVOR_INDEX_D. The flavours with the same matrix elements
    share the first row of theirs, the only one that a run evaluates. Row 0,
    a configuration with the Born of another P directory, is left out.
    """
    with open(os.path.join(p_dir, 'fks_info.inc')) as stream:
        source = ''.join(line[6:].rstrip('\n') for line in stream
                         if line[:1].upper() != 'C')
    # one DATA for the whole array, or one per configuration
    whole = re.search(r'DATA %s\s*/([^/]+)/' % index, source)
    if whole:
        configs = list(enumerate(whole.group(1).split(','), 1))
    else:
        configs = re.findall(
            r'DATA %s\((\d+)\)\s*/\s*(\d+)\s*/' % index, source)
    if not configs:
        raise ValueError('no %s in %s' % (index, p_dir))
    rows = {}
    for config, row in configs:
        if int(row) == 0:
            continue
        nproc, pdgs = re.search(
            r'DATA \(\(FKS_ROW_BORN_PDG_D\(\s*%s,.*?IROW\s*=\s*1,\s*(\d+)\)'
            r'\s*/([^/]+)/' % config, source).groups()
        pdgs = [int(pdg) for pdg in pdgs.split(',')]
        nlegs = len(pdgs) // int(nproc)
        rows.setdefault(int(row), set()).update(
            tuple(pdgs[start:start + nlegs])
            for start in range(0, len(pdgs), nlegs))
    return rows
