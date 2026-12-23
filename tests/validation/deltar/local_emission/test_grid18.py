"""DeltaR mode 3 (IDE 18) stage-1 grid marker.

The Fortran checks compile the real grid procedures of mint_module.f90 into a
stub harness (grid18_tools.build_harness) and drive write_grids_to_file and
read_grids_from_file. The split-grid combination uses the real
amcatnlo_run_interface.combine_split_order_grids.

Schema 11 adds deltar_isr_control (word 39), an integration variance
control with unchanged mean. Values are 0 off, 1 a centred angular correction
on the ISR collinear counterevents, 2 a centred recoil correction for massless
coloured Born legs at the jet cut, and 3 both. Nonzero needs pp beams, kernel
2, no sharing, isr_cover and isr_shape 2 (hence ISR restoration). Schema 11
also accepts MCExplicitKLSum (word 11) on and compares it like any other word.
Earlier schemas require it off. Schema 10 added deltar_label_average, the analytic average of the event
weights over fair assignments of the pooled sites to the two lists (word 38;
needs screen 1, the remnant and no ordered debit, any folds, lattice, sharing
and ISR restoration). Schema 9 added deltar_lattice, the shifted rank-one
lattice of the 32 radiation folds. Schema 11 also supports canonical
64, 128 and 256 site extensions identified by the folding tuple (lattice
section below: shifted coordinates, measure, legacy bits with the flag off
and the guards, on the real get_random_x). Schema 8 added deltar_isr_shape for the restored ISR
complement. Schema 7
added deltar_evolution for shower inputs. Schema 6 added ISR restoration,
heavy-flavour support and Born scales.
Schema 5 added deltar_isr_cover. Version 2 appended deltar_kernel,
deltar_sudakov_remnant and deltar_run_hard to the version 1 layout, version 3
appended deltar_screen, deltar_pt0, deltar_project, deltar_dipoles, deltar_pdf
and deltar_ordering, version 4 appended deltar_shared, deltar_ordered and
deltar_fsr_ptmin (all off by default; deltar_ordered needs
deltar_sudakov_remnant, deltar_fsr_ptmin > 0 needs deltar_ordering=1 or 2). Grids
of different versions cannot be used together. This reader refuses versions
1 to 10, and the corresponding readers (built from COMMITS when the git
history is available) refuse version 11. The Python helpers still read
versions 1 to 10 for offline analysis (signs.py), with isr_control implied 0.

The split-grid tests run the real combiner of this checkout (madgraph is
imported from it), so a row length the combiner mishandles fails them rather
than skipping.

Set GRID18_CHANNEL to a step-2 channel (e.g. SubProcesses/P0_x/GF1.0) of a
rebuilt export to also run grid18_check.py against madevent_mintMC; set
GRID18_INTEGRATE=1 to rerun steps 0 and 1 first.
"""
import itertools
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid18_tools as g
import grid18_lattice as lat

# Every setting away from its default but deltar_ordered, which needs the
# remnant ODD turns off (ODD_ORDERED); pt0 and shared have a negative low word.
ODD = {**g.SETTINGS, 'qcut': math.nextafter(0.1, 1.0), 'ratio': 1 + 2.0**-52,
       'density': 4 / 3, 'running': False, 'folds': (4, 2, 1), 'kernel': 2,
       'sudakov_remnant': False, 'run_hard': True, 'screen': 2,
       'pt0': math.nextafter(2.5, 0.0), 'project': True, 'dipoles': False, 'pdf': False,
       'ordering': 1, 'shared': 0.1, 'ordered': False,
       'fsr_ptmin': math.nextafter(7.25, 10.0), 'isr_cover': True,
       'hf_guard': True, 'born_scales': True}
ODD_ORDERED = {**ODD, 'sudakov_remnant': True, 'ordered': True}
# The lattice needs its own folds (ODD keeps the Cartesian folds 4 2 1).
LATTICE = {'lattice': True, 'folds': g.LATTICE_FOLDS}
# The label average needs screen 1, the remnant and no ordered debit (ODD
# has screen 2 and no remnant).
AVERAGE = {'label_average': True, 'screen': 1, 'sudakov_remnant': True, 'ordered': False}
# What a nonzero ISR control needs (kernel 2, no sharing, the covered angular
# range, isr_shape 2), with the ISR restoration isr_shape 2 needs in turn.
CONTROL_NEEDS = dict(g.CONTROL_NEEDS)
CONTROL = {**CONTROL_NEEDS, 'isr_restore': True, 'pt0': 1.75, 'project': False,
           'sudakov_remnant': True}
# Commits whose mint_module.f90 writes and reads the rows of each older version.
COMMITS = {1: '9709044fd8', 2: '09e7045f0d', 3: 'c83353e304', 4: '13463185c0',
           5: '6b99a80a85', 6: '3de909a9da', 7: '1862b14c31', 8: 'fcec216e04',
           9: 'b00f144e09', 10: '8cc77ac9e4'}
V4_NOTE = ' grids do not record deltar_shared, deltar_ordered and deltar_fsr_ptmin'
# What this reader says about a row of each older version.
NOTES = {1: ['Version 1 grids do not record deltar_kernel',
             'Version 1 grids do not record deltar_screen', 'Version 1' + V4_NOTE],
         2: ['Version 2 grids do not record deltar_screen, deltar_pt0, deltar_project,'
             ' deltar_dipoles, deltar_pdf and deltar_ordering', 'Version 2' + V4_NOTE],
         3: ['Version 3' + V4_NOTE],
         4: ['Version 4 grids do not record deltar_isr_cover'],
         5: ['Version 5 grids do not record deltar_isr_restore'],
         6: ['Version 6 grids do not record deltar_evolution'],
         7: ['Version 7 grids do not record deltar_isr_shape'],
         8: ['Version 8 grids do not record deltar_lattice'],
         9: ['Version 9 grids do not record deltar_label_average'],
         10: ['Version 10 grids do not record deltar_isr_control']}
OLD = tuple(range(1, g.VERSION))
V1_NOTE = NOTES[1][0]
PT0 = 1.75
SHARED = 0.25
FSR = 2.0
# Every combination of the settings version 2 adds, and of those version 3
# adds (pt0 off or on; fsr_ptmin off, since ordering 0 forbids it).
NEW_SETTINGS = [dict(kernel=k, sudakov_remnant=r, run_hard=h)
                for k, r, h in itertools.product(g.KERNELS, (False, True), (True, False))]
V3_SETTINGS = [dict(screen=sc, pt0=pt0, project=pr, dipoles=d, pdf=pdf, ordering=o,
                    fsr_ptmin=0.0)
               for sc, pt0, pr, d, pdf, o in itertools.product(
                   g.SCREENS, (0.0, PT0), (False, True), (True, False), (True, False),
                   g.ORDERINGS)]


def consistent(s):
    """Cross-setting rules through the current schema."""
    return ((not s['ordered'] or s['sudakov_remnant'])
            and (s['fsr_ptmin'] == 0 or s['ordering'] in (1, 2))
            and (not s.get('shower_pdf') or
                 (s['evolution'] in (2, 3) and not s['run_hard'] and not s.get('kl_sum')))
            and (not s.get('isr_shape') or s.get('isr_restore'))
            and (not s.get('lattice') or s.get('folds') in g.LATTICE_RULES)
            and (not s.get('label_average') or
                 (s['screen'] == 1 and s['sudakov_remnant'] and not s['ordered']))
            and (not s.get('isr_restore') or
                 (s['pt0'] > 0 and not s['project'] and s['sudakov_remnant']))
            and (not s.get('isr_control') or
                 all(s[k] == v for k, v in CONTROL_NEEDS.items()))
            and (not s.get('kl_sum') or s.get('version', g.VERSION) >= g.FREE_KL_SUM))


# Every valid combination of the version 4 settings with the two they depend
# on (sudakov_remnant and ordering).
V4_SETTINGS = [n for n in (dict(shared=sh, ordered=o, fsr_ptmin=f, sudakov_remnant=r, ordering=od)
                           for sh, o, f, r, od in itertools.product(
                               (0.0, SHARED), (False, True), (0.0, FSR), (False, True),
                               g.ORDERINGS))
               if consistent(n)]
# The three sets, each with the others at ODD.
V5_SETTINGS = [{'isr_cover': False}, {'isr_cover': True}]
V6_SETTINGS = [dict(pt0=PT0, project=False, sudakov_remnant=True,
                    isr_restore=r, hf_guard=h, born_scales=b)
               for r, h, b in itertools.product((False, True), repeat=3)]
V7_SETTINGS = [dict(evolution=e, running=True, pdf=True, ordering=o)
               for e, o in itertools.product(range(4), (1, 2))]
# The density ratio of the shower shares the word of evolution.
SHOWER_SETTINGS = [dict(evolution=e, shower_pdf=p, running=True, pdf=True, ordering=2,
                        run_hard=False)
                   for e, p in itertools.product((2, 3), (1, 2))]
V8_SETTINGS = [dict(pt0=PT0, project=False, sudakov_remnant=True,
                    isr_restore=True, isr_shape=shape)
               for shape in g.CHOICES['isr_shape']]
V9_SETTINGS = [dict(folds=g.LATTICE_FOLDS, lattice=on) for on in (False, True)]
# The label average off and on with each kind of folding (Cartesian 4 2 1,
# 4 4 2, the lattice), sharing off and on, ISR restoration off and on (with
# a shape when on).
V10_SETTINGS = [dict(AVERAGE, label_average=on, folds=folds, lattice=lattice, shared=shared,
                     pt0=PT0, project=False, isr_restore=restore, isr_shape=2 * restore)
                for on, (folds, lattice), shared, restore in itertools.product(
                    (False, True), (((4, 2, 1), False), (g.LATTICE_FOLDS, False),
                                    (g.LATTICE_FOLDS, True)),
                    (0.0, SHARED), (False, True))]
# Every ISR control with both KL sums, with and without the label average,
# on the 4 4 2 folds with and without the lattice (the label average needs
# screen 1, the remnant and no ordered debit; CONTROL has the remnant).
V11_SETTINGS = [dict(CONTROL, isr_control=c, kl_sum=kl, folds=g.LATTICE_FOLDS, lattice=lattice,
                     screen=1, ordered=False, label_average=avg)
                for c, kl, avg, lattice in itertools.product(
                    g.CHOICES['isr_control'], (False, True), (False, True), (False, True))]
# Every subset of the four needs broken, for each control (the broken value
# of each need is valid on its own: kernel 1, sharing on, no cover, shape 1).
BROKEN = {'kernel': 1, 'shared': SHARED, 'isr_cover': False, 'isr_shape': 1}
V11_GUARDS = [(dict(CONTROL, isr_control=c, **{k: BROKEN[k] for k in broken}),
               not broken or c == 0)
              for c in g.CHOICES['isr_control']
              for n in range(len(BROKEN) + 1)
              for broken in itertools.combinations(BROKEN, n)]
ALL_NEW = (NEW_SETTINGS + V3_SETTINGS + V4_SETTINGS + V5_SETTINGS + V6_SETTINGS
           + V7_SETTINGS + SHOWER_SETTINGS + V8_SETTINGS + V9_SETTINGS + V10_SETTINGS + V11_SETTINGS)


@pytest.fixture(scope='module')
def harness(tmp_path_factory):
    try:
        return g.build_harness(tmp_path_factory.mktemp('grid18_build'))
    except FileNotFoundError:
        pytest.skip('gfortran not found (source env.sh)')


def old_build(version, tmp_path_factory):
    """The same harness around the grid procedures of an older version
    (COMMITS), read from the git history without touching the checkout."""
    shown = subprocess.run(['git', '-C', str(g.ROOT), 'show',
                            f'{COMMITS[version]}:{g.MINT.relative_to(g.ROOT).as_posix()}'],
                           capture_output=True, text=True)
    if shown.returncode:
        pytest.skip(f'version {version} mint_module.f90 ({COMMITS[version]}) not in the git history')
    directory = tmp_path_factory.mktemp(f'grid18_v{version}_build')
    (directory / 'mint_module.f90').write_text(shown.stdout)
    assert f'deltar3_marker_len={g.LENGTHS[version]}, deltar3_schema_version={version}' \
        in shown.stdout
    return g.build_harness(directory, directory / 'mint_module.f90')


@pytest.fixture(scope='module', params=OLD, ids=[f'v{v}' for v in OLD])
def old_harness(request, harness, tmp_path_factory):
    """(version, harness) of each available older version."""
    return request.param, old_build(request.param, tmp_path_factory)


def kept(s, version):
    """The settings a row of the given version stores."""
    later = {name for v, names in g.ADDED.items() if v > version for name in names}
    if version < 7:
        later.add('shower_pdf')
    return {k: v for k, v in s.items() if k not in later}


def written(harness, directory, mode=3, imode=1, settings=g.SETTINGS, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    result = g.run_harness(harness, directory, 'write', imode, mode, settings, **kw)
    assert result.returncode == 0 and 'HARNESS WROTE' in result.stdout, result.stderr
    return (directory / 'mint_grids').read_text()


def read(harness, directory, grid, mode=3, imode=2, settings=g.SETTINGS, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'mint_grids').write_text(grid)
    return g.run_harness(harness, directory, 'read', imode, mode, settings, **kw)


def accepted(result):
    return result.returncode == 0 and 'HARNESS READ' in result.stdout and not g.stops(result)


def rejected_with(result, message):
    return result.returncode != 0 and g.stops(result) == [message] and 'HARNESS' not in result.stdout


# --------------------------------------------------------------- format ---

def test_python_encoding_round_trip_is_exact():
    assert (g.VERSION, g.LENGTH) == (11, 39)
    assert all(consistent(s) for s in (g.SETTINGS, ODD, ODD_ORDERED))
    assert len(V4_SETTINGS) == 30
    for s in (g.SETTINGS, ODD, ODD_ORDERED):
        values = g.encode(s)
        assert len(values) == g.LENGTH and values[0] == g.VERSION
        assert all(-2**31 <= v < 2**31 for v in values)
        decoded = g.decode(values)
        assert {k: decoded[k] for k in s} == s
        # The combiner's float intermediary keeps every bit.
        assert [int(round(float(str(v)))) for v in values] == values
        assert g.problem(values) == ''
    assert any(v < 0 for v in g.encode(ODD))  # negative words are exercised
    assert g.encode(ODD)[19] < 0  # including the low word of pt0
    assert g.encode(ODD)[25] < 0  # and of shared
    assert g.problem(g.encode({**ODD, 'density': 1 / 3})) == 'density below 1'
    # pt0 may be zero or anything finite and non-negative.
    for pt0 in (0.0, 5e-324, 1e-300, PT0, 1e300, 1.7976931348623157e308):
        assert g.problem(g.encode({**g.SETTINGS, 'pt0': pt0}), current=True) == ''
    assert g.problem(g.encode({**g.SETTINGS, 'pt0': -1.0})) == 'pt0 is negative or a negative zero'
    assert g.problem(g.encode({**g.SETTINGS, 'pt0': math.inf})) == 'pt0 is not finite'
    # So may shared and fsr_ptmin (the latter with ordering 1).
    for x in (0.0, 5e-324, 1e-300, SHARED, 1e300, 1.7976931348623157e308):
        for s in ({'shared': x}, {'fsr_ptmin': x, 'ordering': 1}):
            assert g.problem(g.encode({**g.SETTINGS, **s}), current=True) == ''
    for name in ('shared', 'fsr_ptmin'):
        s = {**g.SETTINGS, 'ordering': 1}
        assert g.problem(g.encode({**s, name: -1.0})) == f'{name} is negative or a negative zero'
        assert g.problem(g.encode({**s, name: math.inf})) == f'{name} is not finite'
        assert g.problem(g.encode({**s, name: math.nan})) == f'{name} is not finite'
    # The cross-setting rules.
    assert g.problem(g.encode({**g.SETTINGS, 'ordered': True, 'sudakov_remnant': False})) == \
        'ordered requires sudakov_remnant'
    assert g.problem(g.encode({**g.SETTINGS, 'fsr_ptmin': 5e-324})) == \
        'fsr_ptmin > 0 requires ordering=1 or 2'
    for n in itertools.product((False, True), (False, True), (0.0, FSR), g.ORDERINGS):
        s = {**g.SETTINGS, **dict(zip(('ordered', 'sudakov_remnant', 'fsr_ptmin', 'ordering'), n))}
        assert (g.problem(g.encode(s), current=True) == '') is consistent(s)
    # The flag and canonical tuple together specify the lattice.
    assert g.encode({**g.SETTINGS, **LATTICE})[36] == 1 and g.encode(g.SETTINGS)[36] == 0
    for folds in itertools.product((1, 2, 4, 8), repeat=3):
        for on in (False, True):
            s = {**g.SETTINGS, 'folds': folds, 'lattice': on}
            assert (g.problem(g.encode(s), current=True) == '') is consistent(s)
            assert consistent(s) is (not on or folds in g.LATTICE_RULES)
    assert g.problem(g.encode({**g.SETTINGS, 'lattice': True})) == 'lattice requires folds 4 4 2, 4 4 4, 8 4 4, 8 8 4'
    assert g.problem(g.encode({**g.SETTINGS, **LATTICE, 'copies': 2})) == \
        'deltar_mode=3 requires copies=1'
    # The label average is the last word and needs screen 1, the remnant and
    # no ordered debit, whatever the folds, lattice, sharing and restoration.
    assert g.encode({**g.SETTINGS, **AVERAGE})[37] == 1 and g.encode(g.SETTINGS)[37] == 0
    rule = 'label_average requires screen=1, sudakov_remnant, not ordered'
    for screen, remnant, ordered in itertools.product(g.SCREENS, (False, True), (False, True)):
        s = {**g.SETTINGS, **AVERAGE, 'screen': screen, 'sudakov_remnant': remnant,
             'ordered': ordered}
        if ordered and not remnant:
            continue  # refused by the ordered rule first
        assert (g.problem(g.encode(s), current=True) == '') is consistent(s)
        assert consistent(s) is (screen == 1 and remnant and not ordered)
        if not consistent(s):
            assert g.problem(g.encode(s)) == rule
    for n in V10_SETTINGS:
        assert consistent({**ODD, **n}) and g.problem(g.encode({**ODD, **n}), current=True) == ''
    # The ISR control is the last word, takes 0 to 3, and nonzero needs
    # kernel 2, no sharing, isr_cover and isr_shape 2, in any subset.
    assert g.encode(g.SETTINGS)[38] == 0 and g.POSITIONS['isr_control'] == 38
    for n in V11_SETTINGS:
        s = {**ODD, **n}
        assert consistent(s) and g.problem(g.encode(s), current=True) == ''
        assert g.encode(s)[38] == n['isr_control'] and g.encode(s)[10] == int(n['kl_sum'])
        assert g.decode(g.encode(s)) == {'version': g.VERSION, **s}
    assert len(V11_GUARDS) == 64 and sum(ok for _, ok in V11_GUARDS) == 16 + 3
    for n, ok in V11_GUARDS:
        for base in (g.SETTINGS, ODD):
            s = {**base, **n}
            assert consistent(s) is ok
            assert (g.problem(g.encode(s), current=True) == '') is ok, n
            if not ok:
                assert g.problem(g.encode(s)) == g.CONTROL_RULE
    for control in (-1, 4, 2**31 - 1):
        row = g.encode({**g.SETTINGS, **CONTROL})[:38] + [control]
        assert g.problem(row, current=True) == 'isr_control not 0, 1, 2 or 3'
    # isr_shape 2 needs the restoration even with the control on.
    assert g.problem(g.encode({**g.SETTINGS, **CONTROL, 'isr_control': 1,
                               'isr_restore': False})) == 'isr_shape requires isr_restore'
    # Version 11 accepts either KL sum; version 10 and earlier require it off.
    for kl in (False, True):
        assert g.problem(g.encode({**g.SETTINGS, 'kl_sum': kl}), current=True) == ''
    for version in range(1, g.VERSION):
        assert g.problem(g.encode({**g.SETTINGS, 'kl_sum': True}, version=version)) == \
            'deltar_mode=3 requires kl_sum=False'


def test_field_positions_cover_the_row():
    """Every integer of a current row belongs to exactly one field, in the
    order of FIELDS, and the fields of each version form a prefix."""
    covered = []
    for name in g.FIELDS:
        covered += [g.POSITIONS[name]] + ([g.POSITIONS[name] + 1] if name in g.DOUBLES else [])
    assert covered == list(range(g.LENGTH))
    assert set(g.POSITIONS) == set(g.FIELDS)
    for version, fields in g.VERSION_FIELDS.items():
        assert fields == g.FIELDS[:len(fields)]
        last = g.POSITIONS[fields[-1]] + (2 if fields[-1] in g.DOUBLES else 1)
        assert last == g.LENGTHS[version]
    assert set(g.LOGICALS) | set(g.CHOICES) | set(g.DOUBLES) | {'version', 'copies', 'fold_xi',
                                                               'fold_y', 'fold_phi'} \
        == set(g.FIELDS)
    assert {*g.CARD, 'virtual_in_s', 'explicit_sum', 'kl_sum', 'copies', 'folds'} == set(g.SETTINGS)
    assert [f'deltar_{name}' for name in g.CARD] == [n for n in g.INPUTS if n != 'deltar_mode']


def test_each_version_appends_to_the_previous_layout():
    for s in (g.SETTINGS, ODD, ODD_ORDERED, *({**ODD, **n} for n in ALL_NEW)):
        v1, v2, v3, v4 = (g.encode(s, version=v) for v in (1, 2, 3, 4))
        assert [len(v1), len(v2), len(v3), len(v4)] == [15, 18, 25, 30]
        assert [v1[0], v2[0], v3[0], v4[0]] == [1, 2, 3, 4]
        assert v2[1:15] == v1[1:] and v3[1:18] == v2[1:] and v4[1:25] == v3[1:]
        assert v2[15:] == [s['kernel'], int(s['sudakov_remnant']), int(s['run_hard'])]
        assert v3[18:] == [s['screen'], *g.words(s['pt0']), int(s['project']), int(s['dipoles']),
                           int(s['pdf']), s['ordering']]
        assert v4[25:] == [*g.words(s['shared']), int(s['ordered']), *g.words(s['fsr_ptmin'])]
        v5 = g.encode(s, version=5)
        assert v5 == [5, *v4[1:], int(s['isr_cover'])]
        v6 = g.encode(s, version=6)
        assert v6 == [6, *v5[1:], *(int(s[k]) for k in g.ADDED[6])]
        v7 = g.encode(s, version=7)
        assert v7 == [7, *v6[1:], s['evolution'] + 4*s['shower_pdf']]
        v8 = g.encode(s, version=8)
        assert v8 == [8, *v7[1:], s['isr_shape']]
        v9 = g.encode(s, version=9)
        assert v9 == [9, *v8[1:], int(s['lattice'])]
        v10 = g.encode(s, version=10)
        assert v10 == [10, *v9[1:], int(s['label_average'])]
        assert g.encode(s) == [11, *v10[1:], s['isr_control']]
    # Run card defaults from version 4 onwards are all off.
    assert g.encode(g.SETTINGS)[15:] == [1, 1, 0, 1, 0, 0, 0, 1, 1, 0] + [0] * 14
    assert {k: g.SETTINGS[k] for k in g.ADDED[4]} == {'shared': 0.0, 'ordered': False,
                                                       'fsr_ptmin': 0.0}
    for new in (NEW_SETTINGS, V3_SETTINGS, V4_SETTINGS, V5_SETTINGS, V6_SETTINGS,
                V7_SETTINGS, SHOWER_SETTINGS, V8_SETTINGS, V9_SETTINGS, V10_SETTINGS, V11_SETTINGS):
        assert len({tuple(g.encode({**g.SETTINGS, **n})) for n in new}) == len(new)


# Settings of the runs older builds made: the run card defaults of each
# version (later settings at the defaults of this build, which those rows do
# not store), ODD, and the defaults of the earlier experimental mode 3.
EARLIER_DEFAULTS = {**g.SETTINGS, 'kernel': 0, 'sudakov_remnant': False, 'run_hard': True}


def written_old_row_cases():
    for version in OLD:
        for s in (g.SETTINGS, ODD, EARLIER_DEFAULTS):
            yield version, s


def test_older_rows_remain_readable_offline(tmp_path):
    """Historical grids keep their analysis: read_marker, decode and problem
    accept version 1 to 10 rows. The current-build mirror refuses them.
    A version 3 row stands for the version 4 settings off (implied), and
    every older row for isr_control 0."""
    base = written_grid_text()
    for version, s in written_old_row_cases():
        old = g.encode(s, version=version)
        values = g.read_marker(g.with_marker(base, old))
        assert values == old
        assert g.decode(values) == {'version': version, **kept(s, version)}
        assert g.problem(values) == ''
        assert g.problem(values, current=True) == 'unsupported schema version'
        assert g.problem(g.encode(s), current=True) == g.problem(g.encode(s)) == ''
        assert g.decode(g.encode(s)) == {'version': g.VERSION, **s}
        if version >= 3:
            off = {**g.SETTINGS, **kept(s, version)}
            assert g.implied(values) == {'version': version, **off}
            assert g.encode(g.implied(values)) == g.encode(off)
        else:
            assert g.implied(values) == g.decode(values)
    # Even a restored v7 grid with shower inputs implies shape 0.
    restored = {**V7_SETTINGS[-1], **V8_SETTINGS[-1]}
    v7 = g.encode(restored, version=7)
    assert g.problem(v7) == '' and 'isr_shape' not in g.decode(v7)
    assert g.implied(v7) == {**g.SETTINGS, **restored, 'version': 7, 'isr_shape': 0}
    for wrong in (v7 + [0], [8, *v7[1:]]):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    # A version 8 row stands for the Cartesian folds (lattice off), even
    # with folds 4 4 2, and a version 9 row of version 8 length is refused.
    v8 = g.encode({**ODD, **LATTICE}, version=8)
    assert g.problem(v8) == '' and 'lattice' not in g.decode(v8)
    assert g.implied(v8) == {**g.SETTINGS, **ODD, 'folds': g.LATTICE_FOLDS, 'version': 8}
    assert g.problem(v8, current=True) == 'unsupported schema version'
    for wrong in (v8 + [0, 0], [9, *v8[1:]], [8, *g.encode(g.SETTINGS, version=9)[1:]]):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    # A version 9 row stands for the drawn assignment (label average off),
    # even with settings that would allow it, and a version 10 row of
    # version 9 length is refused.
    v9 = g.encode({**ODD, **LATTICE, **AVERAGE, 'shared': SHARED}, version=9)
    assert g.problem(v9) == '' and 'label_average' not in g.decode(v9)
    assert g.implied(v9) == {**g.SETTINGS, **ODD, **LATTICE, **AVERAGE, 'shared': SHARED,
                             'label_average': False, 'version': 9}
    assert g.problem(v9, current=True) == 'unsupported schema version'
    for wrong in (v9 + [0, 0], [10, *v9[1:]], [9, *g.encode(g.SETTINGS)[1:]]):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    # A version 10 row stands for the ISR control off, even with settings
    # that would allow it, needs kl_sum off, and a version 11 row of version
    # 10 length (or the reverse) is refused.
    controlled = {**ODD, **LATTICE, **AVERAGE, **CONTROL}
    v10 = g.encode(controlled, version=10)
    assert g.problem(v10) == '' and 'isr_control' not in g.decode(v10)
    assert g.implied(v10) == {**g.SETTINGS, **controlled, 'isr_control': 0, 'version': 10}
    assert g.problem(v10, current=True) == 'unsupported schema version'
    v10_kl = g.encode({**controlled, 'kl_sum': True}, version=10)
    assert g.problem(v10_kl) == 'deltar_mode=3 requires kl_sum=False'
    assert g.implied(v10_kl)['kl_sum'] is True and g.implied(v10_kl)['isr_control'] == 0
    for wrong in (v10 + [0, 0], [11, *v10[1:]], [10, *g.encode(g.SETTINGS)[1:]]):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    for version in OLD[2:]:
        assert g.implied(g.encode(controlled, version=version))['isr_control'] == 0
    # A version 3 row of settings that version 4 forbids together with
    # deltar_ordered or fsr_ptmin is still valid (those were off then).
    assert g.problem(g.encode({**ODD, 'ordering': 0}, version=3)) == ''
    v1, v2, v3, v4 = (g.encode(g.SETTINGS, version=v) for v in (1, 2, 3, 4))
    for wrong in ([1] + v2[1:], [2] + v1[1:], [1] + v3[1:], [2] + v3[1:], [3] + v1[1:],
                  [3] + v2[1:], [3] + v4[1:], [4] + v3[1:], [1] + v4[1:], [2] + v4[1:],
                  [5] + v4[1:], [0] + v4[1:], v4[:-1], v4 + [0], v3[:-1], []):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    # Invalid older rows are still reported as such.
    assert g.problem(v1[:7] + [2] + v1[8:]) == 'logical field'
    assert g.problem(v1[:11] + [2] + v1[12:]) == 'deltar_mode=3 requires copies=1'
    assert g.problem(v2[:15] + [3] + v2[16:]) == 'kernel not 0, 1 or 2'
    assert g.problem(v2[:17] + [2]) == 'logical field'
    assert g.problem(v3[:18] + [3] + v3[19:]) == 'screen not 0, 1 or 2'
    assert g.problem(v3[:24] + [2]) == 'ordering not 0 or 1'
    assert g.problem(v3[:21] + [2] + v3[22:]) == 'logical field'
    assert g.problem(v4[:27] + [2] + v4[28:]) == 'logical field'
    assert g.problem(v4[:24] + [3] + v4[25:]) == 'ordering not 0, 1 or 2'


def written_grid_text():
    """A marker-free grid in the writer's layout (no compiler needed)."""
    return ('AVE 0 1\nSPE 10 3 4\nAVE 0.5 0.25\n' * 2 + 'IDE 15\nPOL 1\n')


def test_signs_analyses_grids_of_every_version(tmp_path):
    """signs.py (read_grid, grid_checks) on historical and current grids."""
    pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    import signs
    base = 'SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\n'
    for version, s in itertools.product(g.LENGTHS, (g.SETTINGS, ODD, ODD_ORDERED)):
        values = g.encode(s, version=version)
        path = tmp_path / f'v{version}_{len(list(tmp_path.iterdir()))}'
        path.write_text(base + 'IDE 18 ' + ' '.join(map(str, values)) + '\n')
        grid = signs.read_grid(path)
        assert grid['marker'] == values
        checks = []
        ex = SimpleNamespace(
            jobs=[SimpleNamespace(rel='P0/GF1.0', channel='P0/GF1.0')],
            grids={'P0/GF1.0': grid}, mode=3,
            check=lambda scope, name, state, value='', detail='':
                checks.append((name, state, value, detail)))
        signs.grid_checks(ex)
        valid = [c for c in checks if c[0] == 'ide18_valid']
        assert [c[1] for c in valid] == ['ok'], checks
        assert f"qcut={s['qcut']}" in valid[0][2] and f"folds={s['folds']}" in valid[0][2]
        assert not [c for c in checks if c[1] == 'fail'], checks


def test_signed_zero_has_one_encoding():
    assert g.encode({**g.SETTINGS, 'qcut': -0.0}) == g.encode({**g.SETTINGS, 'qcut': 0.0})
    assert g.encode({**g.SETTINGS, 'pt0': -0.0}) == g.encode(g.SETTINGS)
    assert g.encode({**g.SETTINGS, 'shared': -0.0}) == g.encode(g.SETTINGS)
    assert g.encode({**g.SETTINGS, 'fsr_ptmin': -0.0}) == g.encode(g.SETTINGS)


@pytest.mark.parametrize('name', ['pt0', 'shared', 'fsr_ptmin'])
def test_writer_stores_negative_zero_as_zero(harness, tmp_path, name):
    """-0 is the valid 0 (a negative-zero row is invalid); fsr_ptmin=-0 is
    off, so ordering 0 accepts it."""
    grid = written(harness, tmp_path / 'w', settings={**g.SETTINGS, name: -0.0})
    assert g.read_marker(grid) == g.encode(g.SETTINGS)
    for x in (0.0, -0.0):
        assert accepted(read(harness, tmp_path / f'r{x}', grid,
                             settings={**g.SETTINGS, name: x}))


@pytest.mark.parametrize('field', g.FIELDS[1:])
def test_each_alteration_changes_only_its_field(field):
    for s in (ODD, ODD_ORDERED, g.SETTINGS):
        before = g.decode(g.encode(s))
        after = g.decode(g.altered(g.encode(s), field))
        changed = [k for k in before if before[k] != after[k]]
        assert changed == (['folds'] if field.startswith('fold_') else [field])


# --------------------------------------------------------- Fortran writer ---

@pytest.mark.parametrize('s', [g.SETTINGS, ODD, ODD_ORDERED], ids=['defaults', 'odd', 'ordered'])
def test_writer_emits_row_last_in_ide_block(harness, tmp_path, s):
    grid = written(harness, tmp_path, settings=s)
    rows = grid.splitlines()
    assert g.read_marker(grid) == g.encode(s)
    ide = [r for r in rows if r.startswith('IDE')]
    assert ide == ['IDE 15', 'IDE 18 ' + ' '.join(map(str, g.encode(s)))]
    assert len(ide[-1].split()) == 2 + g.LENGTH
    at = rows.index(ide[-1])
    assert rows[at + 1].startswith('POL ')
    # Python placement helper agrees with the writer.
    assert g.with_marker(g.without_marker(grid), g.encode(s)) == grid


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_other_modes_write_no_row(harness, tmp_path, mode):
    grid = written(harness, tmp_path, mode=mode, strength=0.3, cap=1.0)
    assert g.read_marker(grid) is None
    # Mode 2 keeps its IDE 16 row; other modes have none.
    assert ('IDE 16 ' in grid) is (mode == 2)


def test_fixed_order_writes_no_row(harness, tmp_path):
    assert 'IDE' not in written(harness, tmp_path, fixed_order=True)


@pytest.mark.parametrize('change', [{'copies': 2}, {'virtual_in_s': False},
                                    {'explicit_sum': False},
                                    {'ratio': 0.5}, {'qcut': -1.0}, {'qcut': 0.0},
                                    {'density': 0.5}, {'density': float('inf')},
                                    {'kernel': 3}, {'kernel': -1}, {'screen': 3},
                                    {'screen': -1}, {'ordering': 3}, {'ordering': -1},
                                    {'pt0': -1.0}, {'pt0': -5e-324}, {'pt0': float('inf')},
                                    {'pt0': float('nan')}, {'shared': -1.0},
                                    {'shared': -5e-324}, {'shared': float('inf')},
                                    {'shared': float('nan')},
                                    {'fsr_ptmin': -1.0, 'ordering': 1},
                                    {'fsr_ptmin': float('inf'), 'ordering': 1},
                                    {'fsr_ptmin': float('nan'), 'ordering': 1},
                                    {'fsr_ptmin': 5e-324}, {'fsr_ptmin': FSR},
                                    {'ordered': True, 'sudakov_remnant': False},
                                    {'isr_restore': True},
                                    {**V8_SETTINGS[0], 'isr_shape': -1},
                                    {**V8_SETTINGS[0], 'isr_shape': 3},
                                    {'isr_shape': 1}, {'isr_shape': 2, 'qcut': 10.0},
                                    {'isr_restore': True, 'pt0': PT0, 'project': True},
                                    {'isr_restore': True, 'pt0': PT0, 'sudakov_remnant': False},
                                    {'lattice': True}, {'lattice': True, 'folds': (4, 2, 1)},
                                    {'lattice': True, 'folds': (2, 4, 2)},
                                    {'lattice': True, 'folds': (4, 4, 1)},
                                    {**LATTICE, 'copies': 2},
                                    {**CONTROL, 'isr_control': 4},
                                    {**CONTROL, 'isr_control': -1},
                                    {'isr_control': 1}, {'isr_control': 3},
                                    {**CONTROL, 'isr_control': 2, 'kernel': 1},
                                    {**CONTROL, 'isr_control': 2, 'kernel': 0},
                                    {**CONTROL, 'isr_control': 3, 'shared': SHARED},
                                    {**CONTROL, 'isr_control': 3, 'shared': 5e-324},
                                    {**CONTROL, 'isr_control': 1, 'isr_cover': False},
                                    {**CONTROL, 'isr_control': 3, 'isr_shape': 1},
                                    {**CONTROL, 'isr_control': 3, 'isr_shape': 0},
                                    {**CONTROL, 'isr_control': 3, 'isr_restore': False},
                                    {**CONTROL, 'isr_control': 3, 'kl_sum': True,
                                     'kernel': 1}])
def test_writer_refuses_invalid_settings_and_keeps_old_grid(harness, tmp_path, change):
    (tmp_path / 'mint_grids').write_text('previous grid\n')
    result = g.run_harness(harness, tmp_path, 'write', 1, 3, {**g.SETTINGS, **change})
    assert result.returncode != 0 and g.stops(result) == [g.SETTINGS_INVALID]
    assert (tmp_path / 'mint_grids').read_text() == 'previous grid\n'


def test_invalid_settings_ignored_outside_mode3(harness, tmp_path):
    grid = written(harness, tmp_path, mode=0, settings={**g.SETTINGS, 'ratio': 0.5, 'copies': 2,
                                                         'screen': 3, 'pt0': -1.0, 'ordering': 3,
                                                         'shared': -1.0, 'fsr_ptmin': FSR,
                                                         'ordered': True,
                                                         'sudakov_remnant': False,
                                                         'lattice': True,
                                                         'isr_control': 4})
    assert g.read_marker(grid) is None
    grid = written(harness, tmp_path / 'c', mode=0, settings={**g.SETTINGS, 'isr_control': 3})
    assert g.read_marker(grid) is None


# -------------------------------------------------------- round trips ---

@pytest.mark.parametrize('s', [g.SETTINGS, ODD, ODD_ORDERED], ids=['defaults', 'odd', 'ordered'])
def test_write_read_round_trip(harness, tmp_path, s):
    grid = written(harness, tmp_path / 'w', settings=s)
    assert g.decode(g.read_marker(grid)) == {'version': g.VERSION, **s}
    assert accepted(read(harness, tmp_path / 'r', grid, settings=s))


def test_combiner_is_this_checkout():
    """The split-grid tests below never skip: they need this checkout's
    combiner, imported whatever PYTHONPATH says."""
    command = g.combiner()
    assert Path(sys.modules[command.__module__].__file__).resolve() == \
        g.ROOT / 'madgraph/interface/amcatnlo_run_interface.py'


def combined_splits(harness, root, settings, splits=2):
    """Write split grids with the Fortran writer, combine them with the real
    combiner and return (combined grid, grid of the first split)."""
    directories = []
    for split in range(1, splits + 1):
        directory = root / f'all_G1_{split}'
        written(harness, directory, settings=settings)
        directories.append(directory)
    return g.combine(directories, root / 'all_G1'), (directories[0] / 'mint_grids').read_text()


def ide_rows(grid):
    return [r for r in grid.splitlines() if r.startswith('IDE')]


def test_split_combination_keeps_all_bits(harness, tmp_path):
    combined, split = combined_splits(harness, tmp_path, ODD, splits=3)
    assert g.read_marker(combined) == g.encode(ODD)
    assert len(ide_rows(combined)[-1].split()) == 2 + g.LENGTH
    assert ide_rows(combined) == ide_rows(split)
    # The combined grid differs from a split only in its summed rows.
    assert [r.split()[0] for r in combined.splitlines()] == [r.split()[0] for r in split.splitlines()]
    assert accepted(read(harness, tmp_path / 'r', combined, settings=ODD))
    # One ulp of any double after combination is still caught, as is any
    # change of a setting, in either direction.
    failures = []
    for field in g.DOUBLES:
        for direction in (math.inf, 0.0):
            changed = {**ODD, field: math.nextafter(ODD[field], direction)}
            result = read(harness, tmp_path / f'r_{field}_{direction}', combined, settings=changed)
            if not rejected_with(result, g.DIFFERENT):
                failures.append((field, direction, g.stops(result)))
    for field in set(g.CARD) - set(g.DOUBLES):
        odd, default = away(field)
        assert odd[field] != default[field] == g.SETTINGS[field]
        combined_odd = combined if odd == ODD else combined_splits(
            harness, tmp_path / f'odd_{field}', odd)[0]
        result = read(harness, tmp_path / f'r_{field}', combined_odd, settings=default)
        if not rejected_with(result, g.DIFFERENT):
            failures.append((field, g.stops(result)))
        combined_default, _ = combined_splits(harness, tmp_path / f'default_{field}', default)
        assert accepted(read(harness, tmp_path / f'd_{field}', combined_default, settings=default))
        result = read(harness, tmp_path / f'o_{field}', combined_default, settings=odd)
        if not rejected_with(result, g.DIFFERENT):
            failures.append((field, 'reverse', g.stops(result)))
    assert not failures, failures


def away(field):
    """Valid settings with field away from its default and the same settings
    with field at its default, differing in field alone: ODD, but for
    deltar_ordered ODD_ORDERED, and for deltar_ordering ODD with fsr_ptmin off
    (ordering 0 forbids it). ISR restoration needs remnant survival and
    an unprojected, regulated ISR target."""
    odd = {'ordered': ODD_ORDERED, 'ordering': {**ODD, 'fsr_ptmin': 0.0},
           'evolution': {**ODD, 'running': True, 'pdf': True, 'evolution': 3},
           'shower_pdf': {**ODD, **SHOWER_SETTINGS[-1]},
           'isr_shape': {**ODD, **V8_SETTINGS[-1]},
           'lattice': {**ODD, **LATTICE},
           'label_average': {**ODD, **AVERAGE},
           'isr_control': {**ODD, **CONTROL, 'isr_control': 3},
           'isr_restore': {**ODD, 'sudakov_remnant': True, 'project': False,
                           'isr_restore': True}}.get(field, ODD)
    default = {**odd, field: g.SETTINGS[field]}
    assert consistent(odd) and consistent(default)
    return odd, default


def test_split_combination_of_every_new_setting(harness, tmp_path):
    """Fortran writer -> combiner -> Fortran reader for every combination of
    settings introduced in versions 2 to 11."""
    failures = []
    for k, new in enumerate(ALL_NEW):
        s = {**ODD, **new}
        combined, split = combined_splits(harness, tmp_path / f'c{k}', s)
        if g.read_marker(combined) != g.encode(s) or ide_rows(combined) != ide_rows(split):
            failures.append((new, 'row', ide_rows(combined)))
        if not accepted(read(harness, tmp_path / f'c{k}/r', combined, settings=s)):
            failures.append((new, 'read'))
    assert not failures, failures


def test_combiner_refuses_splits_of_different_versions(harness, old_harness, tmp_path):
    """An older split cannot be combined with a version 11 grid, even at the defaults."""
    g.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
    version, old = old_harness
    s = {**ODD, 'shared': 0.0, 'fsr_ptmin': 0.0}
    directories = [tmp_path / 'all_G1_1', tmp_path / 'all_G1_2']
    written(harness, directories[0], settings=s)
    written(old, directories[1], settings=s)
    assert g.read_marker((directories[1] / 'mint_grids').read_text()) == g.encode(s, version=version)
    for order in (directories, directories[::-1]):
        with pytest.raises(aMCatNLOError, match='different numbers of values'):
            g.combine(order, tmp_path / 'all_G1')


def test_combiner_rejects_mixed_laws_same_schema(harness, tmp_path):
    g.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
    folders = [tmp_path / 'all_G1_1', tmp_path / 'all_G1_2']
    grid = written(harness, folders[0], settings=ODD)
    folders[1].mkdir()
    values = g.read_marker(grid)
    for index in range(1, len(values)):
        changed = list(values)
        changed[index] ^= 1
        (folders[1] / 'mint_grids').write_text(g.with_marker(grid, changed))
        for order in (folders, folders[::-1]):
            with pytest.raises(aMCatNLOError, match='Inconsistent DeltaR settings'):
                g.combine(order, tmp_path / 'all_G1')


def test_combination_of_extreme_words(harness, tmp_path):
    """Words at the int32 limits survive the Python float intermediary, and
    the Fortran reader accepts the combined row with the decoded settings."""
    base = written(harness, tmp_path / 'w')
    values = g.encode(g.SETTINGS)
    values[1:3] = g.words(g.double(-2**31, 0x3fefffff))      # low word -2**31
    values[3:5] = g.words(g.double(2**31 - 1, 0x3ff7ffff))   # low word 2**31-1
    values[19:21] = g.words(g.double(-2**31, 0x7fefffff))    # largest finite pt0 range
    values[24] = 1                                           # ordering 1, for fsr_ptmin
    values[25:27] = g.words(g.double(-1, 0x7fefffff))        # largest finite shared
    values[28:30] = g.words(g.double(2**31 - 1, 0))          # subnormal fsr_ptmin
    assert g.problem(values, current=True) == ''
    grid = g.with_marker(base, values)
    directories = []
    for split in (1, 2):
        directory = tmp_path / f'all_G1_{split}'
        directory.mkdir()
        (directory / 'mint_grids').write_text(grid)
        directories.append(directory)
    combined = g.combine(directories, tmp_path / 'all_G1')
    assert g.read_marker(combined) == values
    s = {k: v for k, v in g.decode(values).items() if k != 'version'}
    assert s['shared'] > 1e308 and s['fsr_ptmin'] > 0
    assert accepted(read(harness, tmp_path / 'r', combined, settings=s))
    for k, name in enumerate(('pt0', 'shared', 'fsr_ptmin')):
        assert rejected_with(read(harness, tmp_path / f'r2_{k}', combined,
                                  settings={**s, name: math.nextafter(s[name], 0.0)}),
                             g.DIFFERENT)


# ----------------------------------------------------- stage-2 guards ---

def guard_cases(grid):
    """(name, grid, current mode, current settings, expected stop or None)."""
    v = g.read_marker(grid)
    bare = g.without_marker(grid)
    row = lambda fields: g.with_row(bare, fields)
    s = g.SETTINGS
    cases = [('unchanged', grid, 3, s, None),
             ('missing row (mode 3)', bare, 3, s, g.MISSING)]
    cases += [(f'row with deltar_mode {m}', grid, m, s, g.UNEXPECTED) for m in (0, 1, 2)]
    # Current settings differing from the grid, one at a time.
    for field, value in (('qcut', math.nextafter(1.0, 2)), ('ratio', math.nextafter(1.5, 0)),
                         ('density', 2.0), ('running', not s['running']), ('explicit_sum', False),
                         ('kl_sum', True), ('copies', 2), ('folds', (2, 1, 1)),
                         ('folds', (1, 2, 1)), ('folds', (1, 1, 2)), ('kernel', 0),
                         ('kernel', 2), ('sudakov_remnant', not s['sudakov_remnant']),
                         ('run_hard', not s['run_hard']),
                         ('screen', 0), ('screen', 2), ('pt0', 5e-324), ('pt0', PT0),
                         ('project', True), ('dipoles', False), ('pdf', False),
                         ('ordering', 1), ('shared', 5e-324), ('shared', SHARED),
                         ('ordered', True), ('fsr_ptmin', FSR), ('isr_cover', True),
                         ('folds', g.LATTICE_FOLDS)):
        cases.append((f'current {field}={value}', grid, 3, {**s, field: value}, g.DIFFERENT))
    # Reject older schemas even at the current length, and truncated current
    # rows even if they have the correct length for an older version.
    for version in OLD:
        old = g.encode(s, version=version)
        cases += [(f'version {version} row', row(old), 3, s, g.VERSIONED),
                  (f'version {version} row, {g.LENGTH} fields', row([version, *v[1:]]),
                   3, s, g.VERSIONED),
                  (f'version {version} row with version {g.VERSION}', row([g.VERSION, *old[1:]]),
                   3, s, g.MALFORMED)]
    # Grid rows that must not parse or validate.
    for field in g.FIELDS[1:]:
        values = g.altered(v, field)
        expected = (g.VERSIONED if field == 'version' else
                    g.INVALID if g.problem(values, current=True) else None)
        if expected == g.VERSIONED:
            cases.append(('grid version altered', row(values), 3, s, g.VERSIONED))
        elif expected is None:
            cases.append((f'grid {field} altered', row(values), 3, s, g.DIFFERENT))
        else:
            cases.append((f'grid {field} altered (invalid)', row(values), 3, s, g.INVALID))
    cases += [
        ('duplicate row', grid.replace('POL 1\n', 'IDE 18 ' + ' '.join(map(str, v)) + '\nPOL 1\n', 1),
         3, s, g.DUPLICATE),
        ('trailing token', row(v + [0]), 3, s, g.MALFORMED),
        ('trailing word', row(v + ['x']), 3, s, g.MALFORMED),
        ('short row', row(v[:-1]), 3, s, g.MALFORMED),
        ('empty row', row([]), 3, s, g.MALFORMED),
        ('null field', row(v[:-1] + [',']), 3, s, g.MALFORMED),
        ('slash terminator', row(v[:-1] + ['/']), 3, s, g.MALFORMED),
        ('repeat count', row([1, '2*0'] + v[3:]), 3, s, g.MALFORMED),
        ('real field', row(v[:-1] + ['1.0']), 3, s, g.MALFORMED),
        ('overflow', row(v[:-1] + ['99999999999']), 3, s, g.MALFORMED),
        ('version 13', row([13] + v[1:]), 3, s, g.VERSIONED),
        ('version 13 short', row([13]), 3, s, g.VERSIONED),
        ('version 0', row([0] + v[1:]), 3, s, g.VERSIONED),
        ('NaN qcut', row(v[:1] + g.words(math.nan) + v[3:]), 3, s, g.INVALID),
        ('Inf density', row(v[:5] + g.words(math.inf) + v[7:]), 3, s, g.INVALID),
        ('negative zero qcut', row(v[:1] + g.words(-0.0) + v[3:]), 3, s, g.INVALID),
        ('negative qcut', row(v[:1] + g.words(-1.0) + v[3:]), 3, s, g.INVALID),
        ('zero qcut', row(v[:1] + g.words(0.0) + v[3:]), 3, s, g.INVALID),
        ('ratio below 1', row(v[:3] + g.words(0.999) + v[5:]), 3, s, g.INVALID),
        ('density below 1', row(v[:5] + g.words(0.999) + v[7:]), 3, s, g.INVALID),
        ('logical 2', row(v[:7] + [2] + v[8:]), 3, s, g.INVALID),
        ('fold 0', row(v[:12] + [0] + v[13:]), 3, s, g.INVALID),
        ('copies 2', row(v[:11] + [2] + v[12:]), 3, s, g.INVALID),
        ('kernel 3', row(v[:15] + [3] + v[16:]), 3, s, g.INVALID),
        ('kernel -1', row(v[:15] + [-1] + v[16:]), 3, s, g.INVALID),
        ('sudakov_remnant 2', row(v[:16] + [2] + v[17:]), 3, s, g.INVALID),
        ('run_hard -1', row(v[:17] + [-1] + v[18:]), 3, s, g.INVALID),
        ('screen 3', row(v[:18] + [3] + v[19:]), 3, s, g.INVALID),
        ('screen -1', row(v[:18] + [-1] + v[19:]), 3, s, g.INVALID),
        ('NaN pt0', row(v[:19] + g.words(math.nan) + v[21:]), 3, s, g.INVALID),
        ('Inf pt0', row(v[:19] + g.words(math.inf) + v[21:]), 3, s, g.INVALID),
        ('negative zero pt0', row(v[:19] + g.words(-0.0) + v[21:]), 3, s, g.INVALID),
        ('negative pt0', row(v[:19] + g.words(-5e-324) + v[21:]), 3, s, g.INVALID),
        ('project 2', row(v[:21] + [2] + v[22:]), 3, s, g.INVALID),
        ('dipoles -1', row(v[:22] + [-1] + v[23:]), 3, s, g.INVALID),
        ('pdf 2', row(v[:23] + [2] + v[24:]), 3, s, g.INVALID),
        ('ordering 3', row(v[:24] + [3] + v[25:]), 3, s, g.INVALID),
        ('ordering -1', row(v[:24] + [-1] + v[25:]), 3, s, g.INVALID),
        ('NaN shared', row(v[:25] + g.words(math.nan) + v[27:]), 3, s, g.INVALID),
        ('Inf shared', row(v[:25] + g.words(math.inf) + v[27:]), 3, s, g.INVALID),
        ('negative zero shared', row(v[:25] + g.words(-0.0) + v[27:]), 3, s, g.INVALID),
        ('negative shared', row(v[:25] + g.words(-SHARED) + v[27:]), 3, s, g.INVALID),
        ('isr_cover 2', row(v[:30] + [2] + v[31:]), 3, s, g.INVALID),
        ('isr_cover -1', row(v[:30] + [-1] + v[31:]), 3, s, g.INVALID),
        ('isr_restore 2', row(v[:31] + [2] + v[32:]), 3, s, g.INVALID),
        ('hf_guard 2', row(v[:32] + [2] + v[33:]), 3, s, g.INVALID),
        ('born_scales 2', row(v[:33] + [2] + v[34:]), 3, s, g.INVALID),
        ('lattice 2', row(v[:36] + [2] + v[37:]), 3, s, g.INVALID),
        ('lattice -1', row(v[:36] + [-1] + v[37:]), 3, s, g.INVALID),
        ('lattice without its folds', row(v[:36] + [1] + v[37:]), 3, s, g.INVALID),
        ('lattice with folds 4 4 1', row(v[:12] + [4, 4, 1] + v[15:36] + [1] + v[37:]), 3, s,
         g.INVALID),
        ('lattice with its folds', row(v[:12] + [4, 4, 2] + v[15:36] + [1] + v[37:]), 3, s,
         g.DIFFERENT),
        ('current lattice', grid, 3, {**s, 'lattice': True}, g.DIFFERENT),
        # The grid is at the defaults (screen 1, remnant, not ordered), so
        # the label average alone is a valid but different row.
        ('label_average 2', row(v[:37] + [2] + v[38:]), 3, s, g.INVALID),
        ('label_average -1', row(v[:37] + [-1] + v[38:]), 3, s, g.INVALID),
        ('label_average on', row(v[:37] + [1] + v[38:]), 3, s, g.DIFFERENT),
        ('current label_average', grid, 3, {**s, 'label_average': True}, g.DIFFERENT),
        ('label_average with screen 0', row(v[:18] + [0] + v[19:37] + [1] + v[38:]), 3, s,
         g.INVALID),
        ('label_average with screen 2', row(v[:18] + [2] + v[19:37] + [1] + v[38:]), 3, s,
         g.INVALID),
        ('label_average without remnant', row(v[:16] + [0] + v[17:37] + [1] + v[38:]), 3, s,
         g.INVALID),
        ('label_average and ordered', row(v[:27] + [1] + v[28:37] + [1] + v[38:]), 3, s,
         g.INVALID),
        ('label_average with lattice', row(v[:12] + [4, 4, 2] + v[15:36] + [1, 1] + v[38:]),
         3, s, g.DIFFERENT),
        # The grid is at the defaults: a nonzero ISR control alone is invalid
        # there, and valid but different with its needs met.
        ('isr_control 4', row(g.encode({**s, **CONTROL, 'isr_control': 4})), 3, s, g.INVALID),
        ('isr_control -1', row(g.encode({**s, **CONTROL, 'isr_control': -1})), 3, s, g.INVALID),
        ('isr_control on without its needs', row(v[:38] + [1]), 3, s, g.INVALID),
        ('current isr_control', grid, 3, {**s, 'isr_control': 2}, g.DIFFERENT),
        ('kl_sum on', row(v[:10] + [1] + v[11:]), 3, s, g.DIFFERENT),
        ('kl_sum 2', row(v[:10] + [2] + v[11:]), 3, s, g.INVALID),
        ('kl_sum on with the control', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                     'kl_sum': True})), 3, s, g.DIFFERENT),
        ('version 10 row with kl_sum', row(g.encode({**s, 'kl_sum': True}, version=10)), 3, s,
         g.VERSIONED),
        ('isr_control 1 with its needs', row(g.encode({**s, **CONTROL, 'isr_control': 1})),
         3, s, g.DIFFERENT),
        ('isr_control 2 with its needs', row(g.encode({**s, **CONTROL, 'isr_control': 2})),
         3, s, g.DIFFERENT),
        ('isr_control 3 with its needs', row(g.encode({**s, **CONTROL, 'isr_control': 3})),
         3, s, g.DIFFERENT),
        ('isr_control with kernel 1', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'kernel': 1})), 3, s, g.INVALID),
        ('isr_control with kernel 0', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'kernel': 0})), 3, s, g.INVALID),
        ('isr_control with shared SHARED', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'shared': SHARED})), 3, s, g.INVALID),
        ('isr_control with isr_cover False', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'isr_cover': False})), 3, s, g.INVALID),
        ('isr_control with isr_shape 1', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'isr_shape': 1})), 3, s, g.INVALID),
        ('isr_control with isr_shape 0', row(g.encode({**s, **CONTROL, 'isr_control': 3,
                                                       'isr_shape': 0})), 3, s, g.INVALID),
        ('isr_shape -1', row(g.encode(dict(V8_SETTINGS[0], isr_shape=-1))), 3, s, g.INVALID),
        ('isr_shape 3', row(g.encode(dict(V8_SETTINGS[0], isr_shape=3))), 3, s, g.INVALID),
        ('isr_shape without restoration', row(g.encode(dict(s, isr_shape=2))), 3, s, g.INVALID),
        ('evolution 4', row(v[:34] + [4] + v[35:]), 3, s, g.INVALID),
        ('shower_pdf 3', row(g.encode({**s, **SHOWER_SETTINGS[-1], 'shower_pdf': 3})), 3, s, g.INVALID),
        ('shower_pdf without shower PDF', row(g.encode({**s, **SHOWER_SETTINGS[-1], 'evolution': 1})),
         3, s, g.INVALID),
        ('shower_pdf and run_hard', row(g.encode({**s, **SHOWER_SETTINGS[-1], 'run_hard': True})),
         3, s, g.INVALID),
        ('shower_pdf and kl_sum', row(g.encode({**s, **SHOWER_SETTINGS[-1], 'kl_sum': True})),
         3, s, g.INVALID),
        ('evolution -1', row(v[:34] + [-1] + v[35:]), 3, s, g.INVALID),
        ('evolution and fixed scales', row(g.encode(dict(s, evolution=1, running=False, ordering=2))),
         3, s, g.INVALID),
        ('evolution and beam ordering', row(g.encode(dict(s, evolution=1, running=True, ordering=0))),
         3, s, g.INVALID),
        ('evolution without pdf', row(g.encode(dict(s, evolution=2, running=True, ordering=1, pdf=False))),
         3, s, g.INVALID),
        ('ordered 2', row(v[:27] + [2] + v[28:]), 3, s, g.INVALID),
        ('ordered -1', row(v[:27] + [-1] + v[28:]), 3, s, g.INVALID),
        ('ordered without remnant', row(v[:16] + [0] + v[17:27] + [1] + v[28:]), 3, s,
         g.INVALID),
        ('NaN fsr_ptmin', row(v[:24] + [1] + v[25:28] + g.words(math.nan) + v[30:]), 3, s, g.INVALID),
        ('Inf fsr_ptmin', row(v[:28] + g.words(math.inf) + v[30:]), 3, s, g.INVALID),
        ('negative zero fsr_ptmin', row(v[:28] + g.words(-0.0) + v[30:]), 3, s, g.INVALID),
        ('negative fsr_ptmin', row(v[:24] + [1] + v[25:28] + g.words(-FSR) + v[30:]), 3, s, g.INVALID),
        ('fsr_ptmin without evolution ordering', row(v[:28] + g.words(5e-324) + v[30:]), 3, s, g.INVALID),
        ('fsr_ptmin with ordering 1', row(v[:24] + [1] + v[25:28] + g.words(FSR) + v[30:]), 3, s,
         g.DIFFERENT),
        # Only one word of a version 4 double changed (the other kept).
        ('shared low word', row(v[:25] + [1, v[26]] + v[27:]), 3, s, g.DIFFERENT),
        ('shared high word', row(v[:25] + [v[25], 0x3ff00000] + v[27:]), 3, s, g.DIFFERENT),
        ('fsr_ptmin low word', row(v[:24] + [1] + v[25:28] + [1, v[29]] + v[30:]), 3, s, g.DIFFERENT),
        ('fsr_ptmin high word', row(v[:24] + [1] + v[25:29] + [0x3ff00000] + v[30:]), 3, s,
         g.DIFFERENT),
    ]
    assert all(len(g.read_marker(c[1]) or []) in (0, g.LENGTH) for c in cases
               if c[4] in (None, g.DIFFERENT, g.INVALID))
    return cases


def test_guard_cases_are_distinct_and_one_change_each(harness, tmp_path):
    grid = written(harness, tmp_path)
    cases = guard_cases(grid)
    names = [c[0] for c in cases]
    assert len(set(names)) == len(names)
    for name, trial, mode, settings, expected in cases:
        changed = [trial != grid, mode != 3, settings != g.SETTINGS]
        assert sum(changed) == (0 if expected is None else 1), name
    # The grid is at the defaults, so every current row case needs the
    # row changes it names (for instance ordering 1 to allow fsr_ptmin).
    assert g.read_marker(grid) == g.encode(g.SETTINGS)


def test_stage2_guards(harness, tmp_path):
    grid = written(harness, tmp_path / 'w')
    failures = []
    for k, (name, trial, mode, settings, expected) in enumerate(guard_cases(grid)):
        result = read(harness, tmp_path / f'case{k}', trial, mode=mode, settings=settings,
                      strength=0.3 if mode == 2 else 0.0)
        ok = accepted(result) if expected is None else rejected_with(result, expected)
        if not ok:
            failures.append(f'{name}: expected {expected!r}, got rc={result.returncode} '
                            f'{g.stops(result)} {result.stdout[-300:]} {result.stderr[-300:]}')
    assert not failures, '\n'.join(failures)


def test_python_validator_matches_fortran(harness, tmp_path):
    grid = written(harness, tmp_path / 'w')
    for k, (name, trial, mode, settings, expected) in enumerate(guard_cases(grid)):
        if expected not in (g.INVALID, g.DIFFERENT) or name.startswith('current'):
            continue
        assert bool(g.problem(g.read_marker(trial), current=True)) is (expected == g.INVALID), name


@pytest.mark.parametrize('name', ['duplicate row', 'trailing token', 'version 13', 'copies 2',
                                  'version 1 row', 'version 2 row', 'version 3 row', 'kernel 3',
                                  'screen 3', 'NaN pt0', 'ordering 3', 'NaN shared', 'ordered 2',
                                  'ordered without remnant', 'fsr_ptmin without evolution ordering',
                                  'version 3 row with version 11', 'version 4 row', 'version 5 row',
                                  'version 6 row', 'version 7 row', 'version 7 row with version 11',
                                  'version 8 row', 'version 8 row with version 11',
                                  'version 9 row', 'version 9 row with version 11',
                                  'version 10 row', 'version 10 row with version 11',
                                  'version 10 row with kl_sum', 'isr_control 4',
                                  'isr_control on without its needs', 'isr_control with kernel 1',
                                  'isr_control with shared SHARED',
                                  'isr_control with isr_cover False',
                                  'isr_control with isr_shape 1', 'kl_sum 2', 'lattice 2',
                                  'label_average 2', 'label_average with screen 2',
                                  'label_average without remnant', 'label_average and ordered',
                                  'lattice without its folds', 'lattice with folds 4 4 1',
                                  'isr_shape -1', 'isr_shape 3', 'isr_shape without restoration',
                                  'isr_cover 2', 'isr_restore 2', 'hf_guard 2', 'born_scales 2'])
def test_rows_are_validated_at_step1_too(harness, tmp_path, name):
    grid = written(harness, tmp_path / 'w')
    case = next(c for c in guard_cases(grid) if c[0] == name)
    result = read(harness, tmp_path / 'r', case[1], imode=1)
    assert rejected_with(result, case[4])


@pytest.mark.parametrize('mode', [0, 1, 2, 3])
def test_step0_grids_feed_step1_in_every_mode(harness, tmp_path, mode):
    """Step 1 (imode=1) reads marker-free step-0 grids whatever deltar_mode;
    only generation compares the IDE 18 settings."""
    grid = written(harness, tmp_path / 'w', imode=0, mode=mode, strength=0.3)
    assert 'IDE' not in grid
    assert accepted(read(harness, tmp_path / 'r', grid, mode=mode, imode=1, strength=0.3))


def test_old_modes_unchanged(harness, tmp_path):
    """Mode 2 grids keep IDE 16 and generate with mode 2; mode 3 rejects them."""
    grid2 = written(harness, tmp_path / 'w2', mode=2, strength=0.3, cap=1.0)
    assert accepted(read(harness, tmp_path / 'r2', grid2, mode=2, strength=0.3, cap=1.0))
    assert rejected_with(read(harness, tmp_path / 'r3', grid2, mode=3), g.MISSING)
    grid0 = written(harness, tmp_path / 'w0', mode=0)
    assert accepted(read(harness, tmp_path / 'r0', grid0, mode=0))
    assert accepted(read(harness, tmp_path / 'r1', grid0, mode=1))


# ----------------------------------------------------- older schemas ---

@pytest.mark.parametrize('version', OLD)
def test_older_rows_never_generate(harness, tmp_path, version):
    """A historical row of otherwise identical settings is refused at
    imode=2 whatever the new settings, including the defaults that reproduce
    the earlier mode 3 (for version 3: shared, ordered and fsr_ptmin off), and
    also at imode=1 and outside mode 3."""
    failures = []
    for k, new in enumerate([{}, {'shared': 0.0, 'fsr_ptmin': 0.0}] + ALL_NEW):
        current = {**ODD, **new}
        old = g.encode(current, version=version)
        grid = g.with_marker(written(harness, tmp_path / f'w{k}', mode=0), old)
        for imode, mode in ((2, 3), (1, 3), (2, 0)):
            result = read(harness, tmp_path / f'r{k}_{imode}{mode}', grid, mode=mode,
                          imode=imode, settings=current)
            if not (rejected_with(result, g.VERSIONED)
                    and all(note in result.stdout for note in NOTES[version])):
                failures.append((new, imode, mode, result.stdout[-400:]))
    assert not failures, failures


def test_older_writer_grids_are_refused(harness, old_harness, tmp_path):
    """Older grids generate with their own reader and are refused by this one,
    even when the newer settings are at their defaults."""
    version, old = old_harness
    off = {k: g.SETTINGS[k] for k in g.ADDED[4]}
    for k, s in enumerate((g.SETTINGS, ODD, {**ODD, **off}, EARLIER_DEFAULTS,
                           *({**ODD, **n} for n in NEW_SETTINGS))):
        grid = written(old, tmp_path / f'w{k}', settings=s)
        assert g.read_marker(grid) == g.encode(s, version=version)
        assert g.problem(g.read_marker(grid)) == ''      # still analysable offline
        assert g.decode(g.read_marker(grid)) == {'version': version, **kept(s, version)}
        assert accepted(read(old, tmp_path / f'old{k}', grid, settings=s))
        result = read(harness, tmp_path / f'new{k}', grid, settings=s)
        assert rejected_with(result, g.VERSIONED)
        assert all(note in result.stdout for note in NOTES[version])
        # Same refusal at step 1 (a restart cannot quietly carry the row over).
        assert rejected_with(read(harness, tmp_path / f'step1_{k}', grid, settings=s, imode=1),
                             g.VERSIONED)
        # Apart from the IDE 18 row the two writers agree.
        assert g.without_marker(grid) == g.without_marker(
            written(harness, tmp_path / f'v4_{k}', settings=s))


def test_current_grids_are_refused_by_older_readers(harness, old_harness, tmp_path):
    """An older reader must reject every current grid at steps 1 and 2."""
    version, old = old_harness
    failures = []
    for k, new in enumerate([{}, {'shared': 0.0, 'fsr_ptmin': 0.0}] + ALL_NEW):
        s = {**ODD, **new}
        grid = written(harness, tmp_path / f'w{k}', settings=s)
        assert g.read_marker(grid) == g.encode(s)
        for imode in (2, 1):
            result = read(old, tmp_path / f'r{k}_{imode}', grid, settings=s, imode=imode)
            if not rejected_with(result, g.VERSIONED):
                failures.append((new, imode, g.stops(result)))
    assert not failures, failures


def test_new_settings_change_is_caught_both_ways(harness, tmp_path):
    """Every pair of distinct version 2 setting combinations: the grid of one
    does not generate with the other."""
    grids = {k: written(harness, tmp_path / f'w{k}', settings={**ODD, **n})
             for k, n in enumerate(NEW_SETTINGS)}
    failures = []
    for (a, grid), (b, new) in itertools.product(grids.items(), enumerate(NEW_SETTINGS)):
        result = read(harness, tmp_path / f'r{a}_{b}', grid, settings={**ODD, **new})
        ok = accepted(result) if a == b else rejected_with(result, g.DIFFERENT)
        if not ok:
            failures.append((NEW_SETTINGS[a], new, g.stops(result)))
    assert not failures, failures


def neighbours(new):
    """Fields introduced by v3, including today's ordering values."""
    result = []
    for name, values in (('screen', g.SCREENS), ('pt0', (0.0, PT0)), ('project', (False, True)),
                         ('dipoles', (True, False)), ('pdf', (True, False)),
                         ('ordering', g.ORDERINGS)):
        result += [{**new, name: v} for v in values if v != new[name]]
    return result


def test_version3_settings_change_is_caught_both_ways(harness, tmp_path):
    """The grid of every version 3 setting combination generates with its own
    settings and with no combination that differs in one setting. Being
    neighbours is symmetric, so each mismatch is tried in both directions."""
    grids = {}
    for k, new in enumerate(V3_SETTINGS):
        grids[k] = written(harness, tmp_path / f'w{k}', settings={**ODD, **new})
    assert all(g.read_marker(grid) == g.encode({**ODD, **new})
               for grid, new in zip(grids.values(), V3_SETTINGS))
    failures = []
    for k, new in enumerate(V3_SETTINGS):
        others = neighbours(new)
        assert len(others) == 8 and all(o in V3_SETTINGS for o in others)
        for j, current in enumerate([new] + others):
            result = read(harness, tmp_path / f'r{k}_{j}', grids[k], settings={**ODD, **current})
            ok = accepted(result) if j == 0 else rejected_with(result, g.DIFFERENT)
            if not ok:
                failures.append((new, current, g.stops(result)))
    assert not failures, failures


def neighbours4(new):
    """Valid version 4 combinations (V4_SETTINGS) that differ from new in one
    of its settings."""
    result = []
    for name, values in (('shared', (0.0, SHARED)), ('ordered', (False, True)),
                         ('fsr_ptmin', (0.0, FSR)), ('sudakov_remnant', (False, True)),
                         ('ordering', g.ORDERINGS)):
        result += [n for n in ({**new, name: v} for v in values if v != new[name])
                   if n in V4_SETTINGS]
    return result


def test_version4_settings_change_is_caught_both_ways(harness, tmp_path):
    """The grid of every valid version 4 combination generates with its own
    settings and with no valid combination that differs in one setting (both
    directions, as being neighbours is symmetric). A version 3 grid of the same
    settings with the version 4 settings off never generates."""
    grids = {k: written(harness, tmp_path / f'w{k}', settings={**ODD, **n})
             for k, n in enumerate(V4_SETTINGS)}
    assert all(g.read_marker(grid) == g.encode({**ODD, **new})
               for grid, new in zip(grids.values(), V4_SETTINGS))
    failures = []
    pairs = 0
    for k, new in enumerate(V4_SETTINGS):
        others = neighbours4(new)
        assert others and all(o in V4_SETTINGS for o in others)
        pairs += len(others)
        for j, current in enumerate([new] + others):
            result = read(harness, tmp_path / f'r{k}_{j}', grids[k], settings={**ODD, **current})
            ok = accepted(result) if j == 0 else rejected_with(result, g.DIFFERENT)
            if not ok:
                failures.append((new, current, g.stops(result)))
        old = g.with_marker(grids[k], g.encode({**ODD, **new}, version=3))
        result = read(harness, tmp_path / f'v3_{k}', old, settings={**ODD, **new})
        if not rejected_with(result, g.VERSIONED):
            failures.append((new, 'version 3', g.stops(result)))
    assert pairs % 2 == 0
    assert not failures, failures


@pytest.mark.parametrize('qcut', [0.5, 1.0, 10.0])
def test_isr_shape_changes_are_caught_both_ways(harness, tmp_path, qcut):
    """Only identical shapes can generate, even above the shaping interval."""
    for saved in V8_SETTINGS:
        s = dict(saved, qcut=qcut)
        grid = written(harness, tmp_path / 'w', settings=s)
        assert g.read_marker(grid) == g.encode(s)
        for shape in (0, 1, 2):
            result = read(harness, tmp_path / 'r', grid, settings=dict(s, isr_shape=shape))
            if saved['isr_shape'] == shape:
                assert accepted(result)
            else:
                assert rejected_with(result, g.DIFFERENT)
                assert f"isr_shape={saved['isr_shape']}" in result.stdout
                assert f'isr_shape={shape}' in result.stdout
        if s['isr_shape']:
            invalid = dict(s, isr_restore=False)
            assert g.problem(g.encode(invalid), current=True) == 'isr_shape requires isr_restore'
            result = read(harness, tmp_path / 'r', g.with_marker(grid, g.encode(invalid)), settings=s)
            assert rejected_with(result, g.INVALID)
            assert 'deltar_isr_shape requires deltar_isr_restore' in result.stdout


def test_partially_changed_split_grids_are_refused(harness, tmp_path):
    """Splits that agree but for one version 4 setting (or one word of it)
    are not combined, whichever split comes first."""
    g.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
    base = {**ODD, 'shared': 0.0, 'fsr_ptmin': 0.0, 'ordered': False}
    changes = [{'shared': SHARED}, {'shared': 5e-324}, {'fsr_ptmin': FSR},
               {'ordered': True, 'sudakov_remnant': True}]
    for k, change in enumerate(changes):
        a, b = tmp_path / f'{k}/all_G1_1', tmp_path / f'{k}/all_G1_2'
        written(harness, a, settings=base if 'sudakov_remnant' not in change
                else {**base, 'sudakov_remnant': True})
        written(harness, b, settings={**base, **change})
        for order in ([a, b], [b, a]):
            with pytest.raises(aMCatNLOError, match='Inconsistent DeltaR settings'):
                g.combine(order, tmp_path / f'{k}/all_G1')


def test_isr_control_guards_at_the_writer(harness, tmp_path):
    """Every control with every subset of its four needs broken: the writer
    stores exactly the valid combinations (the control off accepts any) and
    refuses the others before touching the previous grid; the reader takes a
    valid one back."""
    failures = []
    for k, (n, ok) in enumerate(V11_GUARDS):
        s = {**g.SETTINGS, **n}
        directory = tmp_path / f'w{k}'
        directory.mkdir()
        (directory / 'mint_grids').write_text('previous grid\n')
        result = g.run_harness(harness, directory, 'write', 1, 3, s)
        grid = (directory / 'mint_grids').read_text()
        if ok:
            if result.returncode or g.read_marker(grid) != g.encode(s) or \
                    not accepted(read(harness, tmp_path / f'r{k}', grid, settings=s)):
                failures.append((n, 'valid', g.stops(result)))
        elif not (result.returncode and g.stops(result) == [g.SETTINGS_INVALID]
                  and grid == 'previous grid\n' and CONTROL_RULE_TEXT in result.stdout):
            failures.append((n, 'invalid', g.stops(result), result.stdout[-300:]))
    assert not failures, failures


CONTROL_RULE_TEXT = 'deltar_isr_control requires kernel=2, shared=0, isr_cover, isr_shape=2'


def test_isr_control_and_kl_changes_are_caught_both_ways(harness, tmp_path):
    """On the 4 4 2 folds with and without the lattice and the label average,
    a grid of each ISR control and KL sum generates with its own settings
    only: another control or the other KL sum is refused, in both directions
    (every ordered pair is tried)."""
    grids = {k: written(harness, tmp_path / f'w{k}', settings={**ODD, **n})
             for k, n in enumerate(V11_SETTINGS)}
    failures = []
    for (a, grid), (b, other) in itertools.product(grids.items(), enumerate(V11_SETTINGS)):
        saved = V11_SETTINGS[a]
        if any(saved[k] != other[k] for k in ('lattice', 'label_average')):
            continue
        result = read(harness, tmp_path / f'r{a}_{b}', grid, settings={**ODD, **other})
        ok = accepted(result) if a == b else rejected_with(result, g.DIFFERENT)
        if not ok:
            failures.append((saved, other, g.stops(result)))
        elif a != b and saved['isr_control'] != other['isr_control']:
            assert f"isr_control={saved['isr_control']}" in result.stdout
            assert f"isr_control={other['isr_control']}" in result.stdout
    assert not failures, failures


def test_combiner_refuses_splits_of_different_control_or_kl(harness, tmp_path):
    """Splits that differ in the ISR control or the KL sum alone are not
    combined, whichever comes first; equal splits are, keeping both words."""
    g.combiner()
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
    base = {**ODD, **CONTROL, **AVERAGE, **LATTICE, 'isr_control': 1}
    for kl in (False, True):
        combined, split = combined_splits(harness, tmp_path / f'same{int(kl)}',
                                          {**base, 'kl_sum': kl})
        assert g.read_marker(combined) == g.encode({**base, 'kl_sum': kl})
        assert g.read_marker(combined)[10] == int(kl) and g.read_marker(combined)[38] == 1
        assert accepted(read(harness, tmp_path / f'same{int(kl)}/r', combined,
                             settings={**base, 'kl_sum': kl}))
    changes = [{'kl_sum': True}, {'isr_control': 0}, {'isr_control': 2}, {'isr_control': 3},
               {'isr_control': 3, 'kl_sum': True}]
    for k, change in enumerate(changes):
        a, b = tmp_path / f'{k}/all_G1_1', tmp_path / f'{k}/all_G1_2'
        written(harness, a, settings=base)
        written(harness, b, settings={**base, **change})
        for order in ([a, b], [b, a]):
            with pytest.raises(aMCatNLOError, match='Inconsistent DeltaR settings'):
                g.combine(order, tmp_path / f'{k}/all_G1')


# ------------------------------------------------- run.inc contract ---

def test_fortran_commons_match_run_inc():
    """deltar3_grid_marker repeats the run.inc commons of the mode 3 inputs."""
    source = g.MINT.read_text()
    body = g.extract(source, 'deltar3_grid_marker')
    commons = dict(re.findall(r'common\s*/(\w+)/\s*(\w+)', body))
    names = set(g.INPUTS)
    assert set(commons.values()) == names
    assert all(block == 'c_' + name for block, name in commons.items())
    kinds = {}
    for kind, declared in re.findall(r'(?m)^\s*(integer|double precision|logical)\s*::\s*(.+)$', body):
        kinds.update({n.strip(): kind for n in declared.split(',')})
    run_inc = g.RUN_INC.read_text()
    found = {name: kind.lower() for kind, name in re.findall(
        r'(?mi)^\s+(integer|double precision|logical)\s+(deltar_\w+)\s*$', run_inc)}
    if not (names - {'deltar_mode'}) & set(found):
        pytest.skip('run.inc does not declare the deltar_mode=3 inputs yet')
    for block, name in commons.items():
        assert re.search(rf'(?mi)^\s+common\s*/{block}/\s*{name}\s*$', run_inc), (block, name)
        assert found.get(name) == kinds[name], name


# ------------------------------------------- grid18_check stand-in ---

REQUEST = ('-1 12      ! points, iterations\n'
           '2          ! MINT imode: 0 to set-up grids, 1 to perform integral, 2 generate events\n'
           '4 2 1      ! if imode is 1: Folding parameters for xi_i, y_ij and phi_i\n'
           '0 44716 ! process label and number of events requested for this job\n')

# ../madevent_mintMC stand-in: the compiled grid reader with the export's
# run_card.inc settings and the request's imode and folds.
STAND_IN = r'''#!/usr/bin/env python3
import re, subprocess, sys
from pathlib import Path
sys.path.insert(0, {tools!r})
import grid18_tools as g
request = sys.stdin.read()
card = {{k.lower(): v for k, v in re.findall(r'(?mi)^\s+DELTAR_(\w+)\s*=\s*(\S+)\s*$',
        Path('../../../Source/run_card.inc').read_text())}}
real = lambda k: float(card[k].replace('D', 'E'))
logical = lambda k: card[k] == '.TRUE.'
imode = int(re.search(r'(?m)^\s*(-?\d+).*MINT imode', request)[1])
folds = tuple(int(v) for v in re.search(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding', request).groups())
settings = {{**g.SETTINGS, 'qcut': real('qcut'), 'ratio': real('ratio'), 'density': real('density'),
            'running': logical('running'), 'kernel': int(card['kernel']),
            'sudakov_remnant': logical('sudakov_remnant'), 'run_hard': logical('run_hard'),
            'screen': int(card['screen']), 'pt0': real('pt0'), 'project': logical('project'),
            'dipoles': logical('dipoles'), 'pdf': logical('pdf'),
            'ordering': int(card['ordering']), 'folds': folds}}
# setrun.f defaults of the version 4 settings for a card without them.
settings.update(shared=real('shared') if 'shared' in card else 0.0,
                ordered=logical('ordered') if 'ordered' in card else False,
                fsr_ptmin=real('fsr_ptmin') if 'fsr_ptmin' in card else 0.0,
                isr_cover=logical('isr_cover') if 'isr_cover' in card else False)
settings.update({{k: logical(k) for k in g.ADDED[6] if k in card}})
settings.update(evolution=int(card.get('evolution', '0')),
                shower_pdf=int(card.get('shower_pdf', '0')),
                isr_shape=int(card.get('isr_shape', '0')),
                lattice=logical('lattice') if 'lattice' in card else False,
                label_average=logical('label_average') if 'label_average' in card else False,
                isr_control=int(card.get('isr_control', '0')))
import grid18_check
settings['kl_sum'] = grid18_check.fks_kl_sum(Path('.').resolve())
result = g.run_harness({binary!r}, '.', 'read', imode, int(card['mode']), settings)
print(result.stdout + result.stderr)
sys.exit(result.returncode)
'''


def card_value(x):
    """A run card setting as banner.py writes it into run_card.inc."""
    if isinstance(x, bool):
        return g.fortran_logical(x).upper()
    if isinstance(x, float):
        return ('%.15e' % x).replace('e', 'd').upper()
    return str(x)


def fks_params(kl_sum):
    """An FKS_params.dat excerpt as the template writes MCExplicitKLSum."""
    return ('! comment\n#MCVirtualInS\n.true.\n!\n#MCExplicitKLSum\n! comment\n'
            f'{g.fortran_logical(kl_sum)}\n! Default :: .false.\n')


def fake_channel(root, binary, mode=3, grid=None, new=None, folds=(4, 2, 1), kl_sum=None):
    """A step-2 channel of a fake export; new overrides run card settings
    (doubles as rounded by run_card.inc), folds those of the request, and
    kl_sum (when given) is written into the process FKS_params.dat."""
    card = {k: g.SETTINGS[k] for k in g.CARD}
    card.update({k: float(card_value(v).replace('D', 'E')) if isinstance(v, float) else v
                 for k, v in (new or {}).items()})
    export = root / 'export'
    (export / 'Source').mkdir(parents=True)
    (export / 'Source/run_card.inc').write_text(
        f'      DELTAR_MODE = {mode}\n'
        + ''.join(f'      DELTAR_{k.upper()} = {card_value(v)}\n' for k, v in card.items()))
    process = export / 'SubProcesses/P0_test'
    channel = process / 'GF1.0'
    channel.mkdir(parents=True)
    stand_in = process / 'madevent_mintMC'
    stand_in.write_text(STAND_IN.format(tools=str(HERE), binary=str(binary)))
    stand_in.chmod(0o755)
    (channel / 'input_app.txt').write_text(REQUEST.replace('\n4 2 1 ', '\n%d %d %d ' % folds))
    if kl_sum is not None:
        (process / 'FKS_params.dat').write_text(fks_params(kl_sum))
    if grid is None:
        grid = written(binary, root / 'step1', mode=mode,
                       settings={**g.SETTINGS, **card, 'folds': folds, 'kl_sum': bool(kl_sum)})
    (channel / 'mint_grids').write_text(grid)
    return channel


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


# Card settings away from their defaults (ODD rounded as run_card.inc does).
CARD_ODD = {k: ODD[k] for k in g.CARD}


# ODD has deltar_ordered off; CARD_ORDERED turns it on (with the remnant).
CARD_ORDERED = {k: ODD_ORDERED[k] for k in g.CARD}


CARD_CONTROL = {**CARD_ODD, **CONTROL, **AVERAGE, 'lattice': True}


@pytest.mark.parametrize('mode,new,folds,kl_sum', [(*c, None)[:4] for c in [
    (3, {}, (4, 2, 1)), (3, NEW_SETTINGS[-1], (4, 2, 1)), (3, V3_SETTINGS[-1], (4, 2, 1)),
    (3, V4_SETTINGS[-1], (4, 2, 1)), (3, CARD_ODD, (4, 2, 1)), (3, CARD_ORDERED, (4, 2, 1)),
    (3, V8_SETTINGS[1], (4, 2, 1)), (3, V8_SETTINGS[2], (4, 2, 1)), (3, {}, g.LATTICE_FOLDS),
    (3, {'lattice': True}, g.LATTICE_FOLDS), (3, {**CARD_ODD, 'lattice': True}, g.LATTICE_FOLDS),
    (3, {'label_average': True}, (4, 2, 1)),
    (3, {**CARD_ODD, **AVERAGE, **V8_SETTINGS[2], 'lattice': True, 'shared': SHARED},
     g.LATTICE_FOLDS),
    (0, {}, (4, 2, 1)), (0, {**CARD_ODD, 'label_average': True}, (4, 2, 1)),
    (3, {}, (4, 2, 1), True),
    *((3, {**CARD_CONTROL, 'isr_control': c}, g.LATTICE_FOLDS, kl)
      for c in (1, 2, 3) for kl in (False, True)),
    (0, {**CARD_ODD, 'isr_control': 3}, (4, 2, 1), True)]],
    ids=['mode3', 'mode3-v2-settings', 'mode3-v3-settings', 'mode3-v4-settings', 'mode3-odd',
         'mode3-ordered', 'mode3-shape1', 'mode3-shape2', 'mode3-442', 'mode3-lattice',
         'mode3-odd-lattice', 'mode3-average', 'mode3-odd-average-lattice-shared-restore',
         'mode0', 'mode0-ignores-average', 'mode3-kl',
         *(f'mode3-control{c}-average-lattice-kl{int(kl)}' for c in (1, 2, 3)
           for kl in (False, True)),
         'mode0-ignores-control'])
def test_check_driver_accepts_the_real_reader(harness, tmp_path, capsys, mode, new, folds,
                                              kl_sum):
    import grid18_check
    channel = fake_channel(tmp_path, harness, mode, new=new, folds=folds, kl_sum=kl_sum)
    before = snapshot(tmp_path / 'export')
    grid18_check.verify(channel, timeout=60)
    assert snapshot(tmp_path / 'export') == before
    out = capsys.readouterr().out
    assert 'unchanged: generated' in out
    assert out.count(': rejected') == (len(g.FIELDS) + 55 if mode == 3 else 1)
    if mode == 3:
        for version in OLD:
            assert f'version {version} row: rejected ({g.VERSIONED})' in out
        for name in ('kernel 3', 'screen 3', 'NaN pt0', 'negative pt0', 'project 2',
                     'ordering 3', 'NaN shared', 'negative shared', 'ordered 2', 'isr_cover 2',
                     'ordered without remnant', 'Inf fsr_ptmin', 'negative fsr_ptmin',
                     'fsr_ptmin without evolution ordering', 'evolution 4', 'isr_shape -1',
                     'isr_shape 3', 'isr_shape without restoration', 'lattice 2',
                     'lattice without its folds', 'label_average 2',
                     'label_average with screen 2', 'label_average without remnant',
                     'label_average and ordered', 'isr_control 4', 'isr_control -1',
                     'isr_control with kernel 1', 'isr_control and shared',
                     'isr_control without isr_cover', 'isr_control with isr_shape 1'):
            assert f'{name}: rejected ({g.INVALID})' in out
        for field in g.FIELDS[1:]:
            assert f'grid {field}: rejected' in out


def test_card_parser_reads_every_setting():
    """grid18_check.run_card_settings on a run_card.inc as banner.py writes it,
    with every setting away from its default (the parser does not check the
    cross-setting rules), and its defaults for a card written before the
    version 3 to 11 settings existed."""
    import grid18_check
    every = {**CARD_ODD, 'ordered': True, 'isr_restore': True, 'evolution': 3, 'shower_pdf': 2, 'isr_shape': 2,
             'lattice': True, 'label_average': True, 'isr_control': 3}
    card = ''.join(f'      DELTAR_{k.upper()} = {card_value(v)}\n' for k, v in every.items())
    parsed = grid18_check.run_card_settings('      DELTAR_MODE = 3\n' + card)
    expected = {k: float(card_value(v).replace('D', 'E')) if isinstance(v, float) else v
                for k, v in every.items()}
    assert grid18_check.run_card_settings('      DELTAR_MODE = 3\n') == {
        'mode': 3, **{k: g.SETTINGS[k] for k in g.CARD}}
    assert parsed == {'mode': 3, **expected}
    assert all(parsed[k] != g.SETTINGS[k] for k in g.CARD)
    for start in range(g.VERSION, 2, -1):
        versions = range(start, g.VERSION + 1)
        missing = [k for v in versions for k in g.ADDED[v]]
        old = ''.join(line + '\n' for line in card.splitlines()
                      if not any(f'DELTAR_{k.upper()} ' in line for k in missing))
        parsed = grid18_check.run_card_settings('      DELTAR_MODE = 3\n' + old)
        assert {k: parsed[k] for k in missing} == {k: g.SETTINGS[k] for k in missing}
        assert {k: parsed[k] for k in g.CARD if k not in missing} == \
            {k: expected[k] for k in g.CARD if k not in missing}
    assert {k: g.SETTINGS[k] for k in g.ADDED[4]} == {'shared': 0.0, 'ordered': False,
                                                       'fsr_ptmin': 0.0}


@pytest.mark.parametrize('mutation', [
    ('    if (imode==2.and..not.fixed_order) &\n         call check_deltar3_grid_marker(saved_deltar3,saved_deltar3_marker)\n', ''),
    ("    read(text,*,iostat=ios) values,extra_field\n    if (ios>=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'\n", ''),
    ("    if (seen) error stop 'mint_grids has more than one DeltaR mode 3 (IDE 18) row'\n", ''),
    ('    values(15)=ifold(ndim)\n', '    values(15)=1\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(2:7)/=saved_values(2:7))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:15)/=saved_values(1:15))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    elseif (values(16)<0.or.values(16)>2) then\n       problem='deltar_kernel is not 0, 1 or 2'\n", ''),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,1])) then\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:18)/=saved_values(1:18))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    elseif (values(19)<0.or.values(19)>2) then\n       problem='deltar_screen is not 0, 1 or 2'\n", ''),
    ("    elseif (values(25)<0.or.values(25)>2) then\n       problem='deltar_ordering is not 0, 1 or 2'\n", ''),
    ('    do k=1,6\n', '    do k=1,3\n'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,2])) then\n'),
    ('    values(25)=deltar_ordering\n', '    values(25)=0\n'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,3])) then\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:25)/=saved_values(1:25))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ('    do k=1,6\n', '    do k=1,4\n'),
    ("    elseif (values(28)==1.and.values(17)/=1) then\n       problem='deltar_ordered requires deltar_sudakov_remnant'\n", ''),
    ("    elseif (x(6)>0d0.and.values(25)==0) then\n       problem='deltar_fsr_ptmin > 0 requires deltar_ordering=1 or 2'\n", ''),
    ('    values(28)=merge(1,0,deltar_ordered)\n', '    values(28)=0\n'),
    ('    values(29:30)=transfer(merge(0d0,deltar_fsr_ptmin,deltar_fsr_ptmin==0d0),words)\n',
     '    values(29:30)=0\n'),
    ('values(28)<0.or.values(28)>1.or.any(values(31:34)', 'any(values(31:34)'),
    ('any(values(31:34)<0).or.any(values(31:34)>1)', 'any(values(32:34)<0).or.any(values(32:34)>1)'),
    ('    values(31)=merge(1,0,deltar_isr_cover)\n', '    values(31)=0\n'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,4])) then\n'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,7])) then\n'),
    ('    values(36)=deltar_isr_shape\n', '    values(36)=0\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:35)/=saved_values(1:35))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    elseif (values(36)<0.or.values(36)>2) then\n       problem='deltar_isr_shape is not 0, 1 or 2'\n", ''),
    ("    elseif (values(36)/=0.and.values(32)/=1) then\n       problem='deltar_isr_shape requires deltar_isr_restore'\n", ''),
    ('    values(37)=merge(1,0,deltar_lattice)\n', '    values(37)=0\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:36)/=saved_values(1:36))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ('any(values(37:38)<0).or.any(values(37:38)>1)', 'values(38)<0.or.values(38)>1'),
    ("    elseif (values(37)==1.and.deltar_lattice_rule(values(13:15))==0) then\n       problem='deltar_lattice requires folding 4 4 2, 4 4 4, 8 4 4 or 8 8 4'\n", ''),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,8])) then\n'),
    ('    values(38)=merge(1,0,deltar_label_average)\n', '    values(38)=0\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:37)/=saved_values(1:37))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ('any(values(37:38)<0).or.any(values(37:38)>1)', 'values(37)<0.or.values(37)>1'),
    ("    elseif (values(38)==1.and.(values(19)/=1.or.values(17)/=1.or.values(28)/=0)) then\n"
     "       problem='deltar_label_average requires screen=1, sudakov_remnant, not ordered'\n", ''),
    ('values(38)==1.and.(values(19)/=1.or.', 'values(38)==1.and.('),
    ('values(19)/=1.or.values(17)/=1.or.values(28)/=0', 'values(19)/=1.or.values(28)/=0'),
    ('values(17)/=1.or.values(28)/=0)) then', 'values(17)/=1)) then'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,9])) then\n'),
    ('    values(39)=deltar_isr_control\n', '    values(39)=0\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:38)/=saved_values(1:38))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    elseif (values(39)<0.or.values(39)>3) then\n       problem='deltar_isr_control is not 0, 1, 2 or 3'\n", ''),
    ('values(39)/=0.and.(values(16)/=2.or.', 'values(39)/=0.and.('),
    ('x(5)/=0d0.or.values(31)/=1', 'values(31)/=1'),
    ('values(31)/=1.or. &\n         values(36)/=2)', 'values(31)/=1.or. &\n         values(36)<1)'),
    ('x(5)/=0d0.or.values(31)/=1.or. &', 'x(5)/=0d0.or. &'),
    ('    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then\n',
     '    if (all(version/=[deltar3_schema_version,deltar3_schema_hard,10])) then\n'),
    ('    elseif (values(12)/=1) then\n',
     "    elseif (values(11)/=0) then\n       problem='deltar_mode=3 requires MCExplicitKLSum=.false.'\n"
     '    elseif (values(12)/=1) then\n'),
    ('    values(11)=merge(1,0,MCExplicitKLSum)\n', '    values(11)=0\n'),
], ids=['no stage-2 check', 'no trailing check', 'no duplicate check', 'phi fold ignored',
        'only doubles compared', 'version 2 fields not compared', 'kernel range unchecked',
        'version 1 let through', 'version 3 fields not compared', 'screen range unchecked',
        'ordering range unchecked', 'pt0 validity unchecked', 'version 2 let through',
        'ordering not written', 'version 3 let through', 'version 4 fields not compared',
        'shared and fsr_ptmin validity unchecked', 'ordered remnant rule unchecked',
        'fsr_ptmin ordering rule unchecked', 'ordered not written', 'fsr_ptmin not written',
        'ordered range unchecked', 'isr_cover unchecked', 'isr_cover ignored',
        'version 4 let through', 'version 7 let through', 'isr_shape not written',
        'isr_shape not compared', 'isr_shape range unchecked', 'isr_shape restoration unchecked',
        'lattice not written', 'lattice not compared', 'lattice range unchecked',
        'lattice folds unchecked', 'version 8 let through', 'label_average not written',
        'label_average not compared', 'label_average range unchecked',
        'label_average rule unchecked', 'label_average screen unchecked',
        'label_average remnant unchecked', 'label_average ordered unchecked',
        'version 9 let through', 'isr_control not written', 'isr_control not compared',
        'isr_control range unchecked', 'isr_control kernel unchecked',
        'isr_control shared unchecked', 'isr_control shape 1 accepted',
        'isr_control cover unchecked', 'version 10 let through', 'kl_sum refused again',
        'kl_sum not written'])
def test_check_driver_catches_a_broken_reader(tmp_path, mutation, request):
    import grid18_check
    source = g.MINT.read_text()
    assert source.count(mutation[0]) == 1
    mutated = tmp_path / 'mint_module.f90'
    mutated.write_text(source.replace(*mutation))
    (tmp_path / 'build').mkdir()
    binary = g.build_harness(tmp_path / 'build', mutated)
    # Settings away from their defaults, so that a setting the writer drops
    # shows as a row that differs from the card (deltar_ordered needs the
    # remnant ODD turns off).
    # fsr_ptmin needs ordering 1, so a writer that drops the ordering refuses
    # CARD_ODD before the driver runs: drop fsr_ptmin there.
    case = request.node.callspec.id
    card = {'ordered not written': CARD_ORDERED,
            'isr_shape not written': V8_SETTINGS[2],
            'isr_shape not compared': V8_SETTINGS[1],
            'ordering not written': {**CARD_ODD, 'fsr_ptmin': 0.0}}.get(case, CARD_ODD)
    folds = (4, 2, 1)
    if case.startswith('lattice not'):
        card, folds = {**CARD_ODD, 'lattice': True}, g.LATTICE_FOLDS
    if case.startswith('label_average not'):
        card = {**CARD_ODD, **AVERAGE}
    kl_sum = None
    if case.startswith('isr_control not'):
        card, folds = {**CARD_CONTROL, 'isr_control': 2}, g.LATTICE_FOLDS
    if case == 'kl_sum not written':
        kl_sum = True
    channel = fake_channel(tmp_path, binary, new=card, folds=folds, kl_sum=kl_sum)
    # AssertionError: a case went wrong; ValueError: the row the mutated
    # writer stored differs from the card.
    with pytest.raises((AssertionError, ValueError)):
        grid18_check.verify(channel, timeout=60, keep_going=True)


def test_check_driver_needs_a_consistent_channel(harness, tmp_path):
    import grid18_check
    grid = written(harness, tmp_path / 'w', settings={**g.SETTINGS, 'folds': (1, 1, 1)})
    with pytest.raises(ValueError):  # folds of the grid differ from the request
        grid18_check.verify(fake_channel(tmp_path / 'a', harness, grid=grid), timeout=60)
    with pytest.raises(ValueError):  # mode 3 channel without a row
        grid18_check.verify(fake_channel(tmp_path / 'b', harness, grid=g.without_marker(grid)),
                            timeout=60)
    good = written(harness, tmp_path / 'w2', settings={**g.SETTINGS, 'folds': (4, 2, 1)})
    v1 = g.with_marker(good, g.encode(g.decode(g.read_marker(good)), version=1))
    with pytest.raises(ValueError, match='version 1'):  # grids of an older build
        grid18_check.verify(fake_channel(tmp_path / 'c', harness, grid=v1), timeout=60)
    for version in OLD[1:]:
        old = g.with_marker(good, g.encode(g.decode(g.read_marker(good)), version=version))
        with pytest.raises(ValueError, match=f'version {version}'):
            grid18_check.verify(fake_channel(tmp_path / f'c{version}', harness, grid=old),
                                timeout=60)
    with pytest.raises(ValueError):  # new settings of the card differ from the grid
        grid18_check.verify(fake_channel(tmp_path / 'd', harness, grid=good,
                                         new={'run_hard': not g.SETTINGS['run_hard']}), timeout=60)
    for k, change in enumerate(({'screen': 2}, {'pt0': PT0}, {'project': True},
                                {'dipoles': False}, {'pdf': False}, {'ordering': 1},
                                {'shared': SHARED}, {'ordered': True}, {'fsr_ptmin': FSR},
                                {'isr_control': 1})):
        with pytest.raises(ValueError, match='differs from the channel settings'):
            grid18_check.verify(fake_channel(tmp_path / f'e{k}', harness, grid=good, new=change),
                                timeout=60)
    # The KL sum of the channel's FKS_params.dat must match the grid, both ways.
    good_kl = written(harness, tmp_path / 'w3', settings={**g.SETTINGS, 'folds': (4, 2, 1),
                                                          'kl_sum': True})
    for k, (grid, kl_sum) in enumerate(((good, True), (good_kl, False), (good_kl, None))):
        with pytest.raises(ValueError, match='differs from the channel settings'):
            grid18_check.verify(fake_channel(tmp_path / f'kl{k}', harness, grid=grid,
                                             kl_sum=kl_sum), timeout=60)


# ------------------------------------------------ radiation lattice ---

@pytest.fixture(scope='module')
def sampler(tmp_path_factory):
    try:
        return lat.build_sampler(tmp_path_factory.mktemp('lattice_build'))
    except FileNotFoundError:
        pytest.skip('gfortran not found (source env.sh)')


@pytest.fixture(scope='module')
def legacy_sampler(sampler, tmp_path_factory):
    """The same sampler around the version 8 mint_module.f90 (no lattice)."""
    source = lat.committed_source(COMMITS[8])
    if source is None:
        pytest.skip(f'version 8 mint_module.f90 ({COMMITS[8]}) not in the git history')
    assert 'deltar_lattice' not in source
    return lat.build_sampler(tmp_path_factory.mktemp('lattice_legacy_build'), source)


def by_draw(folds):
    draws = {}
    for fold in folds:
        draws.setdefault(fold['draw'], []).append(fold)
    return list(draws.values())


RADIATION = range(lat.NDIM - 3, lat.NDIM)


@pytest.mark.parametrize('kind', ['power', 'uniform'])
@pytest.mark.parametrize('imode', [1, 2])
def test_lattice_shifts_the_whole_grid_coordinate(sampler, kind, imode):
    """Each draw gives 32 folds (nextlexi order, j all once). Fold j adds j (1, 7, 9)/32
    modulo one to the coordinate s = (ncell - 1 + rand) ifold / 32 of each
    radiation variable: the point lies in the cell it reports, every cell
    is visited once per variable, the offset in the cell is kept and the
    Born variables are those of the base cell. x and the Jacobian are
    those of the visited cell, bit for bit."""
    grid = lat.grids(kind)
    ifold = [1] * (lat.NDIM - 3) + list(lat.FOLDS)
    draws = by_draw(lat.parse(lat.run_sampler(sampler, imode=imode, draws=300, seed=4242,
                                              grid=grid)))
    assert len(draws) == 300
    for folds in draws:
        assert len(folds) == lat.POINTS
        assert sorted(lat.lattice_index(f['kfold']) for f in folds) == list(range(lat.POINTS))
        base = folds[0]
        for fold in folds:
            assert fold['ncell'] == base['ncell'] and fold['rand'] == base['rand']
            icell, x, vol = lat.expected_fold(fold, grid, ifold)
            assert (fold['icell'], fold['x'], fold['vol']) == (icell, x, vol)
            j = lat.lattice_index(fold['kfold'])
            for kdim in range(lat.NDIM - 3):
                assert fold['icell'][kdim] == base['ncell'][kdim]
                assert fold['x'][kdim] == base['x'][kdim]
            for kdim in RADIATION:
                assert 1 <= base['ncell'][kdim] <= lat.POINTS // ifold[kdim]
                s = (base['ncell'][kdim] - 1 + base['rand'][kdim]) * ifold[kdim] / lat.POINTS
                shifted = (s + j * lat.GENERATOR[kdim - lat.NDIM + 3] / lat.POINTS) % 1.0
                cell = fold['icell'][kdim]
                assert (cell - 1) / lat.POINTS - 1e-12 <= shifted <= cell / lat.POINTS + 1e-12
                lo, hi = grid[kdim][cell - 1], grid[kdim][cell]
                assert lo <= fold['x'][kdim] <= hi
                # the offset within the cell is that of s on the whole grid
                assert math.isclose((fold['x'][kdim] - lo) / (hi - lo),
                                    (s * lat.POINTS) % 1.0, abs_tol=1e-9)
        for kdim in RADIATION:
            assert sorted(f['icell'][kdim] for f in folds) == list(range(1, lat.POINTS + 1))


NESTED_RULES = {(4, 4, 2): (1, 7, 9), (4, 4, 4): (1, 39, 9),
                (8, 4, 4): (1, 39, 9), (8, 8, 4): (1, 167, 137)}


@pytest.mark.parametrize('kind', ['power', 'uniform'])
@pytest.mark.parametrize('imode', [1, 2])
def test_nested_lattice_points_and_measure(sampler, kind, imode):
    """Independently translate exact fractions on a torus, then apply the
    grid map. Use the mixed-radix index, not the fold traversal ordinal."""
    from fractions import Fraction

    grid = lat.grids(kind)
    previous = None
    for factors, generator in NESTED_RULES.items():
        n = math.prod(factors)
        if previous:
            assert tuple(g % (n // 2) for g in generator) == previous
        previous = generator
        ifold = (1,) * (lat.NDIM - 3) + factors
        draws = by_draw(lat.parse(lat.run_sampler(sampler, imode=imode, folds=factors,
                                                  draws=10, seed=482717, grid=grid)))
        assert len(draws) == 10
        for folds in draws:
            assert len(folds) == n
            base = folds[0]
            assert all(f['ncell'] == base['ncell'] and f['rand'] == base['rand'] for f in folds)
            positions = [set() for _ in factors]
            for ordinal, f in enumerate(folds):
                k1, k2, k3 = (k - 1 for k in f['kfold'][-3:])
                assert ordinal == k3 + factors[2] * (k2 + factors[1] * k1)
                j = k1 + factors[0] * (k2 + factors[1] * k3)
                jac = 1.
                for d, nf in enumerate(ifold):
                    t = Fraction(base['ncell'][d] - 1 + base['rand'][d]) * nf
                    axis = d - (lat.NDIM - 3)
                    if axis >= 0:
                        t = (t + Fraction(j * generator[axis] * lat.POINTS, n)) % lat.POINTS
                        positions[axis].add(t)
                    cell = int(t) + 1
                    assert f['icell'][d] == cell
                    a, b = grid[d][cell - 1:cell + 1]
                    # Born variables keep the raw offset even when adding the
                    # cell index would lose low bits. A fractional phase that
                    # crosses a radiation cell boundary can round once above 1.
                    phase = float(t % 1) if axis >= 0 else base['rand'][d]
                    expected = a + phase * (b - a)
                    if axis < 0 or n == lat.POINTS:
                        assert f['x'][d] == expected
                    else:
                        assert abs(f['x'][d] - expected) <= math.ulp(expected) + math.ulp(b - a)
                    jac = jac * (b - a) * (lat.POINTS // nf)
                assert f['vol'] == jac
            assert all(len(s) == n for s in positions)
            for d in RADIATION:
                cells = sorted(f['icell'][d] for f in folds)
                assert cells == sorted(list(range(1, lat.POINTS + 1)) * (n // lat.POINTS))


def test_lattice_grids_keep_the_rule_and_refuse_cross_use(harness, tmp_path):
    """Word 37 and words 13:15 are enough to separate all eight settings."""
    choices = [dict(g.SETTINGS, lattice=on, folds=f, kl_sum=True)
               for f, on in itertools.product(NESTED_RULES, (False, True))]
    grids = [written(harness, tmp_path / f'w{i}', settings=c) for i, c in enumerate(choices)]
    for i, text in enumerate(grids):
        assert g.read_marker(text) == g.encode(choices[i])
        for j, c in enumerate(choices):
            result = read(harness, tmp_path / f'r{i}_{j}', text, settings=c)
            assert accepted(result) if i == j else rejected_with(result, g.DIFFERENT)


def test_original_lattice_is_bitwise_unchanged(sampler, tmp_path):
    previous = lat.committed_source('ac4e94e84a29107bd05ba76a839d9b67c0afbdba')
    if previous is None:
        pytest.skip('original 32-site sampler unavailable in this checkout')
    reference = lat.build_sampler(tmp_path / 'native32', previous)
    for kind, step in itertools.product(('power', 'uniform'), (1, 2)):
        params = dict(grid=lat.grids(kind), imode=step, draws=128, seed=912843)
        a = lat.run_sampler(reference, **params)
        b = lat.run_sampler(sampler, **params)
        assert a.returncode == b.returncode == 0
        assert a.stdout == b.stdout
        assert len(lat.parse(b)) == 128 * lat.POINTS


def test_nested_lattice_list_capacity(tmp_path):
    """Fill both Poisson lists up to the true storage limit, then exceed it.

    With L=2 and log(U)=-1 each call to the real proposal%draw returns
    floor(coefficient) sites. Keep the first X slots as sentinels.
    """
    local = g.MINT.with_name('deltar_local.f').read_text()
    params = '\n'.join(line for line in g.MINT.read_text().splitlines()
                       if re.match(r'  integer, parameter, public :: max_(mint_)?folds?=', line))
    reserve = local[local.index('      subroutine reserve_sites('):
                    local.index('      end subroutine reserve_sites')] + '      end subroutine'
    draw = local.index('      subroutine local_draw()')
    source = tmp_path / 'fill.f90'
    source.write_text(f'''module bounds
{params}
end module
program fill
  use bounds
  use deltar_first, only: proposal
  implicit none
  type(proposal) :: law(1)
  integer :: naux,nfold,ends(0:2),site_limit,local_emitter(max_fold),k
  logical :: lattice
  double precision :: sites(3,max_fold)
  read(*,*) naux,lattice,k
  call reserve_sites(naux,lattice,site_limit)
  nfold=naux
  sites=-1d0
  local_emitter=0
  law(1)%length=2d0
  law(1)%coefficient=k+0.25d0
  call local_draw()
  if (any(ends(1:2)/=[k,2*k]).or.nfold/=naux+2*k) error stop 'wrong sizes'
  if (any(sites(:,:naux)/=-1d0).or.any(sites(:,naux+1:nfold)<0d0)) error stop 'bad positions'
  if (any(local_emitter(naux+1:nfold)/=1)) error stop 'missing emitter'
  print *,site_limit,nfold
contains
{reserve}
{local[draw:local.index('      end subroutine', draw)]}      end subroutine
end program
double precision function ran2()
  ran2=exp(-1d0)
end function
''')
    exe = tmp_path / 'fill'
    try:
        subprocess.run(['gfortran', '-fcheck=bounds', str(g.MINT.with_name('deltar_first.f90')),
                        str(source), '-o', str(exe)], cwd=tmp_path, check=True)
    except FileNotFoundError:
        pytest.skip('gfortran not found (source env.sh)')

    def run(nx, lattice, k):
        return subprocess.run([str(exe)], input=f'{nx} {lattice} {k}\n', text=True,
                              cwd=tmp_path, capture_output=True)

    for nx, lattice, limit in [(32, 'T', 512), (64, 'T', 576), (128, 'T', 640),
                               (256, 'T', 768), (256, 'F', 512)]:
        k = (limit - nx) // 2
        exact = run(nx, lattice, k)
        assert exact.returncode == 0, exact.stderr
        assert list(map(int, exact.stdout.split())) == [limit, limit]
        overflow = run(nx, lattice, k + 1)
        assert overflow.returncode and 'Poisson list exceeds available folds' in overflow.stderr
    assert 'needs space for radiation proposals' in run(512, 'F', 1).stderr


def test_lattice_generator_has_full_projections():
    """(1, 7, 9) is odd in every direction: each marginal is a permutation of
    the 32 cells (each two-dimensional projection has 32 distinct points too,
    unlike the 4 x 4 x 2 product, whose y-phi projection has 8)."""
    points = [tuple(j * gen % lat.POINTS for gen in lat.GENERATOR) for j in range(lat.POINTS)]
    for k in range(3):
        assert len({p[k] for p in points}) == lat.POINTS
    for a, b in itertools.combinations(range(3), 2):
        assert len({(p[a], p[b]) for p in points}) == lat.POINTS
    cartesian = list(itertools.product(range(4), range(4), range(2)))
    assert len({(y, phi) for _, y, phi in cartesian}) == 8
    assert all(len({p[k] for p in cartesian}) == n for k, n in enumerate(lat.FOLDS))


@pytest.mark.parametrize('nonuniform', list(RADIATION))
def test_lattice_measure_sums_to_one(sampler, nonuniform):
    """With uniform grids but in one radiation variable, the 32 Jacobians of
    a draw add up to the sum of all widths in that variable, i.e. one: the
    1/32 per fold and the visited widths make an exact stratified measure.
    The Cartesian folds visit only ifold of the intervals."""
    grid = lat.grids('uniform')
    grid[nonuniform] = lat.grids('power')[nonuniform]
    for lattice, exact in ((True, True), (False, False)):
        draws = by_draw(lat.parse(lat.run_sampler(sampler, lattice=lattice, draws=200,
                                                  grid=grid, seed=99)))
        sums = [math.fsum(f['vol'] for f in folds) for folds in draws]
        assert all(math.isclose(v, 1.0, rel_tol=1e-13) for v in sums) is exact, sums[:3]


def test_lattice_is_unbiased(sampler):
    """The folded estimator sum_j f(x_j) vol_j of a smooth function on
    non-uniform importance grids averages to its exact integral with and
    without the lattice."""
    coeff = [(0.3, -0.2), (-0.5, 0.9), (1.2, -0.4), (-0.7, 1.5), (2.0, -1.1)]
    exact = math.prod(1 + c / 2 + d / 3 for c, d in coeff)
    f = lambda x: math.prod(1 + c * v + d * v * v for (c, d), v in zip(coeff, x))
    stats = {}
    for lattice in (True, False):
        draws = by_draw(lat.parse(lat.run_sampler(sampler, lattice=lattice, draws=4000,
                                                  seed=2026)))
        values = [math.fsum(f(fold['x']) * fold['vol'] for fold in folds) for folds in draws]
        mean = math.fsum(values) / len(values)
        sigma = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
        stats[lattice] = sigma
        assert abs(mean - exact) < 5 * sigma / math.sqrt(len(values)), (lattice, mean, exact)
    # Here the lattice also reduces the spread of the radiation average.
    assert stats[True] < stats[False], stats


LEGACY_RUNS = [dict(mode=3, lattice=False, imode=1), dict(mode=3, lattice=False, imode=2),
               dict(mode=3, lattice=False, imode=2, folds=(4, 2, 1)),
               dict(mode=3, lattice=False, imode=2, copies=2),
               dict(mode=0, lattice=True, imode=2), dict(mode=1, lattice=True, imode=1),
               dict(mode=2, lattice=True, imode=2), dict(mode=3, lattice=True, imode=0),
               dict(mode=0, lattice=True, imode=0, folds=(1, 1, 1)),
               dict(mode=3, lattice=True, imode=2, fixed_order=True),
               dict(mode=0, lattice=True, imode=1, folds=(4, 2, 1))]


@pytest.mark.parametrize('run', LEGACY_RUNS, ids=lambda r: '-'.join(f'{k}{v}' for k, v in r.items()))
def test_lattice_off_is_the_legacy_sampler_bit_for_bit(sampler, legacy_sampler, run):
    """With deltar_lattice off, outside mode 3, at step 0 or at fixed order
    the sampler prints exactly what the version 8 code prints."""
    for kind in ('power', 'uniform'):
        new = lat.run_sampler(sampler, draws=150, grid=lat.grids(kind), seed=31337, **run)
        old = lat.run_sampler(legacy_sampler, draws=150, grid=lat.grids(kind), seed=31337, **run)
        assert new.returncode == 0 and old.returncode == 0, new.stdout[-500:] + new.stderr[-500:]
        assert new.stdout == old.stdout
        assert lat.parse(new)


@pytest.mark.parametrize('bad', [dict(folds=(4, 2, 1)), dict(folds=(2, 4, 2)),
                                 dict(folds=(4, 4, 1)), dict(folds=(8, 4, 1)),
                                 dict(folds=(1, 1, 1)), dict(copies=2),
                                 dict(folds=(8, 8, 8)), dict(folds=(4, 8, 4)),
                                 dict(nint=16), dict(nint=16, folds=(2, 4, 2))],
                         ids=lambda b: '-'.join(f'{k}{v}' for k, v in b.items()))
@pytest.mark.parametrize('imode', [1, 2])
def test_lattice_refuses_other_geometries(sampler, bad, imode):
    """Steps 1 and 2 stop before the first point unless the tuple is supported,
    MCSFoldCopies is 1 and the grids have 32 intervals. The same settings
    run with the lattice off, at step 0 and outside mode 3."""
    nint = bad.get('nint', lat.POINTS)
    run = {**bad, 'grid': lat.grids(nint=nint)}
    result = lat.run_sampler(sampler, imode=imode, draws=3, **run)
    assert result.returncode != 0 and lat.STOP in result.stdout + result.stderr
    assert 'F 1 ' not in result.stdout
    for fine in (dict(lattice=False, imode=imode), dict(imode=0), dict(mode=0, imode=imode)):
        assert lat.parse(lat.run_sampler(sampler, draws=3, **{**run, **fine}))


# ------------------------------------------------ real generation ---

@pytest.mark.skipif('GRID18_CHANNEL' not in os.environ,
                    reason='set GRID18_CHANNEL to a rebuilt step-2 channel')
def test_generation_rejects_mismatched_grids():
    import grid18_check
    grid18_check.verify(Path(os.environ['GRID18_CHANNEL']),
                        integrate_first=os.environ.get('GRID18_INTEGRATE') == '1')
