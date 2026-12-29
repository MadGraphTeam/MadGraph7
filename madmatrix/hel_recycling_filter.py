"""The filter of a --hel_recycling build: the good helicities and the
(helicity, amplitude) pairs that vanish, measured by a probe build of the
plain code at the param_card(s) the matrix element will run at.

The recycled build of a P* directory is generated for one filter: the rows
it builds are the good helicities, and the amplitudes it drops are the ones
that vanish at them. Both depend on the parameters -- a coupling set to zero
kills its diagrams, a helicity can open up with a mass -- so the filter is
not measured when an mg7 output is generated (defer_at_output): it keeps the
plain code until a run measures it at its own parameters (update(), from
madgraph/mg7/madgraph_process.py, once per scan point, and before a MadtRex
reweighting evaluates the libraries at the cards of its launches). Each
launch point gets the filter of its own card, never one measured at another.
A standalone output, which is never launched, is measured at its own
param_card when it is generated (measure_at_output); its build checks at run
time that the amplitudes it skips still vanish.

What is kept in the output:
  - P*/HelRecyclingRecipe.json: what the exporter knows of the matrix element
    (model_handling.OneProcessExporterMadMatrix.hr_recipe), to rewrite the
    recycled build without it;
  - P*/HelRecyclingFilter.json: the filter the build in that directory is
    for, and the cards it was measured at (so that a launch at the same cards
    measures nothing, and one whose filter comes out the same rewrites and
    recompiles nothing);
  - P*/HelRecyclingTag.mk: the tag a build for another filter than the
    output's own carries in its library name (see below; not in an NLO output,
    whose executables are new processes that load the library of the last
    build);
  - SubProcesses/hrprobe.mk: the makefile of the probe builds (each one is the
    program of one source file, backend/cpu/HelRecyclingProbe.cc);
  - .hrprobe/: the probe builds, a mirror of the output, kept so that the
    next card is measured by running them (milliseconds) rather than by
    building them again (the probe is the plain code: it does not depend on
    the filter, and its parameters are read at run time).

Why a tag: a process that has loaded a matrix-element library keeps it --
the dynamic loader identifies a library by its path, and a C++ library with
inline statics cannot even be unloaded on Linux -- so a library rebuilt in
place for the next point of a scan, or for a reweighting after the
generation, would never be seen. A build for any filter but the output's own
is therefore named after its filter (lib..._<P>_hr<hash>_<backend>_<fptype>.so),
and subprocesses.json is updated to it: a name always means one build, the
libraries already loaded stay right for what they were loaded for, and
coming back to a filter built before finds its library.

The frame: a single diagram is not Lorentz invariant, and most of the vanishing
amplitudes vanish because the beams are along z. A boost along z keeps them, a
transverse one does not. The matrix element is evaluated in the partonic
centre-of-mass frame or in one boosted along z from it (the lab, the frame of
the FKS momenta), unless the run asks for the rest frame of final-state
particles (me_frame): the probe then boosts half of its points in the
transverse direction too (generic_frame), which leaves the amplitudes that
vanish in every frame.
"""

import glob
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

pjoin = os.path.join

logger = logging.getLogger('madgraph.madmatrix.hel_recycling')

RECIPE = 'HelRecyclingRecipe.json'
STATE = 'HelRecyclingFilter.json'
TAG_MK = 'HelRecyclingTag.mk'
PROBE_TREE = '.hrprobe'       # <output>/.hrprobe
PROBE_MAKEFILE = 'hrprobe.mk' # SubProcesses/hrprobe.mk
PROBE_PROGRAM = 'hrprobe.exe'
# what a recycled build adds to the P* directory
GENERATED = ('HelRecycling.inc', 'HelRecyclingCalls.inc', 'HelRecyclingJamps.inc')
CHUNKS = 'HelRecyclingChunks_*.cc'
# the objects that it changes
RECYCLED_OBJECTS = ('SigmaKin.o', 'HelRecyclingChunks_*.o')
# build products, never copied into the probe tree
_BUILD_ARTEFACTS = ('build.*', '.build.*', '*.o', '*.so', '*.a', '*.d', '*.exe',
                    '.check_sa_backend', '.resolved-backend', '__pycache__')
_TAG_RE = re.compile(r'_hr[0-9a-f]{8}(?=_\{device\})')


# -- cards and filters -------------------------------------------------------

def card_digest(path):
    """A digest of the parameters of a param_card: the values only, so that a
    card rewritten with other comments or another layout is the same card."""
    try:
        from madgraph.models.check_param_card import ParamCard
        card = ParamCard(path)
        items = []
        for name in sorted(card):
            for param in card[name]:
                items.append((name, tuple(param.lhacode), repr(param.value)))
        text = repr(sorted(items))
    except Exception:
        with open(path, 'rb') as fsock:
            text = fsock.read().decode(errors='replace')
    return hashlib.sha1(text.encode()).hexdigest()


def cards_key(cards, generic_frame=False):
    """What a filter is measured at: the cards, as a sorted list of their
    digests, and the frame if it is not that of the beams."""
    return sorted(set(card_digest(card) for card in cards)) + \
        (['generic frame'] if generic_frame else [])


def parse_probe_output(output):
    """The good helicities (1-based rows of cHel), the (row, amplitude) pairs
    that vanish, as printed by sigmaKin_setGoodHel under MG_HR_PROBE -- the
    protocol madevent's helicity filter prints -- and the crossings that were
    scanned on points off shell for them (HEL/OFFSHELL)."""
    good, zeros, offshell = [], [], []
    for line in output.splitlines():
        if line.startswith('Matrix Element/Good Helicity:'):
            good.append(int(line.split()[-1]))
        elif line.startswith('HEL/ZEROAMP:'):
            _me, hel, amp = line.split()[1:4]
            zeros.append((int(hel), int(amp)))
        elif line.startswith('HEL/OFFSHELL:'):
            offshell.append(int(line.split()[1]))
    return sorted(set(good)), sorted(set(zeros)), sorted(set(offshell))


def combine(measurements):
    """The filter that holds at every card: the helicities good at one of them
    at least, and the amplitudes that vanish at every card where their
    helicity is good. (Where a helicity is not good, the run time does not
    evaluate it either: the probe keeps every row above a far lower threshold
    than the run-time scan does.)"""
    good = sorted(set(hel for hels, _ in measurements for hel in hels))
    candidates = set(pair for _, zeros in measurements for pair in zeros)
    sets = [(set(hels), set(map(tuple, zeros))) for hels, zeros in measurements]
    zeros = sorted(pair for pair in candidates
                   if all(pair in zs for hs, zs in sets if pair[0] in hs))
    return good, [list(pair) for pair in zeros]


def signature(state):
    """What the build of a P* directory is: its filter, or the plain code."""
    if not state.get('recycled'):
        return {'recycled': False}
    return {'recycled': True, 'good_hels': list(state['good_hels']),
            'zero_perhel': [list(pair) for pair in state['zero_perhel']]}


def tag_of(state):
    """'' for the output's own build, else _hr<hash of the build>."""
    sig = signature(state)
    if sig == state.get('output'):
        return ''
    return '_hr' + hashlib.sha1(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:8]


def read_state(pdir):
    try:
        with open(pjoin(pdir, STATE)) as fsock:
            return json.load(fsock)
    except (OSError, ValueError):
        return None


def write_state(pdir, state):
    path = pjoin(pdir, STATE)
    with open(path + '.tmp', 'w') as fsock:
        json.dump(state, fsock, indent=1)
    os.replace(path + '.tmp', path) # never half a file


def launch_param_cards(base_card, launches, out_dir):
    """The param_card of each MadtRex launch (its "set BLOCK ID VALUE" entries
    in `.sets`, names resolved and scans expanded): base_card with those values,
    written into out_dir. None when one of them is no param_card value."""
    from madgraph.models.check_param_card import ParamCard
    paths = []
    for index, launch in enumerate(launches):
        card = ParamCard(base_card)
        try:
            for block, param_id, value in launch.sets:
                lhacode = tuple(int(i) for i in str(param_id).split())
                card[block.lower()].get(lhacode).value = float(value)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        path = pjoin(out_dir, 'launch_%d_param_card.dat' % index)
        card.write(path)
        paths.append(path)
    return paths


# -- the probe ---------------------------------------------------------------

class ProbeTree(object):
    """<output>/.hrprobe: a mirror of the output with only what a probe build
    of the plain code needs (src, backend, the SubProcesses makefiles and one
    copy of each P* directory measured), so that the probe never touches the
    output's own builds and libraries. The probe builds are kept: measuring
    another card is then one run of each.

    builder, if given, compiles the probes of the directories it is called with
    (the directory they are in, their names there) instead of a make of their
    own: an NLO launch builds them with the rest of the output, on the same
    cores. What it raises (output_error) is an error of the output: a probe
    that does not compile is only absent afterwards."""

    def __init__(self, root, nb_core=None, generic_frame=False, builder=None):
        self.root = os.path.realpath(root)
        self.path = pjoin(self.root, PROBE_TREE)
        from madgraph.various import misc
        self.nb_core = nb_core or misc.available_cores()
        self.generic_frame = generic_frame
        self.builder = builder or self._make
        self.output_error = None

    def reset(self):
        shutil.rmtree(self.path, ignore_errors=True)

    def _skeleton(self):
        if os.path.isfile(pjoin(self.path, '.ready')):
            return
        self.reset()
        ignore = shutil.ignore_patterns(*_BUILD_ARTEFACTS)
        for name in ('src', 'backend', 'include'):
            source = pjoin(self.root, name)
            if os.path.isdir(source):
                shutil.copytree(source, pjoin(self.path, name), symlinks=True,
                                ignore=ignore)
        for name in ('lib', 'Cards', 'SubProcesses'):
            os.makedirs(pjoin(self.path, name), exist_ok=True)
        subproc = pjoin(self.root, 'SubProcesses')
        for name in os.listdir(subproc):
            source = pjoin(subproc, name)
            if not os.path.isdir(source) or os.path.islink(source):
                shutil.copy2(source, pjoin(self.path, 'SubProcesses', name),
                             follow_symlinks=False)
        open(pjoin(self.path, '.ready'), 'w').close()

    def available(self):
        """Whether a probe can be built here."""
        return os.path.isfile(pjoin(self.root, 'SubProcesses', PROBE_MAKEFILE))

    def _target(self, pdir):
        """The copy of P* directory `pdir` in the tree."""
        return pjoin(self.path, 'SubProcesses', os.path.basename(os.path.normpath(pdir)))

    def built(self, pdir):
        return os.path.isfile(pjoin(self._target(pdir), PROBE_PROGRAM))

    def _copy(self, pdir):
        """The sources of the probe of P* directory `pdir`: the plain code. The
        probe build ignores the recycled files anyway (MG_HR_PROBE, HRPROBE=1),
        and it must not carry another's library tag. It never evaluates the EW
        Sudakov amplitudes of an NLO Born: without EWSudakovData.h they are left
        out. NloBornData.h stays: the good helicities of an NLO Born are all
        its helicities, not one of each C-parity pair (MADMATRIX_NLO_BORN)."""
        target = self._target(pdir)
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(pjoin(self.root, 'SubProcesses', os.path.basename(target)),
                        target, symlinks=True,
                        ignore=shutil.ignore_patterns(
                            *(_BUILD_ARTEFACTS + GENERATED + (CHUNKS, RECIPE, STATE, TAG_MK,
                                                              'EWSudakov', 'EWSudakovData.h'))))

    def _make(self, directory, names):
        """Build the probes of the directories `names` of `directory`."""
        subprocess.run(['make', '-j%d' % self.nb_core, '-f', PROBE_MAKEFILE,
                        'DIRS=' + ' '.join(names)], cwd=directory,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def build_all(self, pdirs):
        """Build the probes of `pdirs` (those not built already), all of them in
        one make. Returns {pdir: what went wrong}."""
        todo = [pdir for pdir in pdirs if not self.built(pdir)]
        if not todo:
            return {}
        self._skeleton()
        for pdir in todo:
            self._copy(pdir)
        try:
            self.builder(pjoin(self.path, 'SubProcesses'),
                         [os.path.basename(self._target(pdir)) for pdir in todo])
        except Exception as error:
            if self.builder != self._make:
                self.output_error = error
            raise
        errors = {}
        for pdir in todo:
            target = self._target(pdir)
            if not self.built(pdir):
                try:
                    with open(pjoin(target, 'hrprobe.log'), errors='replace') as fsock:
                        reason = fsock.read()[-1500:]
                except OSError:
                    reason = 'no log'
                errors[pdir] = 'the probe build failed:\n%s' % reason
                shutil.rmtree(target, ignore_errors=True)
            else:
                # only the program and the common library are used again
                for path in glob.glob(pjoin(target, 'build.*')):
                    shutil.rmtree(path, ignore_errors=True)
        return errors

    def run(self, pdir, card):
        """(good helicities, vanishing pairs) of the probe of `pdir` at the card
        of the tree (set_card; `card` is its name in messages), or raise
        RuntimeError."""
        target = self._target(pdir)
        # what the probe records is the good-helicity scan that
        # umami_initialize runs (goodHelScanEvents: 64 RAMBO points under
        # MG_HR_PROBE, half of them boosted, per crossing at its own masses)
        # over every extended flavor id
        env = dict(os.environ, MG_DUMP_GOODHEL='1')
        env.pop('MG_HR_EXACT_ZERO', None)
        env.pop('MG_HR_GENERIC_FRAME', None)
        if self.generic_frame:
            env['MG_HR_GENERIC_FRAME'] = '1'
        try:
            with open(pjoin(pdir, RECIPE)) as fsock:
                exact_zero = json.load(fsock).get('exact_zero')
        except (OSError, ValueError):
            exact_zero = False
        if exact_zero:
            # --axial_gauge: the reference-vector zeros are a rounding residual
            # the collinear limit needs: drop exact zeros only
            env['MG_HR_EXACT_ZERO'] = '1'
        run = subprocess.run([pjoin(target, PROBE_PROGRAM)], cwd=target, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = run.stdout.decode(errors='replace')
        if run.returncode != 0:
            raise RuntimeError('the probe run failed at %s:\n%s' % (card, output[-1500:]))
        good, zeros, offshell = parse_probe_output(output)
        if offshell:
            # its vanishing amplitudes were measured off shell, and the
            # recycled build has no fallback for one it dropped (a crossing
            # with no phase space at all is not scanned)
            raise RuntimeError('no points at the masses of crossing %s at %s '
                               '(RAMBO did not converge)'
                               % (', '.join(str(k) for k in offshell), card))
        if not good:
            raise RuntimeError('the probe found no helicity at %s' % card)
        return good, zeros

    def set_card(self, card):
        """The card the probes of the tree read."""
        # the contents only: the next card overwrites a copy of a read-only one
        shutil.copyfile(card, pjoin(self.path, 'Cards', 'param_card.dat'))

    def measure_all(self, pdirs, cards):
        """The filter of each of `pdirs` at all of `cards` (see combine), or
        the exception that says why there is none: {pdir: filter or exception}."""
        results, todo = {}, list(pdirs)
        for attempt in (0, 1):
            errors = self.build_all(todo)
            results.update((pdir, RuntimeError(error)) for pdir, error in errors.items())
            todo = [pdir for pdir in todo if pdir not in errors]
            measured = {pdir: [] for pdir in todo}
            failed = {}
            for card in cards:
                self.set_card(card)
                def one(pdir, card=card):
                    try:
                        return self.run(pdir, card)
                    except Exception as error:
                        return error
                with ThreadPoolExecutor(self.nb_core) as pool:
                    for pdir, result in zip(todo, pool.map(one, todo)):
                        if isinstance(result, Exception):
                            failed.setdefault(pdir, result)
                        else:
                            measured[pdir].append(result)
            results.update((pdir, combine(measured[pdir]))
                           for pdir in todo if pdir not in failed)
            results.update(failed)
            todo = list(failed)
            if attempt or not todo:
                break
            for pdir in todo:
                # a probe kept from before that no longer runs (the output
                # moved, another compiler): build it again, once
                shutil.rmtree(self._target(pdir), ignore_errors=True)
        return results

    def measure(self, pdir, cards):
        """The filter of `pdir` at all of `cards` (see combine), or raise
        RuntimeError."""
        result = self.measure_all([pdir], cards)[pdir]
        if isinstance(result, Exception):
            raise result
        return result


# -- writing a build ---------------------------------------------------------

def remove_recycled(pdir):
    """Take the recycled build out of `pdir`: the plain code remains."""
    for name in GENERATED:
        if os.path.exists(pjoin(pdir, name)):
            os.remove(pjoin(pdir, name))
    for path in glob.glob(pjoin(pdir, CHUNKS)):
        os.remove(path)


def write_build(pdir, recipe, good, zeros):
    """Write the recycled build of `pdir` for the filter (good, zeros), or the
    plain code when good is None or the build is declined for its size.
    Returns the number of rows built, or None for the plain code."""
    if good is None:
        remove_recycled(pdir)
        return None
    from madmatrix.model_handling import OneProcessExporterMadMatrix
    nrows = OneProcessExporterMadMatrix.write_recycled_recipe(
        pdir, recipe, good, [tuple(pair) for pair in zeros])
    if nrows is None:
        remove_recycled(pdir)
    return nrows


def set_tag(pdir, tag):
    """The library-name tag of `pdir` (see the module docstring)."""
    path = pjoin(pdir, TAG_MK)
    if not tag:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path, 'w') as fsock:
        fsock.write('# --hel_recycling: this build is for another filter than the output\'s\n'
                    '# own (see HelRecyclingFilter.json), its library is named after it\n'
                    'HRTAG = %s\n' % tag)


def drop_objects(pdir):
    """The CPU objects of `pdir` that hold recycled code, which has just
    changed: the build has no dependency on the recycled files. The other
    objects are the same with and without it (sigmaKin_oneFlavorPages in
    backend/simd/SigmaKin.h). A GPU build is the plain code whatever the filter
    (backend/gpu/SigmaKin.cc) and stays."""
    for name in RECYCLED_OBJECTS:
        for path in glob.glob(pjoin(pdir, name)) + glob.glob(pjoin(pdir, 'build.*', name)):
            directory = os.path.basename(os.path.dirname(path))
            if not directory.startswith(('build.cuda', 'build.hip')):
                os.remove(path)


def tagged_me_path(me_path, tag):
    """me_path ('lib/libmadmatrix_<model>_<P>_{device}_{fptype}.so') with tag."""
    return _TAG_RE.sub('', me_path).replace('_{device}', tag + '_{device}', 1)


def strip_tag(name):
    """A library name without its filter tag."""
    return re.sub(r'_hr[0-9a-f]{8}(?=_)', '', name)


# -- the two passes ----------------------------------------------------------

def measure_at_output(root, exporters, card):
    """The generation-time pass of an output that is never launched (a
    standalone one, madmatrix/output.py): measure every --hel_recycling P*
    directory of `exporters` at `card` and write its recycled build, or leave
    the plain code. Its filter is the output's own: the one whose library
    carries no tag."""
    tree = ProbeTree(root)
    tree.reset()
    key = cards_key([card])
    for exporter in exporters:
        pdir = exporter.path
        name = os.path.basename(pdir)
        recipe = exporter.write_hr_recipe()
        state = {'cards': key, 'recycled': False}
        try:
            good, zeros = tree.measure(pdir, [card])
            nrows = write_build(pdir, recipe, good, zeros)
            if nrows is not None:
                state.update(recycled=True, good_hels=good, zero_perhel=zeros)
                logger.info('hel_recycling: %s builds %d helicity rows of %d, '
                            'dropping %d (helicity, amplitude) pairs that vanish',
                            name, nrows, len(recipe['helicities']), len(zeros))
        except Exception as error:
            remove_recycled(pdir)
            logger.warning('hel_recycling warm-up error in %s (%s); it is '
                           'written without recycling.', name, error)
        state['output'] = signature(state)
        write_state(pdir, state)


def defer_at_output(root, exporters):
    """The generation-time pass (madmatrix/output.py): nothing is measured
    here. Every --hel_recycling P* directory of `exporters` keeps the plain
    code, with its recipe, and records that its filter is not measured yet
    (cards None). The first launch measures it at its own parameters
    (update()), and every scan point of a launch does the same at its own.

    The plain code is the output's own build: its library carries no tag, so
    an untagged library is always the plain code and a tagged one a filter."""
    ProbeTree(root).reset()
    for exporter in exporters:
        defer_directory(exporter)


def defer_directory(exporter):
    """defer_at_output for the P* directory of one exporter: its recipe, and
    the state of a filter that is not measured yet."""
    exporter.write_hr_recipe()
    remove_recycled(exporter.path)
    write_state(exporter.path, {'cards': None, 'recycled': False,
                                'output': {'recycled': False}})


def carry_gpu_libraries(root, old_me_path, new_me_path):
    """Give the cuda/hip libraries built under `old_me_path` the name
    `new_me_path` too (both relative to `root`).

    A cuda/hip build is the plain matrix element whatever the filter (see
    backend/gpu/SigmaKin.cc), so the library of the new name is the one
    already built. Without its copy a GPU library built before the filter
    changed (by a GPU run before the first CPU launch measured the filter) is
    lost to subprocesses.json: a gridpack of the CPU run ships lib/ as it is,
    and on a GPU looks for the new name. An existing library of the new name
    is kept."""
    if old_me_path == new_me_path:
        return
    pattern = re.compile(
        re.escape(old_me_path)
        .replace(re.escape('{device}'), '(?P<device>(?:cuda|hip)[^/]*?)')
        .replace(re.escape('{fptype}'), '(?P<fptype>[^/_.]+)') + '$')
    for path in glob.glob(pjoin(root, old_me_path.format(device='*', fptype='*'))):
        match = pattern.search(os.path.relpath(path, root).replace(os.sep, '/'))
        if not match:
            continue
        target = pjoin(root, new_me_path.format(**match.groupdict()))
        if not os.path.exists(target):
            shutil.copy2(path, target)


def update(root, cards, pdirs, nb_core=None, subprocesses_json=None, log=None,
           generic_frame=False, library_tags=True, build_probes=None):
    """The launch-time pass: make the build of every --hel_recycling P*
    directory of `pdirs` (relative to `root`) right at every one of `cards`.

    A directory whose filter was measured at these same cards is left alone;
    otherwise its probe is run at them, and the build is rewritten only when
    the filter comes out different -- under the library name of that filter,
    whose objects are dropped so that the next make rebuilds it. When the
    filter cannot be measured, the plain code is built: it is right at any
    card. subprocesses.json (if given) is updated to the new library names.
    Returns {pdir: new me_path} of the directories whose library changed
    (with subprocesses_json), or {pdir: tag}. Reports to `log` (the caller's
    logger, by default this module's). cards=None: parameters no card can
    say (or a run without recycling), the plain code is built. generic_frame:
    the matrix elements are evaluated in a frame whose beams are not along z
    (see the module docstring). Without library_tags every filter is built
    under the name of the output's own library: for callers that load it in a
    new process each time (NLO). build_probes: see builder in ProbeTree; what
    it raises is raised here, before anything is written."""
    log = log or logger
    key = ['plain'] if cards is None else cards_key(cards, generic_frame)
    tree = ProbeTree(root, nb_core, generic_frame, build_probes)
    tags = {}
    states = {}
    for pdir in pdirs:
        path = pjoin(root, pdir)
        state = read_state(path) if os.path.isfile(pjoin(path, RECIPE)) else None
        if state is not None and state.get('cards') != key:
            states[pdir] = state
    filters = {}
    if cards is not None and states and tree.available():
        paths = [pjoin(root, pdir) for pdir in states]
        try:
            filters = dict(zip(states, map(tree.measure_all(paths, cards).get, paths)))
        except Exception as error:
            if tree.output_error:
                # the output does not build: nothing was measured, and the
                # next launch must do it
                raise
            # whatever stops the probes, the plain code is right
            filters = dict.fromkeys(states, error)
    for pdir, state in states.items():
        path = pjoin(root, pdir)
        name = os.path.basename(os.path.normpath(pdir))
        good, zeros = None, None
        if cards is None:
            pass
        elif not tree.available():
            log.warning('hel_recycling: %s cannot be measured at these parameters '
                        '(no probe driver in this output); it is built without '
                        'recycling.', name)
        elif isinstance(filters[pdir], Exception):
            log.warning('hel_recycling: %s could not be measured at these '
                        'parameters (%s); it is built without recycling.',
                        name, filters[pdir])
        else:
            good, zeros = filters[pdir]
        new = dict(state, cards=key)
        if good is not None:
            new.update(recycled=True, good_hels=good, zero_perhel=zeros)
            if signature(new) == signature(state):
                write_state(path, new)
                log.info('hel_recycling: %s has the same filter at these parameters '
                            '(%d rows, %d vanishing pairs): nothing to rebuild',
                            name, len(good), len(zeros))
                continue
        with open(pjoin(path, RECIPE)) as fsock:
            recipe = json.load(fsock)
        # Until the last write_state, a filter that no measurement gives: an
        # interrupted rewrite is done again, never taken for a finished one
        write_state(path, dict(state, cards=['incomplete'], recycled=True,
                               good_hels=[], zero_perhel=[]))
        nrows = write_build(path, recipe, good, zeros)
        if nrows is None:
            new = dict(state, cards=key, recycled=False)
            new.pop('good_hels', None)
            new.pop('zero_perhel', None)
        if signature(new) == signature(state):
            write_state(path, new)
            continue
        tag = tag_of(new) if library_tags else ''
        set_tag(path, tag)
        drop_objects(path)
        write_state(path, new)
        if nrows is None:
            log.info('hel_recycling: %s is built without recycling at these parameters',
                        name)
        elif state.get('cards') is None:
            # the first measurement of an output that deferred it
            log.info('hel_recycling: %s measured at these parameters: %d helicity '
                        'rows of %d, dropping %d (helicity, amplitude) pairs that vanish',
                        name, nrows, len(recipe['helicities']), len(zeros))
        else:
            log.info('hel_recycling: %s re-measured at these parameters: %d helicity '
                        'rows of %d, dropping %d (helicity, amplitude) pairs (it had %s); '
                        'its library is now %s', name, nrows, len(recipe['helicities']),
                        len(zeros), '%d rows and %d pairs' % (len(state['good_hels']),
                                                              len(state['zero_perhel']))
                        if state.get('recycled') else 'no recycling',
                        'the one of that filter (%s)' % tag if tag else "the output's own")
        tags[pdir] = tag
    if not subprocesses_json or not tags:
        return tags
    with open(subprocesses_json) as fsock:
        entries = json.load(fsock)
    me_paths = {}
    for entry in entries:
        pdir = entry.get('path')
        if pdir in tags:
            previous = entry['me_path']
            entry['me_path'] = tagged_me_path(previous, tags[pdir])
            me_paths[pdir] = entry['me_path']
            carry_gpu_libraries(root, previous, entry['me_path'])
    with open(subprocesses_json, 'w') as fsock:
        json.dump(entries, fsock)
    return me_paths
