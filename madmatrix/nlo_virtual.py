"""The C++ virtual of an mg7 NLO output (dev/notes/nlo_madmatrix_virtual_phase3d.md, the bridge).

For each P directory with a virtual, the directory PMM_B<n>_V holds the virtual's library, which
madmatrix.mk builds when it finds LoopNumerator.h:

- LoopNumerator.h, the kernel (madmatrix/loop_numerator.py), which reads the loop routines of
  src/LoopHelAmps_<model>.h (madmatrix/loop_aloha.py, written once for the output) and the tree
  routines of src/HelAmps_<model>.h (the tree routines of the virtual's Born and counterterm calls
  are among those of the output's tree model);
- LoopCouplings.h, its couplings, masses and widths from the card (madmatrix/loop_couplings.py);
- LoopUmami.cc, the library's UMAMI entry point (backend/common/LoopUmami.h);
- LoopRescue.cc, the double-double rescue library, when a reduction library has a quadruple
  precision (backend/common/LoopRescue.h);
- LoopBuild.mk, the reductions that the library and its rescue link: those that MadLoop's
  virtual of the same P directory links (its makefile's LINKLIBS), with the shims of
  backend/common (loop_libraries).

The rescue reads the flavour couplings at their double values, as MadLoop's rescue does
(MP_GET_FLV_COUPLING_VALUE promotes the DOUBLE COMPLEX of FLV_COUPLING): the kernel's flavour
table reads a second block of couplings, after the others, under QP_FLAVOUR_MACRO.
"""

import hashlib
import os
import re

pjoin = os.path.join

# The macro under which the kernel reads its flavour couplings from the second block
QP_FLAVOUR_MACRO = 'MADMATRIX_LOOP_QP_FLAVOUR_COUPLINGS'

# What the libraries export (backend/common/LoopUmami.h and LoopRescue.h)
LIBRARY_ENTRY_POINTS = ('umami_get_meta', 'umami_supported_inputs', 'umami_required_inputs',
                        'umami_supported_outputs', 'umami_initialize', 'umami_set_parameter',
                        'umami_get_parameter', 'umami_matrix_element', 'umami_free',
                        'madmatrix_loop_set_paths', 'madmatrix_loop_ninjars_retry', 'madmatrix_loop_error')
RESCUE_ENTRY_POINTS = ('madmatrix_loop_rescue_new', 'madmatrix_loop_rescue_run',
                       'madmatrix_loop_rescue_coefficients', 'madmatrix_loop_rescue_delete')

# The reduction libraries of the C++ virtual, by their number in MLReductionLib
REDUCTIONS = {1: 'CutTools', 6: 'Ninja', 7: 'COLLIER', 8: 'NinjaRS', 9: 'TIRust'}


class NloVirtualError(Exception):
    pass


def model_tag(model):
    """The model's name in MadMatrix file names (a restriction's '-' becomes '_')"""
    return model.get('name').replace('-', '_')


def loop_routine_infos(matrix_element):
    """The loop routines that the virtual's kernel calls, as MadLoop asks ALOHA for them, sorted: a
    loop routine with flavour couplings (M) is the one without (its caller resolves the coupling)"""
    wanted = set()
    for info in matrix_element.get_used_lorentz():
        if info and any(t.startswith('L') for t in info[1]):
            wanted.add((info[0], tuple(t for t in info[1] if t != 'M'), info[2]))
    return sorted(wanted)


def tree_routine_infos(matrix_element):
    """The tree routines of the virtual's Born and counterterm calls, as get_used_lorentz gives them"""
    return [info for info in matrix_element.get_used_lorentz()
            if info and not any(t.startswith('L') for t in info[1])]


def write_loop_helamps(model, wanted, complex_mass):
    """The header of the loop routines wanted ((name, tags, outgoing), loop_routine_infos) and the
    names of the routines it defines. ALOHA's symbolic kernel and its loop and complex-mass modes
    are global: they are restored, and the kernel cleaned, before and after"""
    import aloha
    import aloha.aloha_lib as aloha_lib
    import aloha.create_aloha as create_aloha
    from madmatrix import loop_aloha
    saved = aloha.complex_mass, aloha.loop_mode
    aloha_lib.KERNEL.clean()
    aloha.complex_mass = complex_mass
    try:
        aloha_model = create_aloha.AbstractALOHAModel(model.get('modelpath'), explicit_combine=True)
        aloha_model.add_Lorentz_object(model.get('lorentz'))
        aloha_model.compute_subset([(name, list(tags), outgoing) for name, tags, outgoing in wanted])
        routines = [r for r in dict(aloha_model).values() if any(t.startswith('L') for t in r.tag)]
        return loop_aloha.write_loop_helamps_header(routines, model_tag(model))
    finally:
        aloha.complex_mass, aloha.loop_mode = saved
        aloha_lib.KERNEL.clean()


def undefined_routines(header_text, names):
    """Those of names that header_text does not define"""
    return [name for name in names if not re.search(r'\b%s\s*\(' % re.escape(name), header_text)]


def numerator_header(text, writer, includes):
    """LoopNumerator.h: the kernel's text (write_loop_numerator) in namespace madmatrix after the
    includes, with the second flavour table of the rescue under QP_FLAVOUR_MACRO"""
    ncouplings = len(writer.coupling_names)

    def second_block(match):
        shifted = re.sub(r'-?\d+', lambda m: m.group(0) if int(m.group(0)) < 0 else str(int(m.group(0)) + ncouplings),
                         match.group(2))
        return ('#ifdef %s\n#define MADMATRIX_LOOP_QP_FLAVOUR_TABLE 1\n%s%s\n#else\n%s\n#endif'
                % (QP_FLAVOUR_MACRO, match.group(1), shifted, match.group(0)))
    text, count = re.subn(r'^(  static constexpr int flv_coupling\[\d+\]\[\d+\] = )(.*;)$', second_block, text,
                          flags=re.M)
    if count > 1:
        raise NloVirtualError('the kernel has %d flavour tables' % count)
    return ''.join('#include "%s"\n' % name for name in includes) + '\nnamespace madmatrix\n{\n' + text + '}\n'


def fingerprint(text):
    """The library's fingerprint (UMAMI_META_FINGERPRINT): that of its kernel"""
    return hashlib.sha1(text.encode()).hexdigest()[:16]


UMAMI_MAIN = """// Generated by madmatrix/nlo_virtual.py: the UMAMI entry point of the C++ virtual of %(pname)s
#include "LoopNumerator.h"
#include "LoopCouplings.h"
#include "LoopUmami.h"

#ifndef MADMATRIX_LOOP_RESCUE_LIBRARY
#define MADMATRIX_LOOP_RESCUE_LIBRARY "none"
#endif

MADMATRIX_LOOP_UMAMI_ENTRY_POINTS( madmatrix::%(struct)s, "%(filter_prefix)s", MADMATRIX_LOOP_RESCUE_LIBRARY, "%(fingerprint)s" )
"""

RESCUE_MAIN = """// Generated by madmatrix/nlo_virtual.py: the rescue library of the C++ virtual of %(pname)s
#ifndef MADMATRIX_DOUBLEDOUBLE
#error "the rescue is a double-double build"
#endif
#define %(macro)s 1
#include "LoopNumerator.h"
#include "LoopRescue.h"

MADMATRIX_LOOP_RESCUE_ENTRY_POINTS( madmatrix::%(struct)s )
"""


def umami_main(pname, struct, filter_prefix, kernel_fingerprint):
    return UMAMI_MAIN % dict(pname=pname, struct=struct, filter_prefix=filter_prefix,
                             fingerprint=kernel_fingerprint)


def rescue_main(pname, struct):
    return RESCUE_MAIN % dict(pname=pname, struct=struct, macro=QP_FLAVOUR_MACRO)


# --- the reduction libraries --------------------------------------------------------------------

def loop_quad_libraries(pdir):
    """The reduction libraries whose quadruple precision MadLoop's virtual calls, by their number in
    MLReductionLib: LOOPLIBS_QPAVAILABLE in the loop_matrix.f of its directory pdir"""
    with open(pjoin(pdir, 'loop_matrix.f')) as stream:
        text = stream.read()
    available = {}
    for first, values in re.findall(r'DATA LOOPLIBS_QPAVAILABLE\((\d+)(?::\d+)?\)\s*/([^/]*)/', text):
        flags = []
        for item in values.replace(' ', '').split(','):
            count, _, value = item.rpartition('*')
            flags += [value.upper() == '.TRUE.'] * (int(count) if count else 1)
        for k, flag in enumerate(flags):
            available[int(first) + k] = flag
    if not available:
        raise NloVirtualError('no LOOPLIBS_QPAVAILABLE in %s' % pjoin(pdir, 'loop_matrix.f'))
    return {library for library, flag in available.items() if flag}


def link_directory(words, library, pdir):
    """The directory of -l<library> in MadLoop's link line (words, run in pdir): its -L word, which
    the exporter writes before it"""
    k = words.index('-l' + library)
    if k == 0 or not words[k - 1].startswith('-L'):
        raise NloVirtualError('-l%s without its -L directory in MadLoop\'s link line' % library)
    return os.path.normpath(pjoin(pdir, words[k - 1][2:]))


def module_directory(directories, module):
    """The directory of a Fortran module file next to the library directories: <dir>/../include,
    <dir> or <dir>/include"""
    candidates = [c for d in directories for c in (pjoin(d, '..', 'include'), d, pjoin(d, 'include'))]
    found = next((os.path.normpath(c) for c in candidates if os.path.isfile(pjoin(c, module))), None)
    if found is None:
        raise NloVirtualError('%s is not next to the libraries MadLoop links: %s' % (module, directories))
    return found


def loop_libraries(words, output, pdir, fc):
    """The reduction libraries of LoopVirtual.cc that MadLoop links (words: its link line, run in
    pdir), as the virtual's builds take them: a list of (macros, shims, rescue), shims being the
    Fortran sources of backend/common to compile with the directory of their library's module,
    and rescue the words that link the library into the rescue library (None to leave it out).
    The macros of the quadruple precisions follow LOOPLIBS_QPAVAILABLE (loop_quad_libraries)."""
    quad = loop_quad_libraries(pdir)
    found = []
    if '-lninja' in words:
        # Ninja's double precision, called directly; its quadruple precision through
        # LoopNinjaQuad.f90, against its quadninja module. The rescue shares the executable's
        # libninja when it is a shared library, and leaves the double-precision Ninja alone.
        ninja = link_directory(words, 'ninja', pdir)
        if 6 in quad:
            rescue = ['-L' + ninja, '-lninja', '-Wl,-rpath,' + ninja]
            if '-lavh_olo' in words:
                rescue += ['-L' + link_directory(words, 'avh_olo', pdir), '-lavh_olo']
            found.append((['-DMADMATRIX_LOOP_NINJA', '-DMADMATRIX_LOOP_NINJA_QUAD'],
                          [('LoopNinjaQuad.f90', module_directory([ninja], 'mninja.mod'))], rescue))
        else:
            found.append((['-DMADMATRIX_LOOP_NINJA'], [], None))
    if '-lcollier' in words:
        # LoopCollier.f90, against the modules of the COLLIER that MadLoop links. COLLIER has no
        # quadruple precision, and its state is global: the rescue leaves it alone.
        dirs = [os.path.normpath(pjoin(pdir, w[2:])) for w in words if w.startswith('-L')] + [
            pjoin(output, 'lib', 'collier_lib')]
        found.append((['-DMADMATRIX_LOOP_COLLIER'], [('LoopCollier.f90', module_directory(dirs, 'collier.mod'))], None))
    if '-lcts' in words or any(os.path.basename(w).startswith('libcts.') for w in words):
        # LoopCutTools.f90, on the CutTools that MadLoop links (its quadruple-precision build), and
        # the rescue's own copy of its static library
        dirs = [os.path.normpath(pjoin(pdir, w[2:])) for w in words if w.startswith('-L')]
        cts = next((pjoin(d, 'libcts.a') for d in dirs if os.path.isfile(pjoin(d, 'libcts.a'))), None)
        if cts is None:
            raise NloVirtualError('libcts.a is not where MadLoop links CutTools: %s' % dirs)
        found.append((['-DMADMATRIX_LOOP_CUTTOOLS'], [('LoopCutTools.f90', None)], [cts]))
    from madgraph.various import ninjars_install, tirust_install
    if '-lninjars' in words:
        # NinjaRS through LoopNinjaRS.f90, against its module: the rescue links its own copy, with
        # NinjaRS's compiler runtime first as MadLoop's link line has it
        ninjars = link_directory(words, 'ninjars', pdir)
        rescue = (list(ninjars_install.pre_link_flags(ninjars, fc)) + ['-L' + ninjars, '-lninjars'] +
                  list(ninjars_install.native_link_flags(ninjars)))
        found.append((['-DMADMATRIX_LOOP_NINJARS'] + (['-DMADMATRIX_LOOP_NINJARS_QUAD'] if 8 in quad else []),
                      [('LoopNinjaRS.f90', module_directory([ninjars], 'mninjars.mod'))], rescue))
    if '-ltirust' in words:
        # TIRust through LoopTIRust.f90, against its module: the rescue links its own copy of the
        # module, and the shared library of TIRust's Rust side
        tirust = link_directory(words, 'tirust', pdir)
        rescue = (list(tirust_install.pre_link_flags(tirust)) + ['-L' + tirust, '-ltirust'] +
                  list(tirust_install.native_link_flags(tirust)) + ['-Wl,-rpath,' + tirust])
        found.append((['-DMADMATRIX_LOOP_TIRUST'] + (['-DMADMATRIX_LOOP_TIRUST_QUAD'] if 9 in quad else []),
                      [('LoopTIRust.f90', module_directory([tirust], 'mtirust.mod'))], rescue))
    return found


def has_rescue(libraries):
    """Does one of the libraries (loop_libraries) give the rescue a quadruple precision?"""
    return any(any(m == '-DMADMATRIX_LOOP_CUTTOOLS' or m.endswith('_QUAD') for m in macros)
               for macros, _, rescue in libraries if rescue is not None)


def madloop_link_words(vdir, libdir):
    """The words of the link line of MadLoop's virtual in vdir (its makefile's LINKLIBS), with
    $(LIBDIR) the output's lib directory, relative to vdir"""
    import shlex
    with open(pjoin(vdir, 'makefile')) as stream:
        text = stream.read()
    match = re.search(r'^LINKLIBS\s*=(.*)$', text, re.M)
    if not match:
        raise NloVirtualError('no LINKLIBS in %s' % pjoin(vdir, 'makefile'))
    return [w.replace('$(LIBDIR)', libdir) for w in shlex.split(match.group(1))]


def double_link_words(words, output, vdir):
    """The words that link the reductions into the virtual's double library, from MadLoop's link
    line (words, run in vdir): its static CutTools and COLLIER (the state of both is global: the
    library has copies of its own, hidden by its export list), the other libraries as MadLoop
    links them, with their directories in the library's run path"""
    out = []
    dirs = []
    k = 0
    while k < len(words):
        word = words[k]
        if word.startswith('-L'):
            directory = os.path.normpath(pjoin(vdir, word[2:]))
            dirs.append(directory)
            out.append('-L' + directory)
        elif word == '-lcts' or word == '-lcollier':
            name = 'lib%s.a' % word[2:]
            static = next((pjoin(d, name) for d in reversed(dirs) if os.path.isfile(pjoin(d, name))), None)
            if static is None and word == '-lcts':
                raise NloVirtualError('libcts.a is not where MadLoop links CutTools: %s' % dirs)
            out.append(static or word)
        elif word in ('-ldhelas', '-lmodel', '-liregi') or word.startswith('-lMadLoop'):
            # MadLoop's own Fortran, and IREGI, which the C++ virtual does not call
            pass
        else:
            out.append(word)
        k += 1
    out += ['-Wl,-rpath,' + d for d in dict.fromkeys(dirs) if not d.startswith(os.path.normpath(output))]
    return out


def relative_words(words, output, dirpath):
    """words with the paths into the output relative to dirpath, which the build runs in (the
    output can move); the run paths stay absolute"""
    output = os.path.normpath(output)
    out = []
    for word in words:
        for prefix in ('-L', '-I', ''):
            path = word[len(prefix):]
            if word.startswith(prefix) and os.path.isabs(path) and \
                    (os.path.normpath(path) + os.sep).startswith(output + os.sep):
                word = prefix + os.path.relpath(path, dirpath)
                break
        out.append(word)
    return out


def build_fragment(process_id, madloop, libraries, double_words, fc, output, dirpath):
    """LoopBuild.mk, which madmatrix.mk includes in the directory of a C++ virtual: the reductions
    (libraries: loop_libraries) of the double library and of the rescue, and the words that link
    them (double_words: double_link_words; those of the rescue from libraries)"""
    import shlex

    def words(values):
        return ' '.join(shlex.quote(w) for w in relative_words(values, output, dirpath))

    def shims(entries):
        return ' '.join(source for source, _ in entries)
    double_shims = [shim for _, entries, _ in libraries for shim in entries]
    rescue_libraries = [entry for entry in libraries if entry[2] is not None]
    rescue_shims = [shim for _, entries, _ in rescue_libraries for shim in entries]
    lines = [
        '# Generated by madmatrix/nlo_virtual.py: the reductions of the C++ virtual of %s, as' % process_id,
        '# MadLoop\'s virtual %s links them' % madloop,
        '# the Fortran compiler of the reductions\' modules',
        'ifeq ($(origin FC),default)',
        'FC = %s' % fc,
        'endif',
        'LOOP_DEFINES = %s' % ' '.join(m for macros, _, _ in libraries for m in macros),
        'LOOP_SHIMS = %s' % shims(double_shims),
        'LOOP_LINK = %s' % words(double_words),
        'LOOP_RESCUE = %d' % has_rescue(libraries),
        'LOOP_RESCUE_DEFINES = %s' % ' '.join(m for macros, _, _ in rescue_libraries for m in macros),
        'LOOP_RESCUE_SHIMS = %s' % shims(rescue_shims),
        'LOOP_RESCUE_LINK = %s' % words([w for _, _, rescue in rescue_libraries for w in rescue]),
    ]
    for source, include in dict.fromkeys(double_shims + rescue_shims):
        lines.append('LOOP_SHIM_INCLUDE_%s = %s' % (source[:-len('.f90')],
                                                   words(['-I' + include]) if include else ''))
    return '\n'.join(lines) + '\n'


def write_export_lists(dirpath, rescue):
    """The symbols that the virtual's library (LoopExports) and its rescue (LoopRescueExports)
    export: a list for ld64 (.txt) and a version script for GNU ld (.map)"""
    lists = [('LoopExports', LIBRARY_ENTRY_POINTS)]
    if rescue:
        lists.append(('LoopRescueExports', RESCUE_ENTRY_POINTS))
    for name, symbols in lists:
        with open(pjoin(dirpath, name + '.txt'), 'w') as stream:
            stream.write(''.join('_%s\n' % s for s in symbols))
        with open(pjoin(dirpath, name + '.map'), 'w') as stream:
            stream.write('{\n  global: %s;\n  local: *;\n};\n' % '; '.join(symbols))


# The Fortran bridge of the virtual (Template/NLO/SubProcesses/virtual_madmatrix.f,
# Template/NLO/Source/BornSupport/mc_virtual_madmatrix.f90): what a P directory with a
# C++ virtual holds besides its manifest
BRIDGE_SOURCE = 'virtual_madmatrix.f'


def _fortran_string(name, value):
    """A CHARACTER*(*) PARAMETER of fixed-form Fortran, its value on a line of its own."""
    if "'" in value or len(value) > 60:
        raise NloVirtualError('cannot write %s=%r in nlo_virtual.inc' % (name, value))
    return ["      CHARACTER*(*) %s" % name,
            "      PARAMETER (%s=" % name,
            "     $ '%s')" % value]


def bridge_include(manifest, born_squared_orders):
    """nlo_virtual.inc of a P directory: its library (manifest, from
    generate_virtual_process), its number of virtual flavours (MadLoop's
    NVIRTUAL_FLAVORS) and MadLoop's NSQSO_BORN and PROC_PREFIX."""
    lines = ['c The C++ virtual of this P directory (virtual_madmatrix.f)']
    for name, value in (('NLO_VIRTUAL_LIBRARY', manifest['library_process_id']),
                        ('NLO_VIRTUAL_MODEL', manifest['library_model']),
                        ('NLO_VIRTUAL_FINGERPRINT', manifest['fingerprint']),
                        ('NLO_VIRTUAL_SPLIT_ORDERS', ','.join(manifest['split_order_names'])),
                        ('NLO_VIRTUAL_FILTER_PREFIX', manifest['filter_prefix'])):
        lines += _fortran_string(name, value)
    lines += ['      INTEGER NLO_VIRTUAL_NFLAVOURS',
              '      PARAMETER (NLO_VIRTUAL_NFLAVOURS=%d)' % manifest['flavour_count'],
              '      INTEGER NLO_VIRTUAL_NSQSO_BORN',
              '      PARAMETER (NLO_VIRTUAL_NSQSO_BORN=%d)' % born_squared_orders]
    return '\n'.join(lines) + '\n'


def bridge_fragment(manifest):
    """nlo_virtual.mk of a P directory, which the makefile of an mg7 output
    includes before its rules: the bridge (virtual_madmatrix.o) in place of
    MadLoop's virtual (libMadLoop.a and its reductions). make NLO_VIRTUAL=fortran
    links MadLoop instead, for comparisons, until the output has no Fortran
    virtual (G7); the programs are linked again when it changes."""
    return '\n'.join([
        '# The C++ virtual of this P directory (%s, nlo_virtual_manifest.json)'
        % manifest['library_process_id'],
        '# in place of MadLoop\'s (madmatrix/nlo_virtual.py). NLO_VIRTUAL=fortran',
        '# links MadLoop\'s virtual instead.',
        'NLO_VIRTUAL ?= madmatrix',
        'ifeq ($(NLO_VIRTUAL),madmatrix)',
        'libmadloop = virtual_madmatrix.o',
        'libcuttools =',
        'virtual_madmatrix.o: virtual_madmatrix.f nlo_virtual.inc coupl.inc $(LIBDIR)mc_virtual_madmatrix.mod',
        '\t$(FC) $(FFLAGS) -c -I$(LIBDIR) $< -o $@',
        'else ifneq ($(NLO_VIRTUAL),fortran)',
        '$(error NLO_VIRTUAL is madmatrix or fortran, not $(NLO_VIRTUAL))',
        'endif',
        '.PHONY: nlo_virtual_force',
        'nlo_virtual_identity: nlo_virtual_force',
        '\t@echo \'$(NLO_VIRTUAL)\' > $@.new; cmp -s $@.new $@ || mv $@.new $@; rm -f $@.new',
        'check_poles check_sudakov check_sudakov_angle2 madevent_mintFO madevent_mintMC: nlo_virtual_identity',
        '# the makefile\'s first rule stays its default goal',
        '.DEFAULT_GOAL :=',
        '']) + '\n'


def include_bridge_fragments(makefile):
    """The makefile of the P directories of an mg7 output (makefile_fks_dir)
    includes their nlo_virtual.mk, before its rules read libmadloop and
    after it sets LIBDIR."""
    with open(makefile) as stream:
        text = stream.read()
    anchor = 'LIBDIR = $(abspath ../../lib/)/\n'
    if text.count(anchor) != 1:
        raise NloVirtualError('%s does not set LIBDIR once as expected' % makefile)
    text = text.replace(anchor, anchor + '# the C++ virtual (madmatrix/nlo_virtual.py)\n'
                        '-include nlo_virtual.mk\n')
    with open(makefile, 'w') as stream:
        stream.write(text)
