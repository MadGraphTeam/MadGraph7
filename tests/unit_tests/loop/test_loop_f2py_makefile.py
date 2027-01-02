"""The f2py recipes of the MadLoop standalone makefile suit both f2py backends.

The meson backend (numpy >= 1.26, and the only one on Python >= 3.12) differs
from distutils in ways that make a recipe fail to build, or build a module
that does not import:
- it names a meson variable after each -l library ('.' becomes '_'), so
  -lstdc++, -lc++ and a library named after an output with a '-' stop the
  build;
- it links .a files given as sources before its objects, where they resolve
  nothing;
- it compiles copies of the sources in a temporary directory, so INCLUDE files
  are not found and files with the same name overwrite each other;
- it takes the Fortran compiler from FC and ignores --f77exec.
matrix2py, allmatrix2py and all_matrix2py are therefore all built the same
way: a shared library, linked by the C++ compiler, carries the objects and the
C++ runtime, and f2py only wraps it, through LDFLAGS and one -l.
The recipes are read with ``make -n`` in a stub output, so neither a compiler
nor numpy is needed.
"""
import ast
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from madgraph import MG5DIR
from madgraph.core import base_objects
from madgraph.loop import loop_exporters
from madgraph.loop import loop_helas_objects

SUBPROCESSES = Path(MG5DIR) / 'Template/loop_material/StandAlone/SubProcesses'
# numpy.f2py._backends._meson: "<lib with '.' replaced by '_'> = declare_dependency(...)"
MESON_IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')
# a restricted model names its output this way: the '-' must not reach -l
OUTPUT = 'PROC_sm-no_b_mass_0'
PLATFORMS = (('Linux', '-lstdc++', 'so'), ('Darwin', '-lc++', 'dylib'))


@unittest.skipUnless(shutil.which('make'), 'make is required')
class LoopF2PYMakefileTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='loop-f2py-makefile-')
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)

    def write_output(self, uname, stdlib, dylibext, extra_tir_libs=''):
        """A loop standalone output with Ninja and two subprocesses, whose
        sources and objects exist so that make -n prints the f2py recipes."""
        out = self.output / uname / OUTPUT
        (out / 'Source').mkdir(parents=True)
        (out / 'Source/make_opts').write_text(
            'FC=gfortran\nCXX=c++\nF2PY=f2py\nSTDLIB=%s\nUNAME=%s\nlibext=a\n'
            'dylibext=%s\nDYNLIBFLAG=%s\n'
            % (stdlib, uname, dylibext,
               '-dynamiclib' if uname == 'Darwin' else '-shared -fPIC'))
        (out / 'lib').mkdir()
        for lib in ('dhelas', 'model', 'cts', 'iregi'):
            (out / 'lib' / ('lib%s.a' % lib)).touch()
        ninja = out / 'HEPTools/lib'
        ninja.mkdir(parents=True)
        for lib in ('ninja', 'avh_olo'):
            (ninja / ('lib%s.a' % lib)).touch()
        sub = out / 'SubProcesses'
        sub.mkdir()
        shutil.copy(SUBPROCESSES / 'makefile', sub / 'makefile')
        definitions = (SUBPROCESSES / 'MadLoop_makefile_definitions.inc').read_text()
        (sub / 'MadLoop_makefile_definitions').write_text(definitions % {
            'link_tir_libs': '-liregi -L%s/ -lninja -L%s/ -lavh_olo %s' % (
                ninja, ninja, extra_tir_libs),
            'tir_libs': '$(LIBDIR)libiregi.$(libext) %s/libninja.$(libext) '
                        '%s/libavh_olo.$(libext)' % (ninja, ninja),
            'tir_dylibs': '%s/libninja.$(dylibext)' % ninja,
            'tir_include': '-I %s/../include' % ninja,
            'prefix': 'P', 'doto': '%.o', 'dotf': '%.f',
            'rpaths_libs': '-Wl,-rpath,%s ' % ninja})
        common = ['MadLoopParamReader.f', 'MadLoopCommons.f', 'mg5_citation.f']
        files = common + ['all_matrix.f', 'f2py_wrapper.f']
        for pdir in ('P0_uux_z', 'P1_ddx_z'):
            (sub / pdir).mkdir()
            (sub / pdir / 'makefile').symlink_to('../makefile')
            files += ['%s/%s' % (pdir, name) for name in common + ['f2py_wrapper.f']]
        # one source for each pattern of the library of MadLoop
        patterns = re.findall(r'\$\(wildcard \$\(LOOP_PREFIX\)\*/(\S+)\.f\)',
                              (SUBPROCESSES / 'makefile').read_text())
        self.assertIn('onia_loop', patterns)
        self.sources = [name.replace('*', '1').replace('?', 's') for name in patterns
                        if name != 'f2py_wrapper']
        files += ['P1_ddx_z/%s.f' % name for name in self.sources]
        for name in files:
            (sub / name).touch()
        for name in files:
            (sub / name).with_suffix('.o').touch()
        return sub

    def dry_run(self, directory, target):
        result = subprocess.run(
            ['make', '-n', 'SHELL=%s' % (shutil.which('bash') or '/bin/sh'), target],
            cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        return result.stdout.splitlines()

    def f2py_calls(self, lines):
        calls = []
        for line in lines:
            words = shlex.split(line)
            if 'f2py' not in words:
                continue
            start = words.index('f2py')
            env = dict(word.split('=', 1) for word in words[:start])
            calls.append((env, words[start + 1:], line))
        self.assertTrue(calls, '\n'.join(lines))
        return calls

    def library_link(self, lines, library, dylibext):
        """The C++ compiler line that links lib<library>.<dylibext>."""
        name = 'lib%s.%s' % (library, dylibext)
        links = [shlex.split(line) for line in lines
                 if line.startswith('c++ ') and name in shlex.split(line)]
        self.assertEqual(len(links), 1, '\n'.join(lines))
        return links[0]

    def check_build(self, lines, uname, stdlib, dylibext, sources):
        """Check the f2py calls of a recipe, and return the environment of the
        build call with its run path made independent of the directory."""
        calls = self.f2py_calls(lines)
        for env, args, line in calls:
            for arg in args:
                self.assertNotIn(arg, ('-lc++', '-lstdc++'), line)
                if arg.startswith('-l'):
                    self.assertRegex(arg[2:].replace('.', '_'), MESON_IDENTIFIER,
                                     'meson cannot name this library:\n' + line)
                self.assertFalse(arg.startswith('-Wl'), 'f2py rejects linker options:\n' + line)
                self.assertFalse(arg.endswith(('.a', '.o')),
                                 'the library carries the objects:\n' + line)
        (env, args, line), = [call for call in calls if '-c' in call[1]]
        self.assertEqual([arg for arg in args if arg.endswith(('.f', '.f90', '.pyf'))],
                         sources, line)
        self.assertEqual(env.get('FC'), 'gfortran', line)
        ldflags = env.get('LDFLAGS', '').split()
        self.assertNotIn(stdlib, ldflags, 'the library carries the C++ runtime:\n' + line)
        here = ldflags[0]
        self.assertTrue(here.startswith('-Wl,-rpath,'), line)
        (library,) = [arg[2:] for arg in args if arg.startswith('-l')]
        link = self.library_link(lines, library, dylibext)
        self.assertIn(stdlib, link)
        self.assertIn('mg5_citation.o', link)
        return {key: value.replace(here[len('-Wl,-rpath,'):], '<HERE>')
                for key, value in env.items()}, link

    def test_recipes_match_all_matrix2py(self):
        for uname, stdlib, dylibext in PLATFORMS:
            with self.subTest(uname=uname):
                sub = self.write_output(uname, stdlib, dylibext)
                reference, liball = self.check_build(
                    self.dry_run(sub, 'all_matrix2py.so'), uname, stdlib, dylibext,
                    ['f2py_wrapper.f'])
                self.assertIn('all_matrix.o', liball)
                # a source missing here (onia_loop.f was) stops the import of
                # the module, also for the other processes
                for name in self.sources:
                    self.assertIn('P1_ddx_z/%s.o' % name, liball)

                lines = self.dry_run(sub, 'allmatrix2py.so')
                env, link = self.check_build(lines, uname, stdlib, dylibext,
                                             ['allmatrix2py.pyf'])
                self.assertEqual(env, reference)
                self.assertEqual(link, liball)
                (signature,) = [args for _, args, _ in self.f2py_calls(lines) if '-h' in args]
                for wrapper in ('P0_uux_z/f2py_wrapper.f', 'P1_ddx_z/f2py_wrapper.f'):
                    self.assertIn(wrapper, signature)

                pdir = sub / 'P0_uux_z'
                lines = self.dry_run(pdir, 'matrix2py.so')
                env, link = self.check_build(lines, uname, stdlib, dylibext,
                                             ['matrix2py.pyf'])
                self.assertEqual(env, reference)
                self.assertIn('f2py_wrapper.o', link)
                (signature,) = [args for _, args, _ in self.f2py_calls(lines) if '-h' in args]
                self.assertIn('f2py_wrapper.f', signature)

    def test_ldflags_carry_run_paths_but_no_loop_library(self):
        """meson links LDFLAGS into its compiler sanity check and runs it in its
        build directory. TIRust with internal dependencies links a shared
        library found only through a relative run path, so LDFLAGS must keep
        the run path but not the library, which the wrapped library carries."""
        relative = {'Linux': '-Wl,-rpath,\\$$ORIGIN:\\$$ORIGIN/../lib',
                    'Darwin': '-Wl,-rpath,@loader_path -Wl,-rpath,@loader_path/../lib'}
        for uname, stdlib, dylibext in PLATFORMS:
            with self.subTest(uname=uname):
                run_path = relative[uname]
                libraries = ['/gcc/libgcc.a', '-lgcc_s', '-ltirust', '-lmadloop_tirust', '-ldl']
                sub = self.write_output(
                    uname, stdlib, dylibext,
                    ' '.join(libraries[:2] + ['-L$(LIBDIR)'] + libraries[2:] + [run_path]))
                # shlex keeps the backslash of \$ inside double quotes; a shell drops it
                expected = run_path.replace('\\$$', '$').split()
                loop_libraries = libraries + ['-lcts', '-liregi', '-lninja', '-lavh_olo']
                for directory, target in ((sub, 'all_matrix2py.so'),
                                          (sub, 'allmatrix2py.so'),
                                          (sub / 'P0_uux_z', 'matrix2py.so')):
                    lines = self.dry_run(directory, target)
                    (env, args, line), = [call for call in self.f2py_calls(lines)
                                          if '-c' in call[1]]
                    ldflags = env['LDFLAGS'].replace('\\$', '$').split()
                    for flag in expected:
                        self.assertIn(flag, ldflags, line)
                    self.assertEqual([flag for flag in ldflags if flag in loop_libraries],
                                     [], line)
                    (library,) = [arg[2:] for arg in args if arg.startswith('-l')]
                    link = self.library_link(lines, library, dylibext)
                    for flag in libraries:
                        self.assertIn(flag, link)


@unittest.skipUnless(shutil.which('make'), 'make is required')
class LoopF2PYExampleScriptsTest(unittest.TestCase):
    """The check_sa.py written next to these makefiles build their f2py module
    and run, from the first call on. The module is a python stand-in that a
    stub makefile puts in place, so neither a compiler nor numpy is needed."""

    TEMPLATES = Path(MG5DIR) / 'madgraph/iolibs/template_files'
    # like f2py, the recipe does not write the file its target is named after
    MAKEFILE = '%2py.so:\n\tcp $*2py.stub $*2py.py\n'
    MOMENTA = '500. 0. 0. 500.\n500. 0. 0. -500.\n'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='loop-f2py-scripts-')
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        (self.directory / 'makefile').write_text(self.MAKEFILE)
        (self.directory / 'f2py_wrapper.f').touch()

    def write_all(self, stub):
        """The script of SubProcesses, for all the processes (--prefix=int)"""
        exporter = object.__new__(loop_exporters.LoopProcessOptimizedExporterFortranSA)
        exporter.write_f2py_check_sa(None, str(self.directory / 'check_sa.py'))
        (self.directory / 'all_matrix2py.stub').write_text(stub)

    def run_script(self, cwd=None):
        result = subprocess.run([sys.executable, str(self.directory / 'check_sa.py')],
                                cwd=cwd or self.directory,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        return result.stdout

    ALL_STUB = """
def initialise(path): assert path.endswith('param_card.dat')
def set_madloop_path(path): assert path.endswith('MadLoop5_resources')
def get_pdg_order():
    # filled up with zeros to the largest number of particles
    return [[21, 21, 25, 0], [21, 21, 25, 0], [21, 21, 25, 21]], [4, 0, 2]
def smatrixhel(pdgs, procid, p, alphas, scales2, nhel):
    assert len(p) == 4 and all(len(x) == len(pdgs) for x in p), p
    assert scales2 == 91.188**2
    return 100. * len(pdgs) + procid, 213
"""

    def test_all_processes(self):
        self.write_all(self.ALL_STUB)
        final = {3: '1000. 0. 0. 0.\n', 4: '500. 0. 500. 0.\n500. 0. -500. 0.\n'}
        (self.directory / 'PS.input').write_text(
            'Process=[21,21,25]\n%s\nProcess=[21,21,25,21]\n%s'
            % (self.MOMENTA + final[3], self.MOMENTA + final[4]))
        output = self.run_script()
        self.assertNotIn('ERROR', output)
        for line in ('[21, 21, 25]: process id: 4', '[21, 21, 25]: process id: 0',
                     '[21, 21, 25, 21]: process id: 2'):
            self.assertIn(line, output)
        # one result per process, also for those that differ only by their id
        self.assertEqual([float(value) for value in
                          re.findall(r'^\*       (\S+) +\*$', output, re.M)],
                         [304., 300., 402.])

    def test_all_processes_bad_input(self):
        self.write_all(self.ALL_STUB)
        self.assertIn('No kinematics defined', self.run_script())
        # the format of the P* directories
        for text in (self.MOMENTA + '1000. 0. 0. 0.\n', ''):
            (self.directory / 'PS.input').write_text(text)
            self.assertIn('ERROR: File PS.input is malformed', self.run_script())
        for process, momenta in (('[1,-1,25]', 3), ('[21,21,25,21]', 3)):
            (self.directory / 'PS.input').write_text(
                'Process=%s\n%s' % (process, '1. 0. 0. 1.\n' * momenta))
            output = self.run_script()
            self.assertIn('ERROR: [%s]' % process[1:-1].replace(',', ', '), output)
            self.assertNotIn('Finite part', output)

    def test_all_processes_calls_the_wrapper(self):
        """The routines called exist, with the arguments given, in the Fortran
        wrapper of the module that is built (renamed f77_* in all_matrix.f)."""
        script = (self.TEMPLATES / 'loop_optimized/check_sa_all.py.inc').read_text()
        wrapper = (self.TEMPLATES / 'loop/f2py_wrapper_subproccesses.f').read_text()
        wrapper = re.sub(r'\n     [^ 0]', '', wrapper).lower()
        routines = {name: [arg.strip() for arg in args.split(',')] for name, args in
                    re.findall(r'^ +subroutine (\w+)\(([^)]*)\)', wrapper, re.M)}
        calls = {node.func.attr: [keyword.arg for keyword in node.keywords]
                 for node in ast.walk(ast.parse(script)) if isinstance(node, ast.Call)
                 and ast.unparse(node.func).startswith('all_matrix2py.')}
        self.assertEqual(set(calls), {'initialise', 'set_madloop_path',
                                      'get_pdg_order', 'smatrixhel'})
        for name, keywords in calls.items():
            self.assertIn(name, routines)
            self.assertLessEqual(set(keywords), set(routines[name]))

    def test_one_process(self):
        script = (self.TEMPLATES / 'loop_optimized/check_sa.py.inc').read_text()
        (self.directory / 'check_sa.py').write_text(
            script.format('p= [[None,]*4]*3', 'g g > h', 'ml5_0_'))
        (self.directory / 'PS.input').write_text(self.MOMENTA + '1000. 0. 0. 0.\n')
        (self.directory / 'MadLoop5_resources').mkdir()
        (self.directory / 'matrix2py.stub').write_text("""
import os
def ml5_0_initialise(path): assert path.endswith('param_card.dat')
def ml5_0_get_me(p, alphas, scale2, nhel):
    assert os.path.isdir('MadLoop5_resources') # where MadLoop looks for it
    assert scale2 == 91.188**2
    return 42., 213
""")
        for call, cwd in (('first', None), ('second', None), ('elsewhere', '/')):
            output = self.run_script(cwd)
            self.assertEqual('Trying to' in output, call == 'first', output)
            self.assertNotIn('ERROR', output)
            self.assertIn('4.2000000000', output)

    def test_long_param_card_path(self):
        """The scripts pass an absolute path: 128 characters were not enough"""
        for name in ('loop_optimized/check_py.f.inc', 'loop/f2py_wrapper_subproccesses.f'):
            text = (self.TEMPLATES / name).read_text()
            lengths = re.findall(r'^ +CHARACTER[(*](\d+)\)? +PATH$', text, re.M | re.I)
            self.assertTrue(lengths, name)
            self.assertEqual(set(lengths), {'512'}, name)

    def test_failing_build_is_reported(self):
        self.write_all(self.ALL_STUB)
        (self.directory / 'all_matrix2py.stub').unlink()
        output = self.run_script()
        self.assertIn("ERROR: Failed to produce 'all_matrix2py'", output)
        self.assertIn('all_matrix2py.stub', output)


class LoopF2PYProcessesTest(unittest.TestCase):
    """The processes that all_matrix2py knows, and their ids"""

    UUX, CCX, DDX = [(pdg, -pdg, -11, 11) for pdg in (2, 4, 1)]

    class MatrixElement(dict):
        def __init__(self, process_id, *pdgs, nonia=0):
            super().__init__(processes=[base_objects.Process({
                'id': process_id,
                'legs': base_objects.LegList([base_objects.Leg({'id': pdg}) for pdg in codes])})
                for codes in pdgs or [(21, 21, 25)]])
            self.nonia = nonia

        def get_nonia(self):
            return self.nonia

    def unique_ids(self, *matrix_elements):
        """The ids after set_unique_process_ids for (id, pdgs, pdgs, ...)"""
        matrix_elements = [self.MatrixElement(*me) for me in matrix_elements]
        loop_helas_objects.set_unique_process_ids(matrix_elements)
        self.assertEqual([me['processes'][0].get('uid') for me in matrix_elements],
                         list(range(1, len(matrix_elements) + 1)))
        return [[proc.get('id') for proc in me['processes']] for me in matrix_elements]

    def test_unique_ids(self):
        # the ids of the user, and the one of processes without @N, stay
        self.assertEqual(self.unique_ids([4, self.UUX], [1, self.UUX, self.CCX], [0, self.UUX]),
                         [[4], [1, 1], [0]])
        self.assertEqual(self.unique_ids([0], [0], [0]), [[0], [2], [3]])
        # u u~ and c c~ share their matrix elements: c c~ kept id 0 in the
        # second one, which replaced the first one in all_matrix2py
        self.assertEqual(self.unique_ids([0, self.UUX, self.CCX], [0, self.UUX, self.CCX]),
                         [[0, 0], [2, 2]])
        # no clash: the reweighting finds c c~ with the id of the user
        self.assertEqual(self.unique_ids([1, self.DDX], [1, self.UUX, self.CCX]), [[1], [2, 1]])
        # 3 is in use: two processes had the prefix ML5_3_
        self.assertEqual(self.unique_ids([3], [0], [0]), [[3], [0], [4]])
        self.assertEqual(self.unique_ids([0], [0], [2], [0]), [[0], [3], [2], [4]])

    def dispatch(self, *processes):
        """[(prefix, condition on procid)] in the SMATRIXHEL of all_matrix.f"""
        tmp = tempfile.TemporaryDirectory(prefix='loop-f2py-dispatch-')
        self.addCleanup(tmp.cleanup)
        (Path(tmp.name) / 'SubProcesses').mkdir()
        exporter = object.__new__(loop_exporters.LoopProcessOptimizedExporterFortranSA)
        exporter.dir_path = tmp.name
        exporter.opt = {'output_options': {}}
        exporter.density_prefixes = set()
        exporter.model = None
        exporter.get_model_parameter = lambda model: {}
        exporter.prefix_info = {(pdgs, pid): ['ML5_%d_' % pid, '', 16, 4]
                                for pdgs, pid in processes}
        exporter.write_f2py_splitter()
        text = (Path(tmp.name) / 'SubProcesses/all_matrix.f').read_text()
        text = re.sub(r'\n     \$ *', '', text)
        return re.findall(r'PROCID\.(L[ET])\.0\.OR\.PROCID\.EQ\.(\d+)\)\) *THEN[^\n]*\n'
                          r' *CALL (ML5_\d+_)GET_ME', text)

    def test_id_zero(self):
        """procid=0 stands for any process, but for a process with the id 0"""
        uux, ddx, uuxg = (-11, 11, 2, -2), (-11, 11, 1, -1), (-11, 11, 2, -2, 21)
        self.assertEqual(self.dispatch((uux, 1), (uux, 0), (ddx, 3), (uuxg, 2)),
                         [('LT', '1', 'ML5_1_'), ('LE', '0', 'ML5_0_'),
                          ('LE', '3', 'ML5_3_'), ('LE', '2', 'ML5_2_')])
        self.assertEqual(self.dispatch((uux, 1), (uux, 4)),
                         [('LE', '1', 'ML5_1_'), ('LE', '4', 'ML5_4_')])

    def test_no_wrapper(self):
        """all_matrix2py calls the wrapper of each of its processes: it
        leaves out those without one (bound states, not optimized output)"""
        for name, expected in (('LoopProcessOptimizedExporterFortranSA', True),
                               ('LoopProcessExporterFortranSA', False)):
            exporter = object.__new__(getattr(loop_exporters, name))
            self.assertEqual(exporter.has_f2py_wrapper(self.MatrixElement(0)), expected)
            self.assertFalse(exporter.has_f2py_wrapper(self.MatrixElement(0, nonia=1)))


if __name__ == '__main__':
    unittest.main()
