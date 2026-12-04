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
"""FKS generation for processes with bound states (madgraph/fks/fks_onia.py,
arXiv:2402.19221): category checks, constituent pairs, soft partners and the
translation to physical numbering."""

import math
import os
import re
import unittest

import madgraph.fks.fks_onia as fks_onia
import madgraph.interface.master_interface as MGCmd
import madgraph.various.misc as misc

pjoin = os.path.join


def _sm_onia_available():
    import madgraph
    return os.path.isdir(pjoin(madgraph.MG5DIR, 'models', 'sm_onia'))


@unittest.skipUnless(_sm_onia_available(), 'model sm_onia not installed')
class TestFKSOniaGeneration(unittest.TestCase):
    """Generation of NLO processes with bound states (no output)."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set automatic_html_opening False --no_save')
        cls.cmd.exec_cmd('import model sm_onia-c_mass')

    def generate(self, line):
        self.cmd.exec_cmd('generate %s' % line)
        return self.cmd._fks_multi_proc['born_processes']

    def assertRefused(self, line, text):
        with self.assertRaises(Exception) as ctx:
            self.cmd.exec_cmd('generate %s' % line)
        self.assertIn(text, str(ctx.exception))

    def test_refusals(self):
        """Outside the category of arXiv:2402.19221: clear messages."""
        self.assertRefused('g g > Jpsi(1|3S18) g [QED]', 'QCD corrections only')

    def test_two_pwaves_onia_as_sisters(self):
        """Several P-wave quarkonia are supported (JHEP_2Pwave). When the
        onia are the only coloured particles (e+ e- > two P waves), the
        gluon of the real is emitted by the onia, which are its FKS sisters
        (soft only): one sector per onium, j = its first constituent."""
        born, = self.generate('e+ e- > Jpsi(1|3P08) chic2(1|3P21) / z h QED=2 QCD=2 [real=QCD]')
        self.assertEqual(len(born.real_amps), 1)
        real = born.real_amps[0]
        self.assertEqual([l['id'] for l in real.process['legs']], [-11, 11, 4, -4, 4, -4, 21])
        self.assertEqual(sorted((i['i'], i['j']) for i in real.fks_infos), [(7, 3), (7, 5)])
        self.assertEqual(sorted(real.fks_j_from_i[7]), [3, 5])
        infos, j_from_i, _, _, _ = fks_onia.to_physical_fks(
            real.process['legs'], real.process['model'], real.fks_infos, real.fks_j_from_i,
            real.colors, real.particle_tags, real.charges)
        self.assertEqual(sorted((i['i'], i['j']) for i in infos), [(5, 3), (5, 4)])
        self.assertEqual(j_from_i[5], [3, 4])
        # next to elementary coloured partons too, each P wave is the sister
        # of the gluon it emits (its soft cone is mapped about it)
        born, = self.generate('u u~ > chic0(1|3P01) chic2(1|3P21) QED=0 [real=QCD]')
        self.check_reals(born)
        real = [r for r in born.real_amps if r.process['legs'][-1]['id'] == 21][0]
        self.assertEqual([l['id'] for l in real.process['legs']], [2, -2, 4, -4, 4, -4, 21])
        self.assertEqual(sorted((i['i'], i['j']) for i in real.fks_infos), [(7, 1), (7, 2), (7, 3), (7, 5)])

    def test_dipole_matrices(self):
        """The dipole-dipole colour matrices of two P-wave octets (all
        kinds [81], [88] on both sides): exchanging the two onia conjugates
        and transposes the cross matrices and leaves the parallel ones
        unchanged; HKW's 3P[8] + 3P[1] has the [81][18] cross term only (the
        [88] daughter with the singlet spectator is colour forbidden), with
        the daughters 3S1[1] + 3P[1] and 3P[8] + 3S1[8] of JHEP_2Pwave, and no
        parallel term (colour-forbidden Born)."""
        for line in ('e+ e- > Jpsi(1|3P28) psi(2|3P08) / z h QED=2 QCD=2',
                     'e+ e- > Jpsi(1|3P08) chic2(1|3P21) / z h QED=2 QCD=2'):
            born, = self.generate(line + ' [real=QCD]')
            amp = born.born_amp
            model = amp['process']['model']
            p1, p2 = fks_onia.pwave_quarkonia(amp['process']['legs'], model)
            tm1 = fks_onia.transition_matrices(amp, model, pleg=p1)
            tm2 = fks_onia.transition_matrices(amp, model, pleg=p2)
            dm = fks_onia.dipole_matrices(amp, model, p1, p2, tm1, tm2)
            rev = fks_onia.dipole_matrices(amp, model, p2, p1, tm2, tm1)
            self.assertTrue(dm['cross'])
            for (a1, a2, k1, k2), mat in dm['cross'].items():
                other = rev['cross'][(a2, a1, k2, k1)]
                self.assertEqual(sorted(other), sorted((b, g) for (g, b) in mat))
                for (g, b), (re, im) in mat.items():
                    self.assertEqual(other[(b, g)], (re, -im))
            self.assertEqual(set(dm['parallel']),
                             set((a1, a2, k1, k2) for (a2, a1, k2, k1) in rev['parallel']))
            for (a1, a2, k1, k2), mat in dm['parallel'].items():
                self.assertEqual(rev['parallel'][(a2, a1, k2, k1)], mat)
            if 'chic2' in line:
                labels = [(tm1['aux'][a1]['label'], tm2['aux'][a2]['label'])
                          for (a1, a2, _, _) in dm['cross']]
                self.assertEqual(sorted(set(labels)), [('81', '18')])
                self.assertFalse(dm['parallel'])
            else:
                self.assertTrue(dm['parallel'])

    def test_identical_onia_partition(self):
        """Two identical P-wave onia as the only coloured particles: one
        sector survives (the other is equivalent), and both onia stay in the
        partition of fks_Sij, so that the kept sector times its orbit
        factor FKS_FAC_J_D = 2 counts the real once; with elementary
        coloured partons the onia own no sector and are left out."""
        born, = self.generate('e+ e- > Jpsi(1|3P08) Jpsi(1|3P08) / z h QED=2 QCD=2 [real=QCD]')
        real, = born.real_amps
        infos, _, _, _, _ = fks_onia.to_physical_fks(
            real.process['legs'], real.process['model'], real.fks_infos, real.fks_j_from_i,
            real.colors, real.particle_tags, real.charges)
        self.assertEqual(len(infos), 1)
        is_onium = [False, False, True, True, False]
        self.assertEqual(fks_onia.partition_nosector(is_onium, infos), [False] * 5)
        self.assertEqual(fks_onia.partition_nosector(is_onium, [{'j': 1}, {'j': 2}]),
                         is_onium)

    def test_partition_decided_per_real(self):
        """Whether the onia of a real are in the partition of fks_Sij is
        decided over all Borns of the real: u g > Jpsi u g owns the sector
        (gluon, onium) under u g > Jpsi u, and its sector (quark, quark) under
        g g > Jpsi g must count the onium in its S function too, or the S
        functions of the real do not sum to one (it shifted sigma of
        p p > Jpsi[3S1(8)] j by ~5%). A real without a final-state gluon
        (u u~ > Jpsi u u~) owns none, under every Born."""
        self.cmd.exec_cmd('define pp = g u u~')
        borns = self.generate('pp pp > Jpsi(1|3S18) pp [real=QCD]')
        copies = {}
        for born in borns:
            for real in born.real_amps:
                key = fks_onia.real_partition_key(real.process['legs'])
                copies.setdefault(key, []).append(real)
        for key, reals in copies.items():
            owns = any(fks_onia.onium_owns_sector(r.process['legs'], r.fks_infos) for r in reals)
            self.assertEqual([r.onia_partition for r in reals], [owns] * len(reals), key)
        gg, = [b for b in borns if [l['id'] for l in b.born_amp['process']['legs']] == [21, 21, 4, -4, 21]]
        ug = [r for r in gg.real_amps if fks_onia.real_partition_key(r.process['legs'])[0] == (2, 21)
              and r.process['legs'][-1]['id'] == 21]
        self.assertTrue(ug)
        for real in ug:
            legs = real.process['legs']
            self.assertFalse(fks_onia.onium_owns_sector(legs, real.fks_infos))
            self.assertTrue(real.onia_partition)
            infos = fks_onia.to_physical_fks(legs, real.process['model'], real.fks_infos, real.fks_j_from_i,
                                             real.colors, real.particle_tags, real.charges)[0]
            row = [bool(fks_onia.onium_of(l)) for l in fks_onia.physical_legs(legs)]
            self.assertEqual(fks_onia.partition_nosector(row, infos), row)   # the old, per-Born rule
            self.assertEqual(fks_onia.partition_nosector(row, infos, real.onia_partition), [False] * len(row))
        quarks = [r for key, reals in copies.items() if key[0] == (2, -2) and 21 not in key[1] for r in reals]
        self.assertTrue(quarks)
        self.assertFalse(any(r.onia_partition for r in quarks))

    def test_leg_identity_keeps_fock_state(self):
        """Constituents of different onia are not interchangeable FKS legs;
        those of identical onia are (the position 'index' is ignored)."""
        import madgraph.fks.fks_common as fks_common
        born, = self.generate('e+ e- > Jpsi(1|3P08) chic2(1|3P21) / z h QED=2 QCD=2 [real=QCD]')
        legs = born.real_amps[0].process['legs']
        ident = fks_common.external_leg_identity
        self.assertNotEqual(ident(legs[2]), ident(legs[4]))
        born, = self.generate('e+ e- > Jpsi(1|3P08) Jpsi(1|3P08) / z h QED=2 QCD=2 [real=QCD]')
        legs = born.real_amps[0].process['legs']
        self.assertEqual(ident(legs[2]), ident(legs[4]))

    def test_onia_data_by_slot(self):
        """onia.inc numbers the onia by their 'index' (ONIA, PAIRS), which
        the FKS sort need not keep in the order of the legs: B_c- comes
        before B_c+ here. The quantum numbers of every onium must sit in its
        own slot (slot 1 = B_c+, the P wave)."""
        import madgraph.core.helas_objects as helas_objects
        import madgraph.iolibs.export_v4 as export_v4
        born, = self.generate('e+ e- > Bc+(1|1P18) Bc-(1|1S08) / z h QED=2 QCD=2 [real=QCD]')
        amp = born.born_amp
        self.assertEqual([l['onium']['index'] for l in amp['process']['legs'] if l['onium']],
                         [1, 1, 0, 0])
        me = helas_objects.HelasMatrixElement(amp, gen_color=False)

        class Lines(list):
            def writelines(self, lines):
                self.extend(lines.split('\n') if isinstance(lines, str) else lines)
        lines = Lines()
        export_v4.ProcessExporterFortran.write_onia_file(None, lines, me)
        data = dict((m.group(1), m.group(2)) for m in
                    (re.match(r'DATA \((\w+)\(i\),i=1,\d+\)/([^/]*)/', l) for l in lines) if m)
        self.assertEqual(data['ONIA'], '4,3')
        self.assertEqual(data['PAIRS'], '0,0,2,-2,1,-1')
        self.assertEqual(data['L_ONIA'], '1,0')
        self.assertEqual(data['J_ONIA'], '1,0')
        self.assertEqual(data['C_ONIA'], '8,8')

    def test_massless_constituents_refused(self):
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model sm_onia')            # massless charm
        with self.assertRaises(Exception) as ctx:
            cmd.exec_cmd('generate g g > chic0(1|3P01) g [real=QCD]')
        self.assertIn('massive constituents', str(ctx.exception))

    def check_reals(self, born):
        """Constituents adjacent, never FKS parton i, j only as the first
        constituent of a soft-partner onium (its own soft-only sector), and
        only the onium (its first constituent) as a soft partner."""
        model = born.born_amp['process']['model']
        for real in born.real_amps:
            legs = real.process['legs']
            pairs = fks_onia.onium_pairs(legs)          # raises if not adjacent
            constituents = set(n + 1 for pair in pairs for n in pair)
            seconds = set(b + 1 for _, b in pairs)
            for info in real.fks_infos:
                self.assertNotIn(info['i'], constituents)
                self.assertNotIn(info['j'], seconds)
                if info['j'] in constituents:
                    self.assertTrue(fks_onia.onium_is_soft_partner(legs[info['j'] - 1], model))
                    self.assertEqual(legs[info['i'] - 1]['id'], 21)
            for i, js in real.fks_j_from_i.items():
                self.assertFalse(seconds & set(js))
                self.assertFalse(i in constituents and js)
                for a, b in pairs:
                    first = legs[a]
                    if a + 1 in js:
                        self.assertTrue(fks_onia.onium_is_soft_partner(first, model))

    def test_octet_s_wave_soft_partner(self):
        born, = self.generate('g g > Jpsi(1|3S18) g [real=QCD]')
        self.check_reals(born)
        gluon = [r for r in born.real_amps
                 if [l['id'] for l in r.process['legs']] == [21, 21, 4, -4, 21, 21]][0]
        # the octet onium (first constituent, leg 3) is a soft partner of both gluons
        self.assertIn(3, gluon.fks_j_from_i[5])
        self.assertIn(3, gluon.fks_j_from_i[6])
        self.assertNotIn(4, gluon.fks_j_from_i[5])

    def test_two_onia_and_massive_partners(self):
        born, = self.generate('g g > Jpsi(1|3S11) Jpsi(1|3S18) [real=QCD]')
        self.check_reals(born)
        real = [r for r in born.real_amps if r.process['legs'][-1]['id'] == 21][0]
        # the singlet S wave (3, 4) is not a partner, the octet (5, 6) is
        self.assertEqual(sorted(real.fks_j_from_i[7]), [1, 2, 5])
        born, = self.generate('b g > chic0(1|3P01) b [real=QCD]')
        self.check_reals(born)
        real = [r for r in born.real_amps if [l['id'] for l in r.process['legs']]
                == [5, 21, 5, 4, -4, 21]][0]
        self.assertEqual(sorted(real.fks_j_from_i[6]), [1, 2, 3, 4])
        # the P wave (first constituent 4) owns a sector next to the b quarks
        self.assertEqual(sorted((i['i'], i['j']) for i in real.fks_infos),
                         [(6, 1), (6, 2), (6, 3), (6, 4)])

    def test_zero_born_p_wave_kept(self):
        """q q~ > chi_cJ vanishes at LO, but its real emission is soft singular
        (P[1] -> 3S1[8]) and is kept with the onium as a soft partner."""
        born, = self.generate('u u~ > chic0(1|3P01) [real=QCD]')
        self.check_reals(born)
        real = [r for r in born.real_amps if r.process['legs'][-1]['id'] == 21][0]
        self.assertEqual(sorted(real.fks_j_from_i[5]), [1, 2, 3])

    def test_virtual_source(self):
        """[QCD] with bound states: the tree model keeps the built-in or user
        virtual (onia_virtual); a loop model gives MadLoop's (virt_process with
        the constituent legs and their 'onium'), for S waves and for up to two
        P waves, whose dual HELAS library the FKS output links under its own
        names (fks_onia.madloop_virtual, fks_onia_loopdual)."""
        born = self.generate('g g > etac(1|1S01) [QCD]')[0]
        self.assertTrue(born.onia_virtual)
        self.assertIsNone(born.virt_process)
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model loop_sm_onia-c_mass')
        for line, madloop in [('g g > etac(1|1S01) [QCD]', True),
                              ('u u~ > tata(1|3S1) [QCD]', True),
                              ('g g > chic2(1|3P21) [QCD]', True)]:
            cmd.exec_cmd('generate %s' % line)
            born = cmd._fks_multi_proc['born_processes'][0]
            self.assertEqual(not getattr(born, 'onia_virtual', False), madloop, line)
            if madloop:
                legs = born.virt_process.get('legs')
                self.assertEqual([bool(l.get('onium')) for l in legs],
                                 [bool(l.get('onium')) for l in born.born_amp['process']['legs']])
                self.assertTrue(born.virt_amp.get('loop_diagrams'), line)
            else:
                self.assertIsNone(born.virt_amp)
        ok, why = fks_onia.madloop_virtual(self.cmd._fks_multi_proc['born_processes'][0]
                                           .born_amp['process'])
        self.assertFalse(ok)
        self.assertIn('no QCD loops', why)

    def test_loopdual_renaming(self):
        """The dual HELAS library of MadLoop's P-wave virtuals in an FKS output
        (fks_onia_loopdual): its external procedures and modules are prefixed
        in the library and in the V* sources, not the module procedures, nor
        names that only contain one; a shared (linked) file is copied only if
        it changes; long fixed-form lines are continued."""
        import shutil
        import tempfile
        import madgraph.fks.fks_onia_loopdual as dual
        tmp = tempfile.mkdtemp()
        try:
            lib = os.path.join(tmp, 'lib')
            vdir = os.path.join(tmp, 'V0')
            os.mkdir(lib)
            os.mkdir(vdir)
            with open(os.path.join(lib, 'aloha_functions.f'), 'w') as f:
                f.write("      module ALOHA_OBJECT\n      use dual_variables\n"
                        "      contains\n      function inner(x)\n      end function inner\n"
                        "      end module ALOHA_OBJECT\n"
                        "      subroutine vxxxxx(p,w)\n      end\n"
                        "      double complex function mp_ffv1_0(a)\n      end\n")
            with open(os.path.join(lib, 'dual_variables.f'), 'w') as f:
                f.write("      module dual_variables\n      end module dual_variables\n")
            with open(os.path.join(lib, 'FFV1_0.f'), 'w') as f:
                f.write("      SUBROUTINE FFV1_0(F1,V3,COUP,VERTEX)\n      USE ALOHA_OBJECT\n"
                        "      CALL VXXXXX(P,W)\n      END\n")
            with open(os.path.join(lib, 'aloha_file.inc'), 'w') as f:
                f.write('ALOHARoutine = FFV1_0.o\n')
            with open(os.path.join(lib, 'makefile'), 'w') as f:
                f.write('LIBRARY = libdhelas.$(libext)\n')
            names = dual.defined_names(lib)
            self.assertEqual(names, set(['aloha_object', 'dual_variables', 'vxxxxx',
                                         'mp_ffv1_0', 'ffv1_0']))
            self.assertEqual(dual.rename_library(lib, 1), names)
            with open(os.path.join(lib, 'FFV1_0.f')) as f:
                text = f.read()
            self.assertIn('SUBROUTINE LD1_FFV1_0(', text)
            self.assertIn('USE LD1_ALOHA_OBJECT', text)
            self.assertIn('CALL LD1_VXXXXX(P,W)', text)
            with open(os.path.join(lib, 'aloha_functions.f')) as f:
                text = f.read()
            self.assertIn('function inner(x)', text)
            self.assertIn('use LD1_dual_variables', text)
            with open(os.path.join(lib, 'aloha_file.inc')) as f:
                self.assertEqual(f.read(), 'ALOHARoutine = FFV1_0.o\n')
            with open(os.path.join(lib, 'makefile')) as f:
                self.assertIn('libdhelas_ld1.', f.read())
            shared = os.path.join(tmp, 'shared.f')
            with open(shared, 'w') as f:
                f.write("      CALL MP_FFV1_0(A)\n")
            untouched = os.path.join(tmp, 'untouched.f')
            with open(untouched, 'w') as f:
                f.write("      CALL MY_FFV1_0X(A)\n")
            os.symlink(shared, os.path.join(vdir, 'shared.f'))
            os.symlink(untouched, os.path.join(vdir, 'untouched.f'))
            long_call = '      CALL FFV1_0(' + ', '.join(['W(1,%d)' % i for i in range(20)]) + ')\n'
            with open(os.path.join(vdir, 'loop.f'), 'w') as f:
                f.write(long_call + "C     FFV1_0 in a comment\n")
            changed = dual.rename_directory(vdir, names, dual.prefix(1))
            self.assertEqual(sorted(changed), ['loop.f', 'shared.f'])
            self.assertFalse(os.path.islink(os.path.join(vdir, 'shared.f')))
            self.assertTrue(os.path.islink(os.path.join(vdir, 'untouched.f')))
            with open(shared) as f:
                self.assertEqual(f.read(), "      CALL MP_FFV1_0(A)\n")
            with open(os.path.join(vdir, 'shared.f')) as f:
                self.assertEqual(f.read(), "      CALL LD1_MP_FFV1_0(A)\n")
            with open(os.path.join(vdir, 'loop.f')) as f:
                lines = f.read().splitlines()
            self.assertTrue(all(len(l) <= dual.MAX_COLUMNS for l in lines))
            self.assertTrue(lines[0].startswith('      CALL LD1_FFV1_0('))
            self.assertTrue(lines[1].startswith('     $ '))
            dual.write_marker(vdir, 2)
            self.assertEqual(dual.marked_vdirs(tmp), {})
            pdir = os.path.join(tmp, 'P0_x')
            os.mkdir(pdir)
            shutil.move(vdir, os.path.join(pdir, 'V0_x'))
            self.assertEqual(dual.marked_vdirs(tmp), {os.path.join(pdir, 'V0_x'): 2})
        finally:
            shutil.rmtree(tmp)

    def test_vanishing_born(self):
        """Borns that vanish identically by colour or C parity, or as a
        vanishing 2 -> 1 Born (Landau-Yang: g g > 3S1[8]; colour: q q~ >
        chi_c0[1]) (fks_onia.born_vanishes): their virtual is zero, and the FKS
        output does not use MadLoop for them (export_fks.generate_directories_fks)."""
        import madgraph.fks.fks_helas_objects as fks_helas
        self.cmd.exec_cmd('define p = g u d s u~ d~ s~')
        self.cmd.exec_cmd('define j = g u d s u~ d~ s~')
        for line, nonzero in [('p p > Jpsi(1|3S11) j [real=QCD]', ['gg']),
                              ('p p > etac(1|1S01) [real=QCD]', ['gg']),
                              ('p p > Jpsi(1|3S18) [real=QCD]', ['uux', 'uxu']),
                              ('p p > chic0(1|3P01) [real=QCD]', ['gg'])]:
            self.cmd.exec_cmd('generate %s' % line)
            mp = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
            for me in mp['matrix_elements']:
                name = me.born_me.get('processes')[0].shell_string()
                self.assertEqual(fks_onia.born_vanishes(me.born_me),
                                 not any(name.startswith('0_%s_' % n) for n in nonzero), name)
        self.cmd.exec_cmd('define p = g u c d s u~ c~ d~ s~')
        self.cmd.exec_cmd('define j = p')

    def test_builtin_virtuals(self):
        """[QCD] with bound states: which 2 -> 1 Borns get a built-in virtual
        (BinothLHA_onia.f: Petrelli et al., and g g -> 1P1[8] recomputed),
        which vanish, and which need the user hook (fks_onia.builtin_virtual)."""
        model = self.cmd._curr_model
        cases = {'g g > etac(1|1S01) [QCD]': (1, fks_onia.PETRELLI_GG[((0, 0, 0), 1)]),
                 'g g > chic2(1|3P21) [QCD]': (1, fks_onia.PETRELLI_GG[((1, 1, 2), 1)]),
                 'g g > Jpsi(1|3P08) [QCD]': (2, fks_onia.RECOMPUTED_GG[((1, 1, 0), 8)]),
                 'g g > Jpsi(1|3P28) [QCD]': (2, fks_onia.RECOMPUTED_GG[((1, 1, 2), 8)]),
                 'g g > Jpsi(1|1S08) [QCD]': (2, fks_onia.PETRELLI_GG[((0, 0, 0), 8)]),
                 'u u~ > Jpsi(1|3S18) [QCD]': (3, fks_onia.PETRELLI_QQ_3S18),
                 'u u~ > tata(1|3S1) [QCD]': (4, 0.),
                 'u u~ > chic0(1|3P01) [QCD]': (5, 0.),
                 'g g > hc(1|1P11) [QCD]': (5, 0.),
                 'g g > etac(1|1P18) [QCD]': (6, fks_onia.ONIA_GG_1P18),
                 'g g > etac(1|1S01) g [QCD]': (0, 0.)}
        for line, (case, bconst) in cases.items():
            borns = self.generate(line)
            for born in borns:
                self.assertTrue(getattr(born, 'onia_virtual', False), line)
                info = fks_onia.builtin_virtual(born.born_amp['process']['legs'], model)
                self.assertEqual(info['case'], case, line)
                self.assertAlmostEqual(info['bconst'], bconst, places=12)
        # eq. (125) of hep-ph/9707223 for 1S0[1], C_F (-5 + pi^2/4) + C_A (1 + 5 pi^2/12)
        self.assertAlmostEqual(fks_onia.PETRELLI_GG[((0, 0, 0), 1)], 11.96020697, places=7)
        # g g -> 3P0[8], 3P2[8], recomputed (not Petrelli's eqs. 130-131):
        # (87 pi^2 - 80)/72 and -31/12 + 5 pi^2/4 + 4 log 2 for N_c = 3
        self.assertAlmostEqual(fks_onia.RECOMPUTED_GG[((1, 1, 0), 8)], (87 * math.pi ** 2 - 80) / 72, places=12)
        self.assertAlmostEqual(fks_onia.RECOMPUTED_GG[((1, 1, 2), 8)],
                               -31. / 12 + 5 * math.pi ** 2 / 4 + 4 * math.log(2), places=12)
        self.assertFalse(set(fks_onia.RECOMPUTED_GG) & set(fks_onia.PETRELLI_GG))
        # g g -> 1P1[8], recomputed: (7 pi^2 - 22 - 14 log 2)/6 for N_c = 3
        self.assertAlmostEqual(fks_onia.ONIA_GG_1P18, 6.2305283799644, places=12)
        # [real=QCD] keeps the user hook
        for born in self.generate('g g > etac(1|1S01) [real=QCD]'):
            self.assertFalse(getattr(born, 'onia_virtual', False))

    def test_vanishing_2to1(self):
        """2 -> 1 Borns and auxiliary S-wave Borns that vanish by symmetry
        (Landau-Yang, C and P parity, helicity, colour) are flagged, so that
        their generated kernels return zero instead of rounding noise."""
        model = self.cmd._curr_model
        cases = {'g g > Jpsi(1|3S18) [QCD]': True, 'g g > chic1(1|3P11) [QCD]': True,
                 'g g > hc(1|1P11) [QCD]': True, 'g g > Jpsi(1|3P18) [QCD]': True,
                 'u u~ > Jpsi(1|3P08) [QCD]': True, 'u u~ > etac(1|1P18) [QCD]': True,
                 'u u~ > etac(1|1S08) [QCD]': True,
                 'g g > etac(1|1S01) [QCD]': False, 'g g > chic0(1|3P01) [QCD]': False,
                 'g g > etac(1|1P18) [QCD]': False, 'u u~ > Jpsi(1|3S18) [QCD]': False,
                 'u u~ > tata(1|3S1) [QCD]': False, 'g g > etac(1|1S01) g [real=QCD]': False}
        for line, zero in cases.items():
            for born in self.generate(line):
                legs = born.born_amp['process']['legs']
                self.assertEqual(fks_onia.vanishing_2to1(legs, model), zero, line)
        # auxiliary S-wave Borns: g g -> 3S1[8] vanishes, g g -> 1S0[8] does not
        for born in self.generate('g g > chic0(1|3P01) [QCD]'):
            legs = born.born_amp['process']['legs']
            self.assertTrue(fks_onia.vanishing_2to1(legs, model, dict(L=0, S=1, J=1, C=8)))
        for born in self.generate('g g > hc(1|1P11) [QCD]'):
            legs = born.born_amp['process']['legs']
            self.assertFalse(fks_onia.vanishing_2to1(legs, model, dict(L=0, S=0, J=0, C=8)))

    def test_flush_routines(self):
        """Born-type onium kernels test each helicity amplitude against
        rounding noise (export_fks.get_onia_flush): the routine <k>M2 forms
        the colour-summed square from the colour flows <k>JF of the kernel's
        colour basis and its colour matrix, and the kernel sets amplitudes
        below ONIA_FLUSH_REL of their bound to zero; real kernels have no
        such test."""
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        exporter = export_fks.ProcessExporterFortranFKS()
        for line, ncolor in (('g g > Jpsi(1|3S18) [real=QCD]', 2),
                             ('u u~ > Jpsi(1|3S18) [real=QCD]', 1)):
            self.generate(line)
            multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
            for me in multi.get('matrix_elements'):
                born_me = me.born_me
                decl, test, init, acc, routines = exporter.get_onia_flush(
                    born_me, 'KN', born_me['color_basis'], None)
                self.assertIn('COMMON/KNRL/ONIA_RLAST', decl)
                self.assertIn('CALL KNM2(AMP_OUT,ONIA_ABSAMP,ONIA_M2,ONIA_SCALE)', test)
                self.assertIn('AMP_OUT(:) = (0D0,0D0)', test)
                self.assertIn('ONIA_ABSAMP(:) = 0D0', init)
                self.assertIn('ABS(AMP(:))*ABS(PROJ)', acc)
                self.assertIn('SUBROUTINE KNM2(AMP,ABSAMP,M2,SCALE)', routines)
                self.assertIn('SUBROUTINE KNJF(AMP,JAMP)', routines)
                self.assertIn('NCOLOR=%d)' % ncolor, routines, line)
                self.assertIn('CF(1,1) = ', routines)
                self.assertIn('PARAMETER (ONIA_FLUSH_REL=1.0D-28)', decl)
                decl, test, init = exporter.get_onia_flush(
                    born_me, 'KN', born_me['color_basis'], None, pwave=True)[:3]
                self.assertIn('PARAMETER (ONIA_FLUSH_REL=1.0D-24)', decl)
                # P-wave kernels: below the bound of a stencil residual the
                # stencil is evaluated again with the step 2h (label 7100 of
                # onia_amp_kernel_fks_pwave.inc); rounding noise below the floor
                self.assertIn('PARAMETER (ONIA_FLUSH_FLOOR=1.0D-30)', decl)
                self.assertIn('PARAMETER (ONIA_STENCIL_STAB=1.0D-02)', decl)
                self.assertIn('ONIA_PASS = 1', init)
                for piece in ('H(:) = 2D0*H(:)', 'GOTO 7100', 'AMP_OUT(:) = ONIA_AMP_1(:)',
                              'AMP_OUT(:) = (0D0,0D0)'):
                    self.assertIn(piece, test)
        # above rounding (<= 1.5e-32 measured, the P-wave stencil <= 1e-28) and
        # far below 1e-18, which zeroed the J/psi + jet Born near the beam
        # (M2/SCALE = 4.5e-3 theta**4 there)
        self.assertTrue(1e-30 <= exporter.ONIA_FLUSH_REL <= 1e-26)
        self.assertTrue(exporter.ONIA_FLUSH_REL < exporter.ONIA_FLUSH_REL_PWAVE <= 1e-22)

    def test_missing_singular_borns(self):
        """A real whose soft or collinear region has no generated Born is
        reported (MadFKS would not subtract it): with gluons only in the
        initial state, d g > chic0 d g needs d g > chic0 d (soft gluon) and
        d d~ > chic0 g (final d || initial g). With every massless flavour
        in p and j, and for a coupling of another order (e+ e- > a in a QCD
        calculation), nothing is reported."""
        self.generate('g g > chic0(1|3P01) g [real=QCD]')
        found = self.cmd._fks_multi_proc.warn_missing_singular_borns()
        self.assertIn(('d g > chic0(1|3P01) d g', 'd g > chic0(1|3P01) d'), found)
        self.assertIn(('d g > chic0(1|3P01) d g', 'd d~ > chic0(1|3P01) g'), found)
        for real, born in found:
            self.assertNotEqual(born.split('>')[0].split(), ['g', 'g'])
        self.generate('u u~ > z g [real=QCD]')
        self.assertIn(('u g > z u g', 'u g > z u'),
                      self.cmd._fks_multi_proc.warn_missing_singular_borns())
        self.generate('u u~ > e+ e- [real=QCD]')
        self.assertEqual(self.cmd._fks_multi_proc.warn_missing_singular_borns(), [])
        self.cmd.exec_cmd('define p = g u d s u~ d~ s~')
        self.cmd.exec_cmd('define j = g u d s u~ d~ s~')
        self.generate('p p > chic0(1|3P01) j [real=QCD]')
        self.assertEqual(self.cmd._fks_multi_proc.warn_missing_singular_borns(), [])

    def test_c_parity_zeros(self):
        """Diagrams whose onium projection vanishes by C parity or colour are
        left out of the JAMPs (HelasMatrixElement.get_onia_c_forbidden_
        amplitudes): all of q g > J/psi[1] q (two gluons make a C-even
        singlet), none of q q~ > 3S1[8], the two-gluon and s-channel diagrams
        of g g > J/psi[1] g but not its six three-gluon orderings, the own-line
        diagrams of g g > J/psi J/psi but not the crossed ones, the photon but
        not the Z diagrams of u u~ > (tau tau)[1S0] g; for an auxiliary S wave
        (states=) the rule of that state."""
        import madgraph.core.helas_objects as helas_objects
        cases = [('u g > Jpsi(1|3S11) u', 5, 5), ('u u~ > hc(1|1P11) g', 5, 5),
                 ('g g > hc(1|1P11)', 3, 3), ('u u~ > Jpsi(1|3S18)', 1, 0),
                 ('u u~ > etac(1|1S08)', 1, 1), ('g g > Jpsi(1|3S11) g', 18, 12),
                 ('g g > Jpsi(1|3S11) Jpsi(1|3S11)', 76, 38),
                 ('u u~ > tata(1|1S0) g', 4, 2), ('u u~ > tata(1|3S1)', 2, 0)]
        for process, namp, ndrop in cases:
            self.cmd.exec_cmd('generate %s' % process)
            me = helas_objects.HelasMatrixElement(self.cmd._curr_amps[0], gen_color=True)
            self.assertEqual(sum(len(d['amplitudes']) for d in me['diagrams']), namp, process)
            self.assertEqual(len(me.get_onia_c_forbidden_amplitudes()), ndrop, process)
        # u u~ > 1P1[1] g vanishes; as a 1S0[8] state (the auxiliary S wave of
        # its soft current) its single-gluon diagrams survive
        self.cmd.exec_cmd('generate u u~ > hc(1|1P11) g')
        me = helas_objects.HelasMatrixElement(self.cmd._curr_amps[0], gen_color=True)
        self.assertEqual(len(me.get_onia_c_forbidden_amplitudes()), 5)
        aux = me.get_onia_c_forbidden_amplitudes({0: {'L': 0, 'S': 0, 'C': 8}})
        self.assertLess(len(aux), 5)

    def test_leptonium_no_partner(self):
        born, = self.generate('u u~ > tata(1|3S1) g [real=QCD]')
        self.check_reals(born)
        for real in born.real_amps:
            for js in real.fks_j_from_i.values():
                self.assertNotIn(3, js)

    def test_fock_label_keeps_nlo(self):
        """Every Fock state of a label is generated at NLO, not only the last."""
        borns = self.generate('g g > Jpsi [QCD]')
        names = set(l['onium']['name'] for b in borns for l in b.born_amp['process']['legs']
                    if l['onium'])
        self.assertGreater(len(names), 1)
        for b in borns:
            self.assertTrue(b.born_amp['process']['perturbation_couplings'])

    def test_physical_translation(self):
        born, = self.generate('g g > Jpsi(1|3S18) g [real=QCD]')
        real = [r for r in born.real_amps
                if [l['id'] for l in r.process['legs']] == [21, 21, 4, -4, 21, 21]][0]
        model = real.process['model']
        infos, jfromi, colors, tags, charges = fks_onia.to_physical_fks(
            real.process['legs'], model, real.fks_infos, real.fks_j_from_i,
            real.colors, real.particle_tags, real.charges)
        self.assertEqual(colors, [8, 8, 8, 8, 8])
        self.assertEqual(len(tags), 5)
        # the octet onium (physical leg 3) owns a soft-only sector
        self.assertEqual(sorted((i['i'], i['j']) for i in infos), [(5, 1), (5, 2), (5, 3), (5, 4)])
        self.assertEqual(sorted(jfromi[5]), [1, 2, 3, 4])
        self.assertEqual(fks_onia.physical_pdgs(real.process['legs']), [21, 21, 9940003, 21, 21])

    def test_colour_transitions_conserve_colour(self):
        """sum_K <P| T_K Q_eff |S'> = 0 over the coloured Born legs, the
        onium included (exact rationals), for P[1] -> S[8], P[8] -> S[1],
        S[8]; the onium's own charge gives T.D = 0."""
        for line, labels in [('u u~ > chic0(1|3P01) g', ['18']),
                             ('g g > chic0(1|3P01) g', ['18']),
                             ('g g > Jpsi(1|3P08) g', ['81', '88']),
                             ('u u~ > Jpsi(1|3P08) g', ['81', '88'])]:
            born, = self.generate(line + ' [real=QCD]')
            amp = born.born_amp
            tm = fks_onia.transition_matrices(amp, amp['process']['model'])
            self.assertEqual([a['label'] for a in tm['aux']], labels)
            for aux in tm['aux']:
                kinds = set(kind for (_, kind) in aux['matrices'])
                self.assertEqual(kinds, {'Delta'} if aux['label'] != '88' else {'D', 'T'})
                for kind in kinds:
                    total = {}
                    for (k, kd), mat in aux['matrices'].items():
                        if kd != kind:
                            continue
                        for key, (re, im) in mat.items():
                            t = total.get(key, (0, 0))
                            total[key] = (t[0] + re, t[1] + im)
                    self.assertTrue(any(aux['matrices'][(k, kd)] for (k, kd) in aux['matrices']
                                        if kd == kind), line)
                    self.assertFalse([v for v in total.values() if v != (0, 0)], (line, kind))
                if aux['label'] == '88':
                    self.assertFalse(aux['matrices'][(tm['onium'], 'D')])
                    self.assertTrue(aux['matrices'][(tm['onium'], 'T')])

    def test_decay_reals_and_channels(self):
        """The decay of a bound state at NLO: the reals of eta_c > g g are
        found over the physical legs (fks_base.find_reals), and the
        phase-space channels of a decay are s-channel trees over the final
        state with the decaying onium at their root (no t-channel between
        its two incoming constituents)."""
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        born, = self.generate('etac(1|1S01) > g g [real=QCD]')
        self.assertEqual(sorted(tuple(l['id'] for l in r.process['legs'])
                                for r in born.real_amps),
                         [(4, -4, 1, -1, 21), (4, -4, 2, -2, 21), (4, -4, 3, -3, 21),
                          (4, -4, 21, 21, 21)])
        self.generate('Jpsi(1|3S18) > u u~ [real=QCD]')
        multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
        fme = multi.get('matrix_elements')[0]
        model = fme.born_me.get('processes')[0].get('model')
        for info in fme.get_fks_info_list():
            rme = fme.real_processes[info['n_me'] - 1].matrix_element
            for diag in rme.get('diagrams'):
                s, t = export_fks.ProcessExporterFortranFKS.get_fks_s_and_t_channels(
                    rme, diag, 1, model)
                self.assertEqual(t, [])
                self.assertEqual(len(s), 2)
                self.assertEqual(s[-1]['legs'][-1]['id'], 9940003)
                self.assertEqual(sorted(l['number'] for v in s for l in v['legs'][:-1]
                                        if l['number'] > 0), [2, 3, 4])

    def test_incoming_octet_links(self):
        """A decaying colour octet: its octet index is carried by its
        antiquark (color_amp.OniumColorString, loop_onia.octet_leg), which
        labels the physical FKS leg, and the colour links conserve colour:
        T1.T2 = T1.T3 = -C_A/2, T2.T3 = 1/6 for 3S1[8] > u u~ (times the
        colour norm 4; the self-link is C_A/2 times the norm)."""
        import fractions
        import madgraph.core.helas_objects as helas_objects
        born, = self.generate('Jpsi(1|3S18) > u u~ [real=QCD]')
        amp = born.born_amp
        legs, model = amp['process']['legs'], amp['process']['model']
        self.assertEqual(fks_onia.octet_label(legs, legs[0], model), 2)
        self.assertEqual([(l['number'], l['color'])
                          for l in fks_onia.physical_fks_legs(legs, model)],
                         [(2, 8), (3, 3), (4, -3)])
        me = helas_objects.HelasMatrixElement(amp)

        class _Born(object):
            def get(self, key):
                return {'base_amplitude': amp, 'color_basis': me['color_basis']}[key]
        links = dict((tuple(l['link']), l['matrix'][(0, 0)][0])
                     for l in fks_onia.born_color_links(_Born()))
        F = fractions.Fraction
        self.assertEqual(links, {(1, 1): F(6), (1, 2): F(-6), (1, 3): F(-6),
                                 (2, 3): F(2, 3)})
        # a produced octet keeps its quark
        born, = self.generate('u u~ > Jpsi(1|3S18) [real=QCD]')
        legs = born.born_amp['process']['legs']
        self.assertEqual(fks_onia.octet_label(legs, legs[2], model), 3)

    def test_decay_pwave_soft_data(self):
        """The soft current of a decaying P wave: flagged incoming (born_onia.f
        then takes its incoming polarisation vectors and the sign of -P),
        with colour-conserving transition matrices for P[1] -> S[8] and
        P[8] -> S[1], S[8]."""
        import madgraph.core.helas_objects as helas_objects
        for line, labels in [('chic0(1|3P01) > g g', ['18']),
                             ('chic0(1|3P01) > u u~', ['18']),
                             ('Jpsi(1|3P08) > g g', ['81', '88'])]:
            born, = self.generate(line + ' [real=QCD]')
            me = helas_objects.HelasMatrixElement(born.born_amp)

            class _Born(object):
                def get(self, key):
                    return {'base_amplitude': born.born_amp,
                            'color_basis': me['color_basis']}[key]
            data = fks_onia.soft_current_data(_Born())
            pw, = data['pwaves']
            self.assertTrue(pw['incoming'])
            self.assertEqual(pw['onium'], 1)
            self.assertEqual([a['label'] for a in pw['aux']], labels)
            for aux in pw['aux']:
                for kind in set(kd for (_, kd) in aux['matrices']):
                    total = {}
                    for (k, kd), mat in aux['matrices'].items():
                        if kd != kind:
                            continue
                        for key, (re, im) in mat.items():
                            t = total.get(key, (0, 0))
                            total[key] = (t[0] + re, t[1] + im)
                    self.assertFalse([v for v in total.values() if v != (0, 0)],
                                     (line, kind))

    def test_decay_kernel_and_loop_frame(self):
        """The Born kernel of a decay reads its decay LDME from Block
        ldme_decay (code -pdg) without the 1/(2J+1) (the average is in
        IDEN), and MadLoop's virtual of a decay is taken in a boosted frame
        (ONIA_LOOP_FRAME), that of a production at the Born momenta."""
        import shutil
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        exporter = export_fks.ProcessExporterFortranFKS()
        tmp = tempfile.mkdtemp()
        try:
            for line, decay in (('etac(1|1S01) > g g [real=QCD]', True),
                                ('g g > etac(1|1S01) [real=QCD]', False)):
                self.generate(line)
                multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
                fme = multi.get('matrix_elements')[0]
                born_me = fme.born_me
                model = born_me.get('processes')[0].get('model')
                writer = helas_call_writers.FortranUFOHelasCallWriter(model)
                rdict = {'helas_calls': '\n'.join(writer.get_matrix_element_calls(born_me)),
                         'info_lines': '', 'process_lines': '',
                         'ngraphs': born_me.get_number_of_amplitudes(),
                         'nwavefuncs': born_me.get_number_of_wavefunctions()}
                kernel = exporter.get_onia_kernel(born_me, rdict, 'KN', fortran_model=writer)
                self.assertIn('IF (ONIA_IN(I).EQ.1) THEN\n            NPOL = 1D0', kernel)
                if decay:
                    self.assertIn('DATA LDME_PDG/-441,0/', kernel)
                    # a colour singlet: linked to Block ldme, 2J+1 = 1
                    self.assertIn('DATA LDME_LINK/1,0/', kernel)
                    self.assertIn('LDMED_441 = LDME_VAL(1)', kernel)
                    self.assertIn('SAVED = LDME*LDMED_441', kernel)
                else:
                    self.assertIn('DATA LDME_PDG/441,0/', kernel)
                    self.assertIn('DATA LDME_LINK/0,0/', kernel)
                    self.assertNotIn('LDMED_441', kernel)
                path = os.path.join(tmp, 'onia_legs.f')
                exporter.write_onia_legs_file(path, fme)
                with open(path) as fsock:
                    text = fsock.read()
                self.assertIn('SUBROUTINE ONIA_LOOP_FRAME(P,PL)', text)
                self.assertEqual('BETA(3) = 1.8D0/SQRT(14D0)' in text, decay)
        finally:
            shutil.rmtree(tmp)

    def test_decay_ldme_linked_to_production(self):
        """The decay LDME of a colour-singlet quarkonium without an entry in
        Block ldme_decay is <O^H>/(2J_H+1) of Block ldme, as at LO
        (onia_read.inc, onia_decay's card writes no ldme_decay entry for it);
        an entry overrides it; a colour octet needs its own entry. The FKS
        kernels read the card themselves (READCARD): the links of their
        codes, and READCARD compiled and run on such cards."""
        import shutil
        import subprocess
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        import madgraph.various.misc as misc
        exporter = export_fks.ProcessExporterFortranFKS()
        kernels = {}
        for line, pdgs, links in (('chic2(1|3P21) > g g [real=QCD]', '-445,0', '5,0'),
                                  ('etac(1|1S08) > g g [real=QCD]', '-9941001,0', '0,0'),
                                  ('etac(1|1S01) > g g [real=QCD]', '-441,0', '1,0')):
            self.generate(line)
            multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
            born_me = multi.get('matrix_elements')[0].born_me
            model = born_me.get('processes')[0].get('model')
            writer = helas_call_writers.FortranUFOHelasCallWriter(model)
            rdict = {'helas_calls': '\n'.join(writer.get_matrix_element_calls(born_me)),
                     'info_lines': '', 'process_lines': '',
                     'ngraphs': born_me.get_number_of_amplitudes(),
                     'nwavefuncs': born_me.get_number_of_wavefunctions()}
            kernel = exporter.get_onia_kernel(born_me, rdict, 'KN', fortran_model=writer)
            self.assertIn('DATA LDME_PDG/%s/' % pdgs, kernel, line)
            self.assertIn('DATA LDME_LINK/%s/' % links, kernel, line)
            kernels[line] = kernel
        # READCARD of the S-wave kernel (the P-wave one is the same code)
        kernel = kernels['etac(1|1S01) > g g [real=QCD]']
        start = kernel.index('      SUBROUTINE KNREADCARD(N, PDG, LINK, VAL)')
        end = kernel.index('\n      END\n', start) + len('\n      END\n')
        gfortran = misc.which('gfortran')
        if not gfortran:
            self.skipTest('gfortran not found')
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, 'readcard.f'), 'w') as fsock:
                fsock.write('      PROGRAM READ\n'
                            '      IMPLICIT NONE\n'
                            '      INTEGER PDG(4), LINK(4), I\n'
                            '      DOUBLE PRECISION VAL(4)\n'
                            '      DATA PDG /-441, -445, 443, -9941001/\n'
                            '      DATA LINK /1, 5, 0, 0/\n'
                            '      READ(*,*) I\n'
                            '      CALL KNREADCARD(I, PDG, LINK, VAL)\n'
                            "      WRITE(*,'(4E24.16)') VAL(1:I)\n"
                            '      END\n\n' + kernel[start:end])
            subprocess.check_call([gfortran, '-ffixed-line-length-132', '-o', 'readcard',
                                   'readcard.f'], cwd=tmp)

            def run(card, n):
                with open(os.path.join(tmp, 'onia_card.dat'), 'w') as fsock:
                    fsock.write(card)
                proc = subprocess.run([os.path.join(tmp, 'readcard')], cwd=tmp,
                                      input='%d\n' % n, capture_output=True, text=True)
                return proc.returncode, proc.stdout
            ldme = ('Block ldme\n   441  0.3867   # LDME for etac\n'
                    '   443  1.16\n   445  0.5\n')
            # linked: Block ldme / (2J+1); no entry in Block ldme_decay
            code, out = run(ldme + 'Block ldme_decay\nBlock onium_mass\n   441 3.0\n', 3)
            self.assertEqual(code, 0, out)
            self.assertEqual([float(x) for x in out.split()], [0.3867, 0.1, 1.16])
            # an entry of Block ldme_decay overrides the link
            code, out = run(ldme + 'Block ldme_decay\n   445  0.25   # chic2\n', 3)
            self.assertEqual(code, 0, out)
            self.assertEqual([float(x) for x in out.split()], [0.3867, 0.25, 1.16])
            # a colour octet without its own entry stops, with a message
            code, out = run(ldme + 'Block ldme_decay\n', 4)
            self.assertNotEqual(code, 0)
            self.assertIn('9941001', out)
            self.assertIn('Block ldme_decay of the onia card', out)
            # a linked singlet with neither entry stops too
            code, out = run('Block ldme\n   443  1.16\n   445  0.5\nBlock ldme_decay\n', 1)
            self.assertNotEqual(code, 0)
            self.assertIn('Block ldme_decay or Block ldme', out)
        finally:
            shutil.rmtree(tmp)

    def test_decay_flows_and_vanishing(self):
        """A decaying octet in the event record: its (colour, anticolour)
        take the LHE order of an incoming particle (its colour flows into
        an outgoing colour, as for g g > 1S0[8]), which MadFKS's colour
        checks require (check_QCD_flows). The vanishing 2 -> 1 Borns
        (Landau-Yang, C, P, colour) vanish in the time-reversed decays."""
        import madgraph.core.helas_objects as helas_objects
        born, = self.generate('etac(1|1S08) > g g [real=QCD]')
        me = helas_objects.HelasMatrixElement(born.born_amp)
        ids, flows = fks_onia.leshouche_view(born.born_amp['process'], me['color_basis'], 1)
        self.assertEqual(ids, [9941001, 21, 21])
        for flow in flows:
            (c1, a1), (c2, a2), (c3, a3) = flow
            # incoming colour to an outgoing colour, incoming anticolour to
            # an outgoing anticolour
            self.assertIn(c1, (c2, c3))
            self.assertIn(a1, (a2, a3))
        model = born.born_amp['process']['model']
        for line, zero in (('chic1(1|3P11) > g g', True), ('chic1(1|3P11) > u u~', True),
                           ('chic0(1|3P01) > u u~', True), ('Jpsi(1|3S18) > g g', True),
                           ('chic0(1|3P01) > g g', False), ('Jpsi(1|3S18) > u u~', False),
                           ('etac(1|1S01) > g g', False)):
            born = self.generate(line + ' [real=QCD]')[0]
            self.assertEqual(fks_onia.vanishing_2to1(born.born_amp['process']['legs'], model),
                             zero, line)
        # the P-wave soft current of a vanishing Born vanishes when all its
        # auxiliary S-wave Borns vanish too (chi_c1 > g g: 3S1[8] > g g, Yang)
        for line, zero in (('chic1(1|3P11) > g g', True), ('g g > chic1(1|3P11)', True),
                           ('chic1(1|3P11) > u u~', False), ('chic0(1|3P01) > u u~', False),
                           ('g g > hc(1|1P11)', False)):
            born = self.generate(line + ' [real=QCD]')[0]
            self.assertEqual(fks_onia.soft_current_vanishes(born.born_amp['process']['legs'], model),
                             zero, line)

    def test_born_providers_per_fock_state(self):
        """Native Born support (born_support.prepare): two Fock states with
        the same constituent legs and diagrams (g g > chic0(1|3P01) g and
        g g > Jpsi(1|3P08) g; g g > etac(1|1S08) g and g g > Jpsi(1|3S18) g)
        keep their own FKS matrix elements and Born providers. Before, the
        Born amplitude rebuilt by the HELAS matrix element (no Fock state on
        its diagram legs) gave both the same tag: g g > Jpsi(1|3S18) g was
        merged into the matrix element of g g > etac(1|1S08) g, and the chi_c0
        directory took the Jpsi(1|3P08) Born provider (test_ME failed with
        fraction 1)."""
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.born_support as born_support
        import madgraph.iolibs.export_fks as export_fks
        exporter = export_fks.ProcessExporterFortranFKS()
        for first, second in (('g g > chic0(1|3P01) g', 'g g > Jpsi(1|3P08) g'),
                              ('g g > etac(1|1S08) g', 'g g > Jpsi(1|3S18) g')):
            self.cmd.exec_cmd('generate %s [real=QCD]' % first)
            self.cmd.exec_cmd('add process %s [real=QCD]' % second)
            multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
            mes = multi.get('matrix_elements')
            self.assertEqual(len(mes), 2, first)
            records = [('P%d' % i,) + born_support.context_record(exporter, me)
                       for i, me in enumerate(mes)]
            born_support.prepare(exporter, records)
            registry = exporter.born_support_registry
            self.assertEqual(sorted(entry['provider'] for entry in registry.values()), [1, 2],
                             first)
            self.assertEqual({name: entry['source'] for name, entry in registry.items()},
                             {'P0': 'P0', 'P1': 'P1'}, first)

    def test_decay_born_onia(self):
        """born_onia.f of a decaying P wave: ISV = -1 (incoming orbital
        polarisation vectors, the sign of -P in the cross vectors and the
        dipole-dipole tensors, r -> 1/r in Q_eff(88)); +1 in production."""
        import shutil
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        exporter = export_fks.ProcessExporterFortranFKS()
        tmp = tempfile.mkdtemp()
        try:
            for line, isv in (('chic0(1|3P01) > g g [real=QCD]', -1),
                              ('g g > chic0(1|3P01) [real=QCD]', 1)):
                self.generate(line)
                multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
                fme = multi.get('matrix_elements')[0]
                model = fme.born_me.get('processes')[0].get('model')
                path = os.path.join(tmp, 'born_onia.f')
                self.assertTrue(exporter.write_born_onia_file(
                    path, fme, helas_call_writers.FortranUFOHelasCallWriter(model)))
                with open(path) as fsock:
                    text = fsock.read()
                self.assertIn('DATA ISV(1) /%d/' % isv, text)
                self.assertIn('CALL VXXXXX(P(0,QQ(H)),MQQ(H),LZ,ISV(H),EPS)', text)
                self.assertIn('IF (ISV(H).LT.0) R = 1D0/R', text)
        finally:
            shutil.rmtree(tmp)

    def test_colour_forbidden_daughter(self):
        """e+ e- > J/psi chi_c0, whose physical legs are colourless: the
        3S1[8] daughter of the chi_c0 is colour forbidden (an octet among
        singlets), so it has no colour flow and a zero colour matrix in
        born_onia.f (not the single flow of a colourless process), and the
        soft counterterm vanishes exactly, as does the real."""
        import shutil
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        self.generate('e+ e- > Jpsi(1|3S11) chic0(1|3P01) / z h QED=2 QCD=2 [real=QCD]')
        multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
        fme = multi.get('matrix_elements')[0]
        model = fme.born_me.get('processes')[0].get('model')
        self.assertTrue(fks_onia.has_coloured_constituents(
            fme.born_me.get('processes')[0].get('legs'), model))
        data = fks_onia.soft_current_data(fme.born_me)
        aux, = data['pwaves'][0]['aux']
        self.assertEqual((aux['label'], len(aux['basis']), aux['cf']), ('18', 0, {}))
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, 'born_onia.f')
            self.assertTrue(export_fks.ProcessExporterFortranFKS().write_born_onia_file(
                path, fme, helas_call_writers.FortranUFOHelasCallWriter(model)))
            with open(path) as fsock:
                text = fsock.read()
        finally:
            shutil.rmtree(tmp)
        self.assertNotIn('CFS(1,1,1,1) = 1D0', text)
        jamps = text.split('SUBROUTINE ONIA_SOFT_JAMPS1_1')[1].split('      END')[0]
        self.assertNotIn('JAMP(1) =', jamps)

    def test_no_real_emission_fks_info(self):
        """Exclusive processes with no FKS configuration (colour-singlet S
        waves and colourless particles emit no gluon at this order; the
        IR-finite virtual is the only NLO contribution, run as Born + virtual):
        the fake configuration of fks_info.inc counts the physical legs, as
        nexternal does (an onium once, with its Fock PDG and its total charge),
        plus the fake antigluon, and its j is in the final state (not the
        charged incoming e-, refused with the fixed shat of lepton beams)."""
        import re
        import shutil
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        import madgraph.iolibs.file_writers as writers
        import madgraph.iolibs.helas_call_writers as helas_call_writers
        # [QCD] with a loop model: with [real=QCD] the process has no correction
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model loop_sm_onia-c_mass')
        for process, j, types, pdgs, charges in [
                ('Jpsi(1|3S11) > a a a [QCD]', '4', ['1'] * 4, ['443', '22', '22', '22'], [0.] * 4),
                ('e+ e- > Jpsi(1|3S11) etac(1|1S01) / z h QED=2 QCD=2 [QCD]', '4', ['1'] * 4,
                 ['-11', '11', '443', '441'], [1., -1., 0., 0.])]:
            cmd.exec_cmd('generate %s' % process)
            multi = fks_helas.FKSHelasMultiProcess(cmd._fks_multi_proc)
            fme = multi.get('matrix_elements')[0]
            self.assertEqual(fme.get_fks_info_list(), [], process)
            model = fme.born_me.get('processes')[0].get('model')
            tmp = tempfile.mkdtemp()
            try:
                path = os.path.join(tmp, 'fks_info.inc')
                writer = writers.FortranWriter(path)
                export_fks.ProcessExporterFortranFKS().write_fks_info_file(
                    writer, fme, helas_call_writers.FortranUFOHelasCallWriter(model))
                writer.close()
                with open(path) as fsock:
                    text = re.sub(r'\n\s+\$', ' ', fsock.read())
            finally:
                shutil.rmtree(tmp)

            def data(name):
                m = re.search(r'DATA \(?%s\b[^/]*/([^/]*)/' % name, text)
                return [x.strip() for x in m.group(1).split(',')]
            self.assertEqual(data('FKS_I_D'), ['5'], process)
            self.assertEqual(data('FKS_J_D'), [j], process)
            self.assertEqual(data('PARTICLE_TYPE_D'), types + ['8'], process)
            self.assertEqual(data('PDG_TYPE_D'), pdgs + ['-21'], process)
            self.assertEqual([float(x.lower().replace('d', 'e')) for x in data('PARTICLE_CHARGE_D')],
                             charges + [0.], process)

    def test_loonly_onia_files(self):
        """[LOonly=QCD] with bound states: the fake real of leshouche_info.dat
        and configs_and_props_info.dat is written over the physical particles
        (an onium once, as nexternal counts them), with the fake -21 attached
        to the j of the fake FKS configuration (loonly_onia_fks_j). Before, the
        leshouche writer stopped (tuple assignment on the onia colour flows)
        and the configs used the constituent legs (a top line between the two
        constituents of toponium, read as an elementary top)."""
        import re
        import shutil
        import tempfile
        import madgraph.fks.fks_helas_objects as fks_helas
        import madgraph.iolibs.export_fks as export_fks
        exporter = export_fks.ProcessExporterFortranFKS()
        for line, ids, j, nflows in (
                ('p p > Jpsi(1|3S11) j [LOonly=QCD]', [21, 21, 443, 21, -21], 4, 2),
                ('e+ e- > Jpsi(1|3S11) etac(1|1S01) / z h QED=2 QCD=2 [LOonly=QCD]',
                 [-11, 11, 443, 441, -21], 4, 1)):
            self.generate(line)
            multi = fks_helas.FKSHelasMultiProcess(self.cmd._fks_multi_proc)
            fme = multi.get('matrix_elements')[0]
            self.assertEqual(fme.get_fks_info_list(), [], line)
            bornproc = fme.born_me.get('processes')[0]
            self.assertEqual(exporter.loonly_onia_fks_j(bornproc), j, line)
            tmp = tempfile.mkdtemp()
            try:
                lpath = os.path.join(tmp, 'leshouche_info.dat')
                exporter.write_leshouche_info_file(lpath, fme)
                cpath = os.path.join(tmp, 'configs_and_props_info.dat')
                exporter.write_configs_and_props_info_file(cpath, fme)
                leshouche = open(lpath).read().splitlines()
                configs = open(cpath).read().splitlines()
            finally:
                shutil.rmtree(tmp)
            first = [l.split() for l in leshouche if l.startswith('I ')][0]
            self.assertEqual([int(x) for x in first[3:]], ids, line)
            colours = [l.split() for l in leshouche if l.startswith('C ')]
            self.assertEqual(len(colours), 2 * nflows, line)
            for c in colours:
                # C, configuration, colour or anticolour, flow, then one per particle
                self.assertEqual(len(c), 4 + len(ids), line)
            if nflows > 1 or any(int(x) for c in colours for x in c[4:]):
                # every colour label appears twice over (colour, anticolour)
                for k in range(nflows):
                    col = [int(x) for x in colours[2 * k][4:]]
                    acol = [int(x) for x in colours[2 * k + 1][4:]]
                    labels = [x for x in col + acol if x]
                    self.assertTrue(all(labels.count(x) == 2 for x in labels), (line, col, acol))
            daughters = [int(l.split()[1]) for l in configs if l.startswith('D ')]
            self.assertTrue(daughters, line)
            self.assertLessEqual(max(daughters), len(ids), line)
            splitting = [l.split() for l in configs if l.startswith('D ')][:2]
            self.assertEqual([int(splitting[0][1]), int(splitting[1][1])], [len(ids), j], line)

    def test_colour_forbidden_born(self):
        """q q~ > chi_c0[1] has an empty projected colour basis: zero colour
        flows (not a colourless process) and zero colour links, while g g >
        h_c (zero by Landau-Yang) keeps its colour basis."""
        import madgraph.core.helas_objects as helas_objects
        born, = self.generate('u u~ > chic0(1|3P01) [real=QCD]')
        me = helas_objects.HelasMatrixElement(born.born_amp)
        self.assertEqual(len(me['color_basis']), 0)
        self.assertTrue(me.is_onia_colour_forbidden())
        self.assertEqual(me.get_color_amplitudes(), [[]])

        class _Born(object):
            def get(self, key):
                return {'base_amplitude': born.born_amp, 'color_basis': me['color_basis']}[key]
        self.assertEqual(fks_onia.born_color_links(_Born()),
                         [{'link': [1, 2], 'matrix': {}, 'ncolor': 1}])
        born, = self.generate('g g > hc(1|1P11) [real=QCD]')
        me = helas_objects.HelasMatrixElement(born.born_amp)
        self.assertEqual(len(me['color_basis']), 1)
        self.assertFalse(me.is_onia_colour_forbidden())


class TestFKSOniaHelpers(unittest.TestCase):
    """The pure helpers of fks_onia."""

    def legs(self, spec):
        import madgraph.core.base_objects as MG
        out = MG.LegList()
        for n, (pid, onium) in enumerate(spec, 1):
            out.append(MG.Leg({'id': pid, 'number': n, 'state': n > 2, 'onium': onium}))
        return out

    def test_pairs_and_numbers(self):
        base = {'name': 'x', 'N': 1, 'S': 1, 'L': 0, 'J': 1, 'charge': 0., 'mass': 3.1, 'ldme': 1.}
        o1 = dict(base, index=0, id=443, C=1)
        o2 = dict(base, index=1, id=9940003, C=8)
        legs = self.legs([(21, {}), (21, {}), (4, o1), (-4, o1), (4, o2), (-4, o2), (21, {})])
        self.assertEqual(fks_onia.onium_pairs(legs), [(2, 3), (4, 5)])
        self.assertEqual([fks_onia.physical_number(legs, n) for n in (1, 2, 3, 5, 7)],
                         [1, 2, 3, 4, 5])
        self.assertRaises(fks_onia.OniaNLOError, fks_onia.physical_number, legs, 4)
        self.assertEqual(fks_onia.physical_pdgs(legs), [21, 21, 443, 9940003, 21])
        bad = self.legs([(21, {}), (21, {}), (4, o1), (21, {}), (-4, o1)])
        self.assertRaises(fks_onia.OniaNLOError, fks_onia.onium_pairs, bad)

    def test_aux_states(self):
        self.assertEqual(fks_onia.aux_states({'L': 1, 'C': 1}), [(8, '18')])
        self.assertEqual(fks_onia.aux_states({'L': 1, 'C': 8}), [(1, '81'), (8, '88')])
        self.assertEqual(fks_onia.aux_states({'L': 0, 'C': 8}), [])

    def test_nonet_identities(self):
        """The effective generators of the P-wave soft current against
        explicit SU(3) matrices (arXiv:2402.19221, sect. 3.1): the Casimirs
        C_eff written in born_onia.f, Q_eff(81).Q_eff(88) = 0,
        T.Q_eff(81) = 0 and T.Q_eff(88) = (1/r - r) C_A/2."""
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest('numpy needed')
        lam = np.zeros((8, 3, 3), complex)
        lam[0][0, 1] = lam[0][1, 0] = 1
        lam[1][0, 1], lam[1][1, 0] = -1j, 1j
        lam[2][0, 0], lam[2][1, 1] = 1, -1
        lam[3][0, 2] = lam[3][2, 0] = 1
        lam[4][0, 2], lam[4][2, 0] = -1j, 1j
        lam[5][1, 2] = lam[5][2, 1] = 1
        lam[6][1, 2], lam[6][2, 1] = -1j, 1j
        lam[7] = np.diag([1, 1, -2]) / np.sqrt(3)
        t = lam / 2
        f = np.zeros((8, 8, 8))
        d = np.zeros((8, 8, 8))
        for a in range(8):
            for b in range(8):
                for c in range(8):
                    comm = t[a] @ t[b] - t[b] @ t[a]
                    anti = t[a] @ t[b] + t[b] @ t[a]
                    f[a, b, c] = (-2j * np.trace(comm @ t[c])).real
                    d[a, b, c] = (2 * np.trace(anti @ t[c])).real
        nc, cf, ca = 3., 4. / 3., 3.
        for r in (1., 1.55 / 4.7):
            m = 2 + r + 1 / r
            q18, q81, q88, tt = (np.zeros((8, 9, 9), complex) for _ in range(4))
            for a in range(8):
                q18[a, 0, 1 + a] = m / np.sqrt(2 * nc)
                q81[a, 1 + a, 0] = m / np.sqrt(2 * nc)
                q88[a, 1:, 1:] = m * d[a] / 2 + (1 / r - r) / 2 * (-1j * f[a])
                tt[a, 1:, 1:] = -1j * f[a]
            def dot(x, y):
                return sum(x[a].conj().T @ y[a] for a in range(8))
            ceff18 = m ** 2 / (2 * nc)
            ceff81 = m ** 2 * cf
            ceff88 = m * (-2 / nc + (nc ** 2 - 2) / (2 * nc) * (r + 1 / r))
            octet = np.diag([0.] + [1.] * 8)
            singlet = np.diag([1.] + [0.] * 8)
            self.assertTrue(np.allclose(dot(q18, q18), ceff18 * octet))
            self.assertTrue(np.allclose(dot(q81, q81), ceff81 * singlet))
            self.assertTrue(np.allclose(dot(q88, q88), ceff88 * octet))
            self.assertTrue(np.allclose(dot(q81, q88), 0))
            self.assertTrue(np.allclose(sum(tt[a] @ q81[a] for a in range(8)), 0))
            self.assertTrue(np.allclose(sum(tt[a] @ q88[a] for a in range(8)),
                                        (1 / r - r) / 2 * ca * octet))

    def test_constituent_propagator_widths(self):
        """zerowidth_external (HelasMatrixElement.set_onshell_particles_width_to_zero)
        with bound states: the constituents of an onium are not asymptotic
        states, so a propagator of their field drops its width only when it is
        a line of the bound states (constituents on both of its sides): all six
        top propagators of g g > etat g, five of etat > b b~ w+ w-, whose two
        t > b w+ resonances keep the width (before, all seven were zeroed)."""
        import madgraph.core.helas_objects as helas_objects
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model loop_sm_onia')
        for process, zero, kept in (('g g > etat(1|1S01) g', 6, 0),
                                    ('etat(1|1S01) > b b~ w+ w-', 5, 2)):
            cmd.exec_cmd('generate %s' % process)
            me, = helas_objects.HelasMultiProcess(cmd._curr_amps).get_matrix_elements()
            me.set_onshell_particles_width_to_zero()
            tops = [wf for wf in me.get_all_wavefunctions()
                    if wf.get('mothers') and abs(wf.get('pdg_code')) == 6]
            dropped = sum(1 for wf in tops if getattr(wf, 'onshell_zero_width', False))
            self.assertEqual((dropped, len(tops) - dropped), (zero, kept), process)

    def test_zero_constituent_widths(self):
        """Toponium in the initial or final state: the output sets DECAY 6 to
        zero in Cards/param_card.dat and param_card_default.dat (comment kept,
        other widths untouched; the default card of bin/internal/ufomodel is
        left alone) and records 6 in proc_characteristics' zero_width_pdgs,
        which the run sets to zero again in param_card.inc, also when the card
        lacks the line (common_run_interface.zero_constituent_widths); nothing
        for charmonium. With an elementary top in the output, in another
        process (g g > t t~) or in the toponium process itself, the card keeps
        the width and nothing is recorded: the run keeps the width of its card
        (as onia_decay's test_toponium_zero_top_width)."""
        import shutil
        import tempfile
        import madgraph.core.base_objects as MG
        import madgraph.interface.common_run_interface as common_run
        import madgraph.iolibs.export_v4 as export_v4
        import madgraph.models.check_param_card as check_param_card
        import madgraph.various.banner as banner_mod

        card = ('BLOCK MASS #\n      6 1.730000e+02 # MT\n'
                'DECAY   6 1.491500e+00 # WT\n'
                'DECAY  23 2.441404e+00 # WZ\n'
                'DECAY 600 1.000000e+00 # not the top\n')
        base = {'name': 'x', 'N': 1, 'S': 1, 'L': 0, 'J': 1, 'C': 1, 'charge': 0.,
                'mass': 345.2, 'ldme': 1., 'index': 0}           # S, J as 2S+1, 2J+1

        def mes(quark, initial):
            onium = dict(base, id=661 if quark == 6 else 441)
            spec = [(quark, onium), (-quark, onium), (21, {}), (21, {})] if initial else \
                   [(21, {}), (21, {}), (quark, onium), (-quark, onium)]
            legs = MG.LegList([MG.Leg({'id': pid, 'number': n, 'state': (n > 2) != initial,
                                       'onium': o}) for n, (pid, o) in enumerate(spec, 1)])
            self.assertTrue(legs[0]['onium'] or legs[2]['onium'])
            return [{'processes': [MG.Process({'legs': legs})]}]

        tmp = tempfile.mkdtemp()
        try:
            os.mkdir(pjoin(tmp, 'Cards'))
            os.makedirs(pjoin(tmp, 'bin', 'internal', 'ufomodel'))
            cards = [pjoin(tmp, 'Cards', 'param_card.dat'), pjoin(tmp, 'Cards', 'param_card_default.dat')]
            ufo = pjoin(tmp, 'bin', 'internal', 'ufomodel', 'restrict_default.dat')
            ttbar = MG.LegList([MG.Leg({'id': pid, 'number': n, 'state': n > 2})
                                for n, pid in enumerate([21, 21, 6, -6], 1)])
            continuum = [{'processes': [MG.Process({'legs': ttbar})]}]
            onium = dict(base, id=661)
            same = MG.LegList([MG.Leg({'id': pid, 'number': n, 'state': n > 2, 'onium': o})
                               for n, (pid, o) in enumerate([(21, {}), (21, {}), (6, onium), (-6, onium),
                                                             (6, {}), (-6, {})], 1)])
            in_process = [{'processes': [MG.Process({'legs': same})]}]
            for quark, initial, zero, extra, mixed in (
                    (6, False, True, [], False), (6, True, True, [], False), (4, False, False, [], False),
                    (6, False, True, continuum, True), (6, False, True, in_process, True)):
                for path in cards + [ufo]:
                    with open(path, 'w') as fsock:
                        fsock.write(card)
                exporter = object.__new__(export_v4.ProcessExporterFortran)
                exporter.dir_path = tmp
                exporter.proc_characteristic = banner_mod.ProcCharacteristic()
                self.assertEqual(exporter.zero_constituent_widths(mes(quark, initial) + extra),
                                 [6] if zero else [])
                self.assertEqual(exporter.proc_characteristic['zero_width_pdgs'],
                                 [6] if zero and not mixed else [])
                for path in cards:
                    with open(path) as fsock:
                        text = fsock.read()
                    self.assertEqual(text, card.replace('6 1.491500e+00', '6 0.000000e+00')
                                     if zero and not mixed else card, (quark, initial, path))
                with open(ufo) as fsock:
                    self.assertEqual(fsock.read(), card)

            # the run: a width given by the user is set to zero again
            import types
            run = types.SimpleNamespace(proc_characteristics=banner_mod.ProcCharacteristic())
            run.proc_characteristics['zero_width_pdgs'] = [6]
            param_card = check_param_card.ParamCard(card)
            common_run.CommonRunCmd.zero_constituent_widths(run, param_card)
            self.assertEqual(param_card['decay'].get((6,)).value, 0)
            self.assertEqual(param_card['decay'].get((23,)).value, 2.441404)
            # a card without the top width: the line is added (not taken from the
            # model's default card by write_inc_file)
            param_card = check_param_card.ParamCard(card.replace('DECAY   6 1.491500e+00 # WT\n', ''))
            self.assertRaises(KeyError, param_card['decay'].get, (6,))
            common_run.CommonRunCmd.zero_constituent_widths(run, param_card)
            self.assertEqual(param_card['decay'].get((6,)).value, 0)
        finally:
            shutil.rmtree(tmp)


class TestFKSOniaCardWidths(unittest.TestCase):
    """The DECAY section of the onia card of an FKS (NLO) output: a colour
    octet has the line of its hadron also when the Fock states sit on a loop
    model without boundstates.py ('import model loop_sm', 'add model sm_onia
    --fock_states_only', the way the NLO outputs are built). The FKS exporters
    have their own pass_information_from_cmd, which must keep the Fock states
    of the session for export_v4.onia_hadrons (as the LO exporters do)."""

    FOCK = [dict(pdg_code=553, name='Upsilon(1|3S11)', color=1, J=1),
            dict(pdg_code=9950003, name='Upsilon(1|3S18)', color=8, J=1),
            dict(pdg_code=661, name='etat(1|1S01)', color=1, J=0),
            dict(pdg_code=9960001, name='etat(1|3S18)', color=8, J=1)]

    # rows of get_onia_info for g g > Upsilon(1|3S18) g and g g > etat(1|3S18) g
    ROWS = [[9950003, 'Upsilon(1|3S18)', 9.66, 0.0276, True, False, False, 8, 'Upsilon(1|3S18)'],
            [9960001, 'etat(1|3S18)', 345.4, 1.0, True, False, False, 8, 'etat(1|3S18)']]

    LINES = ['DECAY       553   5.402000e-05   # Upsilon(1|3S11) (PDG 2026)',
             '#DECAY      661   <width>   # etat(1|1S01): no default width, give it for MadSpin']

    def test_octets_of_fock_states_only(self):
        import madgraph
        import madgraph.iolibs.export_fks as export_fks

        class Fock(object):
            def __init__(self, **values):
                self.__dict__.update(values)

            def get(self, name):
                return getattr(self, name)

        class Cmd(object):
            pass

        loop_sm = pjoin(madgraph.MG5DIR, 'models', 'loop_sm')
        for E in (export_fks.ProcessExporterFortranFKS,
                  export_fks.ProcessOptimizedExporterFortranFKS,
                  export_fks.ProcessExporterFortranFKS_SA):
            exporter = E.__new__(E)
            exporter.onia_model = loop_sm
            cmd = Cmd()
            cmd._curr_proc_defs = []
            cmd._fockstates = [Fock(**f) for f in self.FOCK]
            exporter.pass_information_from_cmd(cmd)
            self.assertEqual(len(exporter.fockstates), len(self.FOCK), E.__name__)
            lines = [line for line in exporter.onia_card_widths(self.ROWS).splitlines()
                     if re.match(r'#?DECAY ', line)]
            self.assertEqual(lines, self.LINES, E.__name__)


class TestFockExpansionKeepsTheLine(unittest.TestCase):
    """A bare onium label (Bc+) is expanded in extract_process into its Fock
    states, and every combination but the last is re-added through do_add.
    Its line keeps all the original line had besides the particles, and the
    options of the command; a decay chain, an interference line or 'check'
    take one combination only (refused otherwise). Before,
    only the last combination kept '/', '$', '$$', the required s-channels and
    '@N', the others turned squared orders into amplitude orders and
    [sqrvirt=] into [virt=] (e+ e- > Bc+ Bc- / z h [QCD]: 15 of the 16 Borns
    without '/ z h')."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set automatic_html_opening False --no_save')
        cls.cmd.exec_cmd('import model sm_onia-c_mass')

    def processes(self, line):
        self.cmd.exec_cmd('generate %s' % line)
        procs = [a['process'] for a in self.cmd._curr_amps]
        # Bc+ has four Fock states in this model
        self.assertEqual(len(procs), 4, [p.nice_string() for p in procs])
        return procs

    def test_restrictions_of_every_combination(self):
        for p in self.processes('g g > Bc+ Bc-(1|1S01) / t z QED=0 @7'):
            self.assertEqual(sorted(p['forbidden_particles']), [6, 23])
            self.assertEqual(p['id'], 7)
            self.assertEqual(p['orders'], {'QED': 0})
        for p in self.processes('e+ e- > a > Bc+ Bc-(1|1S01) QED^2<=4'):
            self.assertEqual(p['required_s_channels'], [[22]])
            self.assertEqual(p['squared_orders'], {'QED': 4})
        for p in self.processes('e+ e- > Bc+ Bc-(1|1S01) $ z $$ h QCD=2'):
            self.assertEqual(p['forbidden_onsh_s_channels'], [23])
            self.assertEqual(p['forbidden_s_channels'], [25])
            self.assertEqual(p['orders'], {'QCD': 2})
        # '@0' as well: the last combination gets 0, and the others must not
        # get do_add's counter (the number of generate and add process lines
        # of the history: one here)
        self.cmd.history.append('generate e+ e- > mu+ mu-')
        try:
            procs = self.processes('e+ e- > Bc+ Bc-(1|1S01) @0')
        finally:
            self.cmd.history.remove('generate e+ e- > mu+ mu-')
        self.assertEqual([p['id'] for p in procs], [0] * 4)

    def test_options_of_every_combination(self):
        """The options do_add removes before extract_process (--optimize,
        --diagram_filter, ...) come back on each re-added line: MasterCmd.do_add
        holds them in _fock_line_options for the command only."""
        seen = []
        cmd = self.cmd
        cmd._extract_process = lambda *a, **k: (seen.append(cmd._fock_line_options),
                                                type(cmd)._extract_process(cmd, *a, **k))[1]
        try:
            cmd.exec_cmd('generate e+ e- > Bc+(1|1S01) Bc-(1|1S01) --gauge=unitary '
                         '--no_warning=duplicate')
        finally:
            del cmd._extract_process
        # not --gauge=: add_process_in_gauge holds its model and gauge for the
        # whole line (re-given, each re-added line imported the model again)
        self.assertEqual(seen, [['--no_warning=duplicate']])
        self.assertIsNone(cmd._fock_line_options)
        added = []
        cmd.do_add = lambda line, *args, **opts: added.append(line)
        try:
            with misc.TMP_variable(cmd, '_fock_line_options', ['--optimize']):
                cmd.extract_process('e+ e- > Bc+ Bc-(1|1S01) / z')
        finally:
            del cmd.do_add
        self.assertEqual(len(added), 3, added)
        for line in added:
            self.assertTrue(line.endswith('/ z @0 --optimize'), line)

    def test_bookkeeping_of_the_line(self):
        """The combinations of a bare label make one line: one range of
        amplitudes for the automatic choice of the gauge (as many ranges as
        process lines), and a refused --gauge=FD line leaves nothing behind;
        [amplicol] (no bound states) refuses before adding any combination."""
        cmd = self.cmd
        cmd.exec_cmd('generate g g > Jpsi(1|3S11) g', precmd=True)
        cmd.exec_cmd('add process e+ e- > Bc+ Bc-(1|1S01) @2', precmd=True)
        self.assertEqual(len(cmd._curr_amps), 5)
        self.assertEqual(len(cmd._process_lines), 2)
        self.assertEqual([r[:2] for r in cmd._line_ranges], [(0, 1), (1, 5)])
        before = (len(cmd._curr_amps), len(cmd._curr_proc_defs), list(cmd._line_ranges))
        self.assertIn('FD gauge is not available',
                      self._refusal('add process g g > etac g --gauge=FD'))
        self.assertEqual((len(cmd._curr_amps), len(cmd._curr_proc_defs),
                          list(cmd._line_ranges)), before)
        # nor the P waves of its combinations (aloha.npwave decides the
        # HELAS routines written and refuses a session in two gauges)
        import aloha
        with misc.TMP_variable(aloha, 'npwave', [0]):
            self._refusal('add process g g > chic1 g --gauge=FD')
            self.assertEqual(aloha.npwave, [0])
        for line in ('add process g g > Jpsi g [amplicol]',
                     'add process g g > Jpsi(1|3S11) g [amplicol]',
                     # glued to '@', '/', '$'
                     'add process g g > g Jpsi(1|3S11)@3 [amplicol]',
                     'add process g g > g Jpsi@3 [amplicol]',
                     'add process g g > g Jpsi/z [amplicol]',
                     'add process g g > g Jpsi$z [amplicol]',
                     # a particle after '@N' is one; a pdg code with a
                     # leading zero (chic1(1|3P11))
                     'add process g g > g @3 Jpsi [amplicol]',
                     'add process g g > g 020443 [amplicol]'):
            self.assertIn('[amplicol] does not handle bound states', self._refusal(line))
            self.assertEqual(len(cmd._curr_amps), 5)
            self.assertEqual(len(cmd._curr_proc_defs), before[1])
        # a process number or an order is no particle (443: the pdg code of
        # Jpsi(1|3S11))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ @ 443 QCD=2'))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ QED^2<=4 @443'))
        self.assertTrue(cmd.line_has_bound_state('u u~ > 443 g'))
        self.assertTrue(cmd.line_has_bound_state('u u~ > g psi(2S)$$z'))
        self.assertTrue(cmd.line_has_bound_state('g g > g @3 chic1(1|3P11){0} QCD=3'))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ / Jpsi $ etac'))
        # read as _extract_process reads them (it builds bound states there)
        for line in ('g g > g QCD=3Jpsi(1|3S11)', 'g g > g QCD = 3Jpsi',
                     'g g > g Jps@3i', 'g g > g Jp@3 si'):
            self.assertTrue(cmd.line_has_bound_state(line), line)
        # the parsed process is checked again, and what extract_process added
        # (combinations of a bare label, P waves) is taken back
        import aloha
        counts = (len(cmd._curr_amps), len(cmd._curr_proc_defs))
        cmd.line_has_bound_state = lambda line: False
        try:
            with misc.TMP_variable(aloha, 'npwave', [0]):
                self.assertIn('[amplicol] does not handle bound states',
                              self._refusal('add process g g > g Jpsi [amplicol]'))
                self.assertEqual(aloha.npwave, [0])
        finally:
            del cmd.line_has_bound_state
        self.assertEqual((len(cmd._curr_amps), len(cmd._curr_proc_defs)), counts)

    def _refusal(self, line):
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            self.cmd.exec_cmd(line)
        self.assertIsNone(self.cmd._fock_expansion_refused)
        return str(error.exception)

    def test_mask_onium_parentheses(self):
        """The parentheses of bound-state labels are masked for the decay-chain
        parser (Fock states, bare labels such as psi(2S), any case), those of
        the decay chain are not; masking twice changes nothing."""
        mask = self.cmd.mask_onium_parentheses
        for line, masked in (
                ('e+ e- > Jpsi(1|3S11) z, z > mu+ mu-', 'e+ e- > Jpsi\x011|3S11\x02 z, z > mu+ mu-'),
                ('e+ e- > z a, (z > PSI(2s) a)', 'e+ e- > z a, (z > PSI\x012s\x02 a)'),
                ('e+ e- > B*c-(1|3S11) Bc+(2S), (Bc+(2S) > a a)',
                 'e+ e- > B*c-\x011|3S11\x02 Bc+\x012S\x02, (Bc+\x012S\x02 > a a)'),
                ('p p > t t~, (t > b w+, w+ > l+ vl), (t~ > b~ w-)',
                 'p p > t t~, (t > b w+, w+ > l+ vl), (t~ > b~ w-)'),
                ('p p > t t~,(t>b w+{0}, w+ > l+ vl) / h $ z', 'p p > t t~,(t>b w+{0}, w+ > l+ vl) / h $ z'),
                # no space before '@' or '/'
                ('e+ e- > z a, z > a psi(2S)@1', 'e+ e- > z a, z > a psi\x012S\x02@1'),
                ('e+ e- > z a, z > a psi(2S)/h', 'e+ e- > z a, z > a psi\x012S\x02/h')):
            self.assertEqual(mask(line), masked)
            self.assertEqual(mask(masked), masked)

    def test_lines_that_take_one_combination(self):
        """A decay chain, an interference line or 'check' cannot be re-added
        piece by piece: more than one combination of Fock states is refused,
        with the explicit spelling to use; one combination is fine."""
        import madgraph
        for line, why in (('generate e+ e- > Jpsi z, z > mu+ mu-', 'a decay chain'),
                          ('generate e+ e- > z a, z > Jpsi a', 'a decay chain'),
                          # a bare label with parentheses of its own
                          ('generate e+ e- > z a, (z > psi(2S) a)', 'a decay chain'),
                          ('check e+ e- > Bc+ Bc-(1|1S01)', "'check'")):
            with self.assertRaises(madgraph.InvalidCmd) as error:
                self.cmd.exec_cmd(line)
            self.assertIn(why, str(error.exception))
            self.assertIn('give the Fock states explicitly', str(error.exception))
        self.assertIn("e.g. 'z > psi(2|3S11) a' in place of 'z > psi(2S) a'",
                      self._refusal('generate e+ e- > z a, (z > psi(2S) a)'))
        # check gauge evaluates no bound state in a decay chain
        self.assertIn('bound states in a decay chain', self._refusal(
            'check gauge e+ e- > Jpsi(1|3S11) z, z > mu+ mu-'))
        self.assertIsNone(self.cmd._fock_expansion_refused)
        # the refused generate left no process behind; the parentheses of
        # an explicit Fock state are not those of a decay chain, also in a
        # nested one; check adds no process
        self.cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11) z, z > mu+ mu-')
        self.cmd.exec_cmd('add process e+ e- > z a, (z > Jpsi(1|3S11) a)')
        self.assertEqual(len(self.cmd._curr_amps), 2)
        for amp, onium in zip(self.cmd._curr_amps, ('core', 'decay')):
            chains = amp.get('decay_chains')
            self.assertEqual(len(chains), 1)
            proc = (amp if onium == 'core' else chains[0]).get(
                'amplitudes')[0].get('process')
            names = set(l.get('onium').get('name') for l in proc.get('legs')
                        if l.get('onium'))
            self.assertEqual(names, set(['Jpsi(1|3S11)']), onium)
        with self.assertRaises(madgraph.InvalidCmd):
            self.cmd.exec_cmd('check e+ e- > Jpsi a')
        self.assertEqual(len(self.cmd._curr_amps), 2)

    def test_loop_mode_of_every_combination(self):
        """[sqrvirt=QCD] stays sqrvirt in the re-added lines (do_add recorded,
        not run)"""
        import re
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model loop_sm_onia-c_mass')
        added = []
        cmd.do_add = lambda line, *args, **opts: added.append(line)
        try:
            cmd.extract_process('g g > Bc+ Bc-(1|1S01) / t t~ z QED=0 [sqrvirt=QCD]')
        except Exception:
            pass  # the last combination may be refused later: only the lines count
        self.assertEqual(len(added), 3, added)
        for line in added:
            flat = re.sub(r'\s+', '', line)
            self.assertIn('[sqrvirt=QCD]', flat)
            self.assertIn('/tt~z', flat)
            self.assertIn('QED=0', flat)
        # an interference line takes one combination only
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.extract_process('g g > etac g [LIxtree=QCD]')
        self.assertIn('an interference line (LIxtree)', str(error.exception))
        self.assertIsNone(cmd._fock_expansion_refused)


class TestFKSOniaUnequalMassWarning(unittest.TestCase):
    """Two bound states with unequal constituent masses (B_c pairs) and a
    one-loop virtual: the pinned TIRust refuses part of their loop integrals,
    so 'generate' warns (loop_onia.unequal_mass_onia_warning, which onia_loop
    calls for [virt=] in validate_loop_onia and the FKS branch of
    extract_process calls for [QCD]). Not a refusal: the process is still
    generated, with one warning per command (a bare label is expanded into its
    Fock states). Nothing for [real=QCD] or [LOonly=QCD] (no virtual), for a
    pair of equal-mass states, nor when MadLoop does not compute the virtual
    (fks_onia.madloop_virtual: a tree model, or more than two P waves, whose
    virtual is the built-in one or the user hook)."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set automatic_html_opening False --no_save')
        cls.cmd.exec_cmd('import model loop_sm_onia-c_mass')

    def warnings(self, line, cmd=None, extract_only=False):
        """The 'unequal masses' warnings of 'generate line' (or of
        extract_process only) in cmd (self.cmd) (cmdprint, the interface's
        logger, unmuted for the call)."""
        import logging

        class Capture(logging.Handler):
            def __init__(self):
                logging.Handler.__init__(self, logging.WARNING)
                self.messages = []

            def emit(self, record):
                self.messages.append(record.getMessage())

        handler = Capture()
        log = logging.getLogger('cmdprint')
        saved = (log.level, log.disabled, logging.root.manager.disable)
        log.addHandler(handler)
        log.setLevel(logging.WARNING)
        log.disabled = False
        logging.disable(logging.NOTSET)
        cmd = cmd or self.cmd
        try:
            if extract_only:
                cmd.extract_process(line)
            else:
                cmd.exec_cmd('generate %s' % line)
        finally:
            log.removeHandler(handler)
            log.setLevel(saved[0])
            log.disabled = saved[1]
            logging.disable(saved[2])
        return [m for m in handler.messages if 'unequal masses' in m]

    def test_unequal_mass_pair_warning(self):
        from madgraph.various.tirust_install import UPSTREAM_REVISION
        # p p > Bc+ Bc- [QCD] (report rows N24-N29): one warning, with the
        # pin and the pole check at launch, and the process is generated
        found = self.warnings('p p > Bc+(1|1S01) Bc-(1|1S01) / t t~ QED=0 [QCD]')
        self.assertEqual(len(found), 1, found)
        for text in ('Bc+(1|1S01)', 'Bc-(1|1S01)', 'TIRust %s' % UPSTREAM_REVISION[:7],
                     'expected to be unstable', 'pole check at launch will stop the run'):
            self.assertIn(text, found[0])
        born = self.cmd._fks_multi_proc['born_processes']
        self.assertTrue(born)
        self.assertTrue(all(b.virt_amp and b.virt_amp.get('loop_diagrams') for b in born))
        # colour octets too
        self.assertEqual(len(self.warnings(
            'e+ e- > Bc+(1|1S08) Bc-(1|1S08) / z h QED=2 QCD=2 [QCD]')), 1)
        # bare labels: extract_process re-adds the 16 combinations of Fock
        # states through do_add, each with its own names; one warning for the
        # command (aMCatNLOInterface.do_add), and the set is gone afterwards
        found = self.warnings('e+ e- > Bc+ Bc- / z h QED=2 QCD=2 [QCD]')
        self.assertEqual(len(found), 1, found)
        born = self.cmd._fks_multi_proc['born_processes']
        self.assertEqual(len(born), 16)
        # every combination keeps '/ z h' and the NLO mode
        for b in born:
            self.assertEqual(sorted(b.born_amp['process']['forbidden_particles']), [23, 25])
            self.assertEqual(b.born_amp['process']['perturbation_couplings'], ['QCD'])
        self.assertIsNone(getattr(self.cmd, '_onia_warnings_seen', None))
        # extract_process alone (as 'check' calls it): once too
        found = self.warnings('e+ e- > Bc+ Bc- / z h QED=2 QCD=2 [QCD]', extract_only=True)
        self.assertEqual(len(found), 1, found)
        self.assertIsNone(getattr(self.cmd, '_onia_warnings_seen', None))
        # no virtual: [real=QCD] (rows K12-K14) and [LOonly=QCD]
        self.assertEqual(self.warnings(
            'e+ e- > Bc+(1|1P18) Bc-(1|1S08) / z h QED=2 QCD=2 [real=QCD]'), [])
        self.assertEqual(self.warnings(
            'e+ e- > Bc+(1|1S01) Bc-(1|1S01) / z h QED=2 [LOonly=QCD]'), [])
        # a pair of equal-mass states (served)
        self.assertEqual(self.warnings(
            'e+ e- > Jpsi(1|3S11) etac(1|1S01) / z h QED=2 [QCD]'), [])
        # MadLoop does not compute the virtual: more than two P waves
        # (extract_process only) ...
        self.assertEqual(self.warnings(
            'e+ e- > Bc+(1|1P18) Bc-(1|1P18) Jpsi(1|3P08) / z h QED=2 QCD=4 [QCD]',
            extract_only=True), [])
        # ... or a tree model (the built-in virtual or the user hook)
        tree = MGCmd.MasterCmd()
        tree.no_notification()
        tree.exec_cmd('set automatic_html_opening False --no_save')
        tree.exec_cmd('import model sm_onia-c_mass')
        self.assertEqual(self.warnings('g g > Bc+(1|1S01) Bc-(1|1S01) QED=0 [QCD]', cmd=tree), [])
        self.assertIsNone(tree._fks_multi_proc['born_processes'][0].virt_amp)
