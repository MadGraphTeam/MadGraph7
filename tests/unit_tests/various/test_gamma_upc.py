################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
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
"""Tests of the gamma-UPC interface (arXiv:2207.03012) with forward neutron
tagging: pdlabel set, run_card checks, makefiles, generated Fortran, and the
gamma-UPC Fortran library itself (label parser and break-up probabilities)."""

from __future__ import absolute_import

import collections
import io
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import madgraph.various.banner as bannermod
import madgraph.various.misc as misc
from madgraph import MG5DIR

pjoin = os.path.join

UPC_RE = re.compile(r'(ed|ch)[fpm](f|[ix0-4]n[ix0-4]n)$')
TAG_CODE = {'i': -2, 'x': -1, '0': 0, '1': 1, '2': 2, '3': 3, '4': 4}
PB208, AU197, O16, PROTON = (82, 126), (79, 118), (8, 8), (1, 0)


def upc_card(card_class, label, beam1=PB208, beam2=PB208, lpp=2):
    """run_card for an ion-ion UPC run with pdlabel=label"""
    card = card_class()
    card.set('lpp1', lpp, user=True)
    card.set('lpp2', lpp, user=True)
    for i, (Z, N) in ((1, beam1), (2, beam2)):
        card.set('nb_proton%i' % i, Z, user=True)
        card.set('nb_neutron%i' % i, N, user=True)
    card.set('pdlabel', label, user=True)
    return card


class TestGammaUPCLabels(unittest.TestCase):
    """the set of gamma-UPC pdlabels"""

    def test_upc_label_set(self):
        """300 labels, all valid for LO and NLO, and short enough for Fortran"""

        labels = bannermod.UPC_LABELS
        self.assertEqual(len(labels), 300)
        self.assertEqual(len(set(labels)), 300)
        for label in labels:
            self.assertTrue(UPC_RE.match(label), label)
            self.assertLessEqual(len(label), 7, label) # character*7 in Fortran
            self.assertTrue(bannermod.is_upc_label(label))
        for label in ['edff', 'chff', 'edpf', 'chmf', 'edfinin', 'chp0nxn', 'edm4n4n']:
            self.assertIn(label, labels)
        for label in ['nn23lo1', 'lhapdf', 'eva', 'edf', 'edfq1n', 'edf1n2x', 'edf5n5n', 'EDFF']:
            self.assertFalse(bannermod.is_upc_label(label), label)

        lo, nlo = bannermod.RunCardLO(), bannermod.RunCardNLO()
        for name in ['pdlabel', 'pdlabel1', 'pdlabel2']:
            self.assertTrue(set(labels) <= set(lo.allowed_value[name]), name)
        # edpf, edmf, chpf, chmf were missing at NLO
        self.assertTrue(set(labels) <= set(nlo.allowed_value['pdlabel']))

    def test_upc_prefix_reserved(self):
        """no other pdlabel starts with ed or ch: the makefiles link
        libgammaUPC on $(filter ed% ch%, ...) and the generated Fortran
        calls PHOTONPDFSQUARE on PDLABEL(1:2) = 'ed' or 'ch'"""

        for card in [bannermod.RunCardLO(), bannermod.RunCardNLO()]:
            for label in card.allowed_value['pdlabel']:
                if label[:2] in ('ed', 'ch'):
                    self.assertTrue(bannermod.is_upc_label(label), label)

    def test_get_pdf_id_upc(self):
        """the LHE pdf id of every gamma-UPC label is 0"""

        card = bannermod.RunCardLO()
        for label in bannermod.UPC_LABELS:
            self.assertEqual(card.get_pdf_id(label), 0, label)
        self.assertEqual(card.get_pdf_id('nn23lo1'), 247000)


class TestGammaUPCRunCard(unittest.TestCase):
    """run_card handling of the gamma-UPC labels"""

    def test_upc_pdlabel_block_propagation(self):
        """one gamma-UPC label sets pdlabel, pdlabel1 and pdlabel2"""

        card = upc_card(bannermod.RunCardLO, 'nn23lo1')
        card.set('pdlabel1', 'edf1n2n', user=True)
        card.check_validity()
        self.assertEqual(card['pdlabel'], 'edf1n2n')
        self.assertEqual(card['pdlabel1'], 'edf1n2n')
        self.assertEqual(card['pdlabel2'], 'edf1n2n')

        card = upc_card(bannermod.RunCardLO, 'nn23lo1')
        card.set('pdlabel2', 'chm4nxn', user=True)
        card.check_validity()
        self.assertEqual(card['pdlabel'], 'chm4nxn')
        self.assertEqual(card['pdlabel1'], 'chm4nxn')

        card = upc_card(bannermod.RunCardLO, 'chp0nxn')
        card.check_validity()
        self.assertEqual(card['pdlabel1'], 'chp0nxn')
        self.assertEqual(card['pdlabel2'], 'chp0nxn')

    def test_upc_pdlabel_lpp_compat(self):
        """gamma-UPC labels need lpp=2; lpp=2 falls back to chff (as mg7)"""

        card = upc_card(bannermod.RunCardLO, 'edfinin', beam1=PROTON, beam2=PROTON, lpp=1)
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()

        card = upc_card(bannermod.RunCardLO, 'nn23lo1', beam1=PROTON, beam2=PROTON)
        with misc.MuteLogger(['madevent.cards'], [50]):
            card.check_validity()
        self.assertEqual(card['pdlabel1'], 'chff')
        self.assertEqual(card['pdlabel2'], 'chff')

    def test_upc_neutron_tagging_nuclei(self):
        """the nucleus x neutron-tag matrix, at LO (card check and helper)"""

        allowed = [
            (PB208, PB208, 'edf4n4n'), (AU197, AU197, 'chm3n1n'),
            (O16, O16, 'edf2n2n'), (O16, O16, 'chpxn0n'),
            (PROTON, PROTON, 'edf1n1n'),          # tags ignored for protons
            (PROTON, PB208, 'edf4n1n'), (PB208, PROTON, 'edf2n4n'),
            (PB208, O16, 'edf3n2n'),               # asymmetric
            ((54, 75), (54, 75), 'edfinin'),       # Xe129: no tag, no check
            ((54, 75), (54, 75), 'edff'), ((54, 75), (54, 75), 'edpf'),
            ((92, 146), (92, 146), 'chff'),
        ]
        rejected = [
            (O16, O16, 'edf3n0n'), (O16, O16, 'edf0n4n'),
            (PB208, O16, 'edf2n3n'),               # O16 is beam 2
            ((54, 75), (54, 75), 'edfxnxn'), ((54, 75), PB208, 'edf0nin'),
            ((92, 146), (92, 146), 'edf1n1n'),     # U238 not enabled
            (PB208, (92, 146), 'edm0n0n'),
        ]
        for beam1, beam2, label in allowed:
            card = upc_card(bannermod.RunCardLO, label, beam1, beam2)
            card.check_validity()
            self.assertEqual(card['pdlabel'], label)
            bannermod.check_upc_neutron_tagging(card, label)
        for beam1, beam2, label in rejected:
            card = upc_card(bannermod.RunCardLO, label, beam1, beam2)
            with self.assertRaises(bannermod.InvalidRunCard, msg=(beam1, beam2, label)):
                card.check_validity()

        # the message names the beam and the nucleus
        card = upc_card(bannermod.RunCardLO, 'edf2n3n', PB208, O16)
        with self.assertRaisesRegex(bannermod.InvalidRunCard, r"'3n'.*beam 2.*Z=8, N=8.*at most 2n"):
            bannermod.check_upc_neutron_tagging(card, 'edf2n3n')

    def test_upc_neutron_tagging_nlo(self):
        """the same check at NLO (only in Fortran before)"""

        for beam, label in [(PB208, 'edf4n4n'), (O16, 'chf2nxn'), (PB208, 'edpf'),
                            (PB208, 'chmf'), ((54, 75), 'edfinin')]:
            card = upc_card(bannermod.RunCardNLO, label, beam, beam)
            card.check_validity()
            self.assertEqual(card['pdlabel'], label)
        for beam, label in [(O16, 'edf3n3n'), ((54, 75), 'edf0n0n'), ((92, 146), 'chfxnxn')]:
            card = upc_card(bannermod.RunCardNLO, label, beam, beam)
            with self.assertRaises(bannermod.InvalidRunCard, msg=(beam, label)):
                card.check_validity()

    def test_upc_lpp_sign(self):
        """lpp=-2 is a photon beam too, as in the Fortran ABS(LPP)"""

        card = {'lpp1': -2, 'lpp2': -2, 'nb_proton1': 8, 'nb_neutron1': 8,
                'nb_proton2': 8, 'nb_neutron2': 8}
        with self.assertRaises(bannermod.InvalidRunCard):
            bannermod.check_upc_neutron_tagging(card, 'edf3n3n')
        card['lpp1'] = card['lpp2'] = 1
        bannermod.check_upc_neutron_tagging(card, 'edf3n3n') # not a UPC run

        # NLO: the gamma-UPC label of a (-2,-2) run is kept
        card = upc_card(bannermod.RunCardNLO, 'chf0n0n', PROTON, PROTON, lpp=-2)
        card.check_validity()
        self.assertEqual(card['pdlabel'], 'chf0n0n')

    def test_upc_run_card_write_read(self):
        """a 7-character label survives write/read and reaches the include"""

        card = upc_card(bannermod.RunCardLO, 'nn23lo1')
        card.set('pdlabel1', 'chm4n4n', user=True)
        tmpdir = tempfile.mkdtemp(prefix='upc_card')
        try:
            path = pjoin(tmpdir, 'run_card.dat')
            card.write(path)
            reloaded = bannermod.RunCard(path)
            self.assertIsInstance(reloaded, bannermod.RunCardLO)
            for name in ['pdlabel', 'pdlabel1', 'pdlabel2']:
                self.assertEqual(reloaded[name], 'chm4n4n')
            f = io.StringIO()
            reloaded.write_include_file(None, output_file=f)
            self.assertIn("pdlabel = 'chm4n4n'", f.getvalue())
            self.assertIn("pdsublabel(1) = 'chm4n4n'", f.getvalue())
            self.assertIn("pdsublabel(2) = 'chm4n4n'", f.getvalue())
        finally:
            shutil.rmtree(tmpdir)


class TestGammaUPCSystematics(unittest.TestCase):

    def test_systematics_refuses_upc(self):
        """systematics stops cleanly for every gamma-UPC label"""

        import madgraph.various.systematics as systematics

        tmpdir = tempfile.mkdtemp(prefix='upc_syst')
        try:
            for label in ['edff', 'edpf', 'chf1n2n', 'chm4nxn']:
                card = upc_card(bannermod.RunCardLO, label)
                text = io.StringIO()
                card.write(text)
                path = pjoin(tmpdir, '%s.lhe' % label)
                with open(path, 'w') as fsock:
                    fsock.write('<LesHouchesEvents version="3.0">\n<header>\n<MGRunCard>\n'
                                '<![CDATA[\n%s]]>\n</MGRunCard>\n</header>\n<init>\n'
                                '22 22 2.6e+03 2.6e+03 0 0 0 0 3 1\n1.0 0.1 1.0 1\n'
                                '</init>\n</LesHouchesEvents>\n' % text.getvalue())
                with self.assertRaisesRegex(systematics.SystematicsError, label):
                    systematics.Systematics(path, None)
        finally:
            shutil.rmtree(tmpdir)


class TestGammaUPCMakefiles(unittest.TestCase):
    """the LO and NLO Source makefiles link libgammaUPC exactly for the
    gamma-UPC labels, and are the only ones that build it"""

    makefiles = [  # (path, %-template, pdlabel variables)
        ('madgraph/iolibs/template_files/madevent_makefile_source', True, ('pdlabel1', 'pdlabel2')),
        ('Template/NLO/Source/makefile', False, ('pdlabel',)),
    ]

    def setUp(self):
        if not misc.which('make'):
            raise unittest.SkipTest('make not available')
        self.tmpdir = tempfile.mkdtemp(prefix='upc_make')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    @staticmethod
    def gammaupc_condition(path, template):
        """the 'ifneq' line that selects libgammaUPC in that makefile"""

        text = open(pjoin(MG5DIR, path)).read()
        if template:
            text = text % collections.defaultdict(str)
        lines = text.split('\n')
        found = []
        for i, line in enumerate(lines):
            if line.startswith('ifneq') and 'filter' in line:
                block = []
                for nxt in lines[i+1:]:
                    if nxt.startswith('endif'):
                        break
                    block.append(nxt)
                if any('gammaUPC' in l for l in block):
                    found.append(line)
        assert len(found) == 1, (path, found)
        return found[0]

    def make(self, content, *args):
        path = pjoin(self.tmpdir, 'makefile')
        with open(path, 'w') as fsock:
            fsock.write(content)
        out = subprocess.run(['make', '-s', '-f', path] + list(args), cwd=self.tmpdir,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(out.returncode, 0, out.stdout)
        return out.stdout.strip()

    def test_makefile_links_gammaupc(self):

        upc = ['edff', 'chff', 'edpf', 'edmf', 'chpf', 'chmf', 'edf1n2n', 'chp0nxn',
               'edm4n4n', 'chfinin']
        other = ['nn23lo1', 'lhapdf', 'eva', 'iww', 'none', 'mixed', 'cteq6l1',
                 'isronlyll', 'cepc240ll', 'emela', 'ct14q00']
        all_labels = set(bannermod.RunCardLO().allowed_value['pdlabel']) | \
                     set(bannermod.RunCardNLO().allowed_value['pdlabel'])
        for path, template, variables in self.makefiles:
            cond = self.gammaupc_condition(path, template)
            content = cond + '\nR=yes\nelse\nR=no\nendif\nall:\n\t@echo $(R)\n'
            for label in upc + other + ['']:
                args = ['%s=%s' % (v, label) for v in variables]
                expect = 'yes' if label in upc else 'no'
                self.assertEqual(self.make(content, *args), expect, (path, label))
            if len(variables) == 2: # one beam with gamma-UPC is enough
                self.assertEqual(self.make(content, 'pdlabel1=nn23lo1', 'pdlabel2=edf1n2n'), 'yes')

            # every allowed pdlabel, in one call
            pattern = re.search(r'\$\(filter ([^,]+),', cond).group(1)
            content = 'all:\n\t@echo $(foreach l,$(LABELS),$(l):$(if $(filter %s,$(l)),1,0))\n' % pattern
            out = self.make(content, 'LABELS=%s' % ' '.join(sorted(all_labels)))
            result = dict(item.split(':') for item in out.split())
            self.assertEqual(set(result), all_labels)
            for label, linked in result.items():
                self.assertEqual(linked == '1', bannermod.is_upc_label(label), (path, label))

    def test_single_gammaupc_builder(self):
        """no other makefile builds libgammaUPC: under 'make -j' a second
        builder compiled PDF/gammaUPC at the same time as Source/makefile, and
        did not switch between the real and the dummy library"""

        for path in ['Template/LO/Source/PDF/makefile', 'Template/NLO/Source/PDF/makefile',
                     'Template/LO/SubProcesses/makefile']:
            for line in open(pjoin(MG5DIR, path)):
                if line.startswith('\t'):  # recipe; -I.../gammaUPC (the .mod files) is fine
                    self.assertNotRegex(line, r'cd [^;&|]*gammaUPC', (path, line))
        # SubProcesses goes through Source/makefile
        text = open(pjoin(MG5DIR, 'Template/LO/SubProcesses/makefile')).read()
        self.assertIn('cd ../../Source && make ../lib/libgammaUPC.$(libext)', text)


class TestGammaUPCExporters(unittest.TestCase):

    def test_pdf_lines_upc_condition(self):
        """All gamma-UPC label families work in LO and physical NLO rows."""

        import madgraph.models.import_ufo as import_ufo
        import madgraph.core.base_objects as base_objects
        import madgraph.core.diagram_generation as diagram_generation
        import madgraph.core.helas_objects as helas_objects
        import madgraph.iolibs.export_v4 as export_v4
        import madgraph.iolibs.export_fks as export_fks

        model = import_ufo.import_model('sm')
        legs = base_objects.LegList([base_objects.Leg({'id': 22, 'state': False}),
                                     base_objects.Leg({'id': 22, 'state': False}),
                                     base_objects.Leg({'id': -13, 'state': True}),
                                     base_objects.Leg({'id': 13, 'state': True})])
        process = base_objects.Process({'legs': legs, 'model': model})
        me = helas_objects.HelasMatrixElement(diagram_generation.Amplitude(process))

        lo = export_v4.ProcessExporterFortranME().get_pdf_lines(me, 2)[2]
        nlo = export_fks.ProcessExporterFortranFKS().get_pdf_lines_mir(me, 2)[2]
        # Prefix checks include neutron-tagged labels, not only edff/chff.
        condition = ("ABS(LPP(1)).EQ.2.AND.ABS(LPP(2)).EQ.2.AND."
                     "(PDLABEL(1:2).EQ.'ed'.OR.PDLABEL(1:2).EQ.'ch')")
        self.assertIn('IF(' + condition + ')THEN', ''.join(lo.split()))
        # NLO rows can share one topology: only the selected physical photon
        # pair takes the correlated flux, all other rows retain ordinary PDFs.
        physical = ('FKS_ROW_PDG_D(NFKSPROCESS,1,FKS_ROW).EQ.22.AND.'
                    'FKS_ROW_PDG_D(NFKSPROCESS,2,FKS_ROW).EQ.22.AND.' + condition)
        compact_nlo = ''.join(nlo.replace('$', '').split())
        self.assertIn('IF(' + physical + ')THEN'
                      'FKS_PDF1=DSQRT(PHOTONPDFSQUARE(XBK(1),XBK(2)))'
                      'FKS_PDF2=FKS_PDF1ELSE'
                      'FKS_PDF_PDG1=FKS_ROW_PDG_D(NFKSPROCESS,1,FKS_ROW)', compact_nlo)
        for lines in [lo, nlo]:
            self.assertIn('PHOTONPDFSQUARE(XBK(1),XBK(2))', lines)


class TestGammaUPCFortran(unittest.TestCase):
    """compile the gamma-UPC library (a few seconds) and test it directly"""

    gammaupc = pjoin(MG5DIR, 'Template', 'Common', 'Source', 'PDF', 'gammaUPC')
    modules = ['tbessk', 'tbessj', 'elliptic_integral', 'nielsen_generalized_polylog',
               'photoabsorption', 'nintlib', 'interpolation', 'fmin_module',
               'OpticalGlauber_Geometry', 'ElasticPhotonPhotonFlux']

    label_driver = """
      program check_labels
      USE ElasticPhotonPhotonFlux
      implicit none
      character*7 label
      integer ios
      do
         read(*,'(a)',iostat=ios) label
         if(ios.ne.0) exit
         call set_gammaUPC_label(label)
         write(*,'(a7,1x,l1,1x,f4.1,2i3)') label,
     $        USE_CHARGEFORMFACTOR4PHOTON, NEUTRON_XSIGMA, neutron_tagging
      enddo
      end
"""

    # P(in1,in2) for Pb208+Pb208 at 5.02 TeV, impact parameter b
    pbreak_driver = """
program check_pbreak
  USE ElasticPhotonPhotonFlux
  implicit none
  include 'run90.inc'
  character(len=8)::arg
  integer::i,j,ib
  real(kind(1d0))::p(-2:4,-2:4),b,bfm(3)=(/15d0,25d0,50d0/)
  nb_proton=(/82,82/); nb_neutron=(/126,126/)
  ebeamMG5=(/522080d0,522080d0/); lpp=(/2,2/)
  call get_command_argument(1,arg)
  read(arg,*) NEUTRON_XSIGMA
  call get_command_argument(2,arg)
  if(len_trim(arg).gt.0)then
     read(arg,*) j
     b=Pbreak_AB_WoodsSaxon(0,j,15d0/0.1973d0)
     write(*,*) 'P', b
     stop
  endif
  do ib=1,3
     b=bfm(ib)/0.1973d0
     do i=-2,4
        do j=-2,4
           p(i,j)=Pbreak_AB_WoodsSaxon(i,j,b)
        enddo
     enddo
     write(*,'(a,49es24.15)') 'P', ((p(i,j),j=-2,4),i=-2,4)
  enddo
end program check_pbreak
"""

    # calls the routine of gammaUPC_dummy.f selected on stdin
    dummy_driver = """
      program check_dummy
      implicit none
      integer which
      double precision photonpdfsquare,RA,lum
      external photonpdfsquare
      read(*,*) which
      if(which.eq.1) then
         lum = photonpdfsquare(0.1d0,0.1d0)
         write(*,*) lum
      else
         call Get_nucleus_RA(82,126,RA)
      endif
      end
"""

    # Woods-Saxon T_B of beam B (args: nucleus A, nucleus B) from its grid
    # (IMETH=2) and from the direct integration (IMETH=0), after beam A made
    # its grid (IMETH=1); grids in memory, at s = 0, R_B/4, ..., 2 R_B
    tahat_driver = """
program check_tahat
  USE OpticalGlauber_Geometry
  implicit none
  character(len=7)::nameA,nameB
  real(kind(1d0))::A1,Z1,R1,aa1,w1,A2,Z2,R2,aa2,w2,t,tb,s
  integer::i
  call get_command_argument(1,nameA)
  call get_command_argument(2,nameB)
  call GetNuclearInfo(nameA,A1,Z1,R1,aa1,w1)
  call GetNuclearInfo(nameB,A2,Z2,R2,aa2,w2)
  t=TAhat_WoodsSaxon(0d0,0d0,R1,w1,aa1,A1,1,.FALSE.)
  do i=0,8
     s=0.25d0*i*R2
     tb=TAhat_WoodsSaxon(s,0d0,R2,w2,aa2,A2,2,.FALSE.)
     t=TAhat_WoodsSaxon(s,0d0,R2,w2,aa2,A2,0)
     write(*,'(a,3es24.15)') 'T', s, tb, t
  enddo
end program check_tahat
"""

    @classmethod
    def setUpClass(cls):
        cls.fc = misc.which('gfortran')
        if not cls.fc:
            raise unittest.SkipTest('gfortran not available')
        cls.tmpdir = tempfile.mkdtemp(prefix='upc_fortran')
        src = pjoin(cls.tmpdir, 'gammaUPC')
        os.mkdir(src)
        for name in os.listdir(cls.gammaupc):
            if name.endswith(('.f90', '.f', '.inc')) and name != 'test.f90':
                shutil.copy(pjoin(cls.gammaupc, name), src)
        # photonpdfsquare.f includes '../pdf.inc'
        shutil.copy(pjoin(MG5DIR, 'Template', 'NLO', 'Source', 'pdf.inc'), cls.tmpdir)
        for mod in cls.modules:
            cls.compile(src, ['-c', '%s.f90' % mod])
        cls.compile(src, ['-ffixed-line-length-132', '-c', 'photonpdfsquare.f'])
        objects = ['%s.o' % m for m in cls.modules] + ['photonpdfsquare.o']
        with open(pjoin(src, 'check_labels.f'), 'w') as fsock:
            fsock.write(cls.label_driver)
        with open(pjoin(src, 'check_pbreak.f90'), 'w') as fsock:
            fsock.write(cls.pbreak_driver)
        cls.compile(src, ['-ffixed-line-length-132', '-o', 'check_labels', 'check_labels.f'] + objects)
        cls.compile(src, ['-o', 'check_pbreak', 'check_pbreak.f90'] + objects)
        with open(pjoin(src, 'check_tahat.f90'), 'w') as fsock:
            fsock.write(cls.tahat_driver)
        cls.compile(src, ['-o', 'check_tahat', 'check_tahat.f90'] + objects)
        with open(pjoin(src, 'check_dummy.f'), 'w') as fsock:
            fsock.write(cls.dummy_driver)
        cls.compile(src, ['-o', 'check_dummy', 'check_dummy.f', 'gammaUPC_dummy.f'])
        cls.src = src

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, 'tmpdir', None):
            shutil.rmtree(cls.tmpdir)

    @classmethod
    def compile(cls, cwd, args):
        out = subprocess.run([cls.fc, '-O'] + args, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        if out.returncode:
            raise Exception('compilation failed: %s\n%s' % (' '.join(args), out.stdout))

    def run_exe(self, exe, args=(), stdin=''):
        return subprocess.run([pjoin(self.src, exe)] + list(args), input=stdin, cwd=self.src,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_photonpdfsquare_label_parser(self):
        """set_gammaUPC_label decodes the 300 labels and stops on others"""

        out = self.run_exe('check_labels', stdin='\n'.join(bannermod.UPC_LABELS) + '\n')
        self.assertEqual(out.returncode, 0, out.stdout)
        result = {}
        for line in out.stdout.split('\n'):
            fields = line.split()
            if len(fields) == 5 and bannermod.is_upc_label(fields[0]):
                result[fields[0]] = (fields[1] == 'T', float(fields[2]), int(fields[3]), int(fields[4]))
        self.assertEqual(set(result), set(bannermod.UPC_LABELS))
        for label, got in result.items():
            tags = (-2, -2) if label[3] == 'f' else (TAG_CODE[label[3]], TAG_CODE[label[5]])
            expect = (label[:2] == 'ch', {'f': 0., 'p': 1., 'm': -1.}[label[2]]) + tags
            self.assertEqual(got, expect, label)

        for label in ['edfq1n', 'edg', 'edf1n2x', 'xyff', 'edf1n2', 'edff1', 'edf5n0n']:
            out = self.run_exe('check_labels', stdin=label + '\n')
            self.assertEqual(out.returncode, 2, (label, out.stdout))
            self.assertIn('unknown gamma-UPC pdlabel', out.stdout)

    def test_dummy_stops_with_error(self):
        """the dummy library (linked when no gamma-UPC pdlabel is used) stops
        with a non-zero exit status: a text code ('stop "gamma-UPC 1"') exits
        with status 0, which would make a wrongly linked job look successful"""

        for which in [1, 2]:
            out = self.run_exe('check_dummy', stdin='%i\n' % which)
            self.assertEqual(out.returncode, which, out.stdout)
            self.assertIn('gamma-UPC dummy linked', out.stdout)

    def test_error_stop_exit_status(self):
        """an error inside gamma-UPC exits with status 1 (a bare STOP exits
        with 0); in2=5 is out of range in Pbreak_AB_WoodsSaxon"""

        out = self.run_exe('check_pbreak', ['0', '5'])
        self.assertEqual(out.returncode, 1, out.stdout)
        self.assertIn('ERROR: only the following options for in2', out.stdout)
        out = self.run_exe('check_pbreak', ['0', '-2'])
        self.assertEqual(out.returncode, 0, out.stdout)

    def test_no_status0_stop(self):
        """every STOP of the gamma-UPC sources follows an error, so it must
        give a non-zero exit status: no bare STOP and no text stop code (both
        exit with 0 with gfortran)"""

        stop = re.compile(r'(?i)(?:^|\))\s*stop\b(.*)$')
        found = 0
        for name in sorted(os.listdir(self.gammaupc)):
            if not name.endswith(('.f90', '.f')):
                continue
            for i, line in enumerate(open(pjoin(self.gammaupc, name)), 1):
                if name.endswith('.f') and line[:1] in 'cC*!':
                    continue
                code = line.split('!')[0].strip()
                if re.search(r'["\']', code):  # in a string, not a statement
                    code = re.sub(r'"[^"]*"|\'[^\']*\'', '', code)
                m = stop.search(code)
                if not m:
                    continue
                found += 1
                self.assertRegex(m.group(1).strip(), r'^[1-9][0-9]*$', '%s:%i: %s' % (name, i, line.strip()))
        self.assertGreater(found, 200)

    def test_pbreak_sum_rules(self):
        """break-up probabilities of Pb208+Pb208: 0n+Xn=1 per nucleus, the four
        0n/Xn classes sum to one, P(y,z)=P(y,in)P(in,z), sum_k P(kn) < P(Xn);
        P(y,in) used to stop (in2=-2 rejected). Central and +-1 sigma."""

        X, Z0, I = -1, 0, -2
        for xsigma in ['0', '1', '-1']:
            out = self.run_exe('check_pbreak', [xsigma])
            self.assertEqual(out.returncode, 0, out.stdout)
            rows = [l.split()[1:] for l in out.stdout.split('\n') if l.startswith('P ')]
            self.assertEqual(len(rows), 3, out.stdout)
            for row in rows:
                v = [float(x) for x in row]
                P = lambda i, j: v[(i + 2) * 7 + (j + 2)]
                self.assertEqual(P(I, I), 1.)
                self.assertAlmostEqual(P(Z0, I) + P(X, I), 1., places=12)
                self.assertAlmostEqual(P(I, Z0) + P(I, X), 1., places=12)
                self.assertAlmostEqual(P(Z0, Z0) + P(Z0, X) + P(X, Z0) + P(X, X), 1., places=12)
                for y in range(-1, 5):
                    for z in range(-1, 5):
                        self.assertAlmostEqual(P(y, z), P(y, I) * P(I, z), places=14)
                    self.assertAlmostEqual(P(y, I), P(I, y), places=14)  # symmetric beams
                    self.assertGreater(P(y, I), 0.)
                self.assertLess(sum(P(k, I) for k in range(1, 5)), P(X, I))

    def test_woods_saxon_beam_b_grid(self):
        """TAhat_WoodsSaxon with IMETH=2 interpolates the grid of beam B, which
        can be another nucleus than beam A: it agrees with the direct
        integration (IMETH=0) up to the spline error. It used to interpolate
        the grid of beam A, which was only right for identical beams."""

        for beams in [('Pb208', 'O16'), ('O16', 'Pb208'), ('Pb208', 'Pb208')]:
            out = self.run_exe('check_tahat', beams)
            self.assertEqual(out.returncode, 0, out.stdout)
            rows = [[float(x) for x in l.split()[1:]] for l in out.stdout.split('\n')
                    if l.startswith('T ')]
            self.assertEqual(len(rows), 9, out.stdout)
            for s, grid, direct in rows:
                self.assertGreater(direct, 0.)
                self.assertLess(abs(grid / direct - 1.), 1e-3, (beams, s, grid, direct))


class TestGammaUPCMG7RunCard(unittest.TestCase):
    """beam.upc_flux of the mg7 run_card.toml: madevent 'set' translation,
    checks and the run_card.dat conversion"""

    def ion_card(self, label='chff', ion=PB208):
        card = bannermod.RunCardMG7()
        for name, value in (('lpp', '2'), ('pdlabel', label), ('nb_proton', ion[0]),
                            ('nb_neutron', ion[1]), ('ebeam', '522080')):
            card.set_lo_beam_param(name, str(value))
        return card

    def test_set_translation(self):
        """lpp 2 + a gamma-UPC pdlabel + nb_proton/nb_neutron give upc_flux and
        the ions, written to (and read back from) the card; any other pdlabel
        switches gamma-UPC off"""
        card = self.ion_card('chf0n0n')
        card.check_validity()
        self.assertEqual(card['beam']['upc_flux'], 'chf0n0n')
        self.assertEqual(card.upc_ions(), (PB208, PB208))
        self.assertFalse(card['beam']['leptonic'])
        tmpdir = tempfile.mkdtemp(prefix='upc_mg7card')
        try:
            path = pjoin(tmpdir, 'run_card.toml')
            card.write(path)
            again = bannermod.RunCardMG7(path)
            self.assertEqual(again['beam']['upc_flux'], 'chf0n0n')
            self.assertEqual(again.upc_ions(), (PB208, PB208))
        finally:
            shutil.rmtree(tmpdir)
        # madevent's view of the run (legacy keys)
        self.assertEqual(card['lpp1'], 2)
        self.assertEqual(card['pdlabel'], 'chf0n0n')
        self.assertEqual((card['nb_proton2'], card['nb_neutron2']), PB208)

    def test_set_leave_upc(self):
        """lpp 2 alone is gamma-UPC (ChFF), never the proton PDFs; another
        pdlabel or an lhaid (madevent's EPA photon) is refused while lpp = 2;
        another lpp leaves gamma-UPC and resets the ions"""
        card = bannermod.RunCardMG7()
        card.set_lo_beam_param('lpp', '2')
        self.assertEqual(card['beam']['upc_flux'], 'chff')
        self.assertFalse(card['beam']['leptonic'])
        card = self.ion_card('chf0n0n')
        for name, value in (('pdlabel', 'nn23lo1'), ('lhaid', '331700'),
                            ('pdlabel', 'none')):
            with self.assertRaises(bannermod.InvalidRunCard):
                card.set_lo_beam_param(name, value)
            self.assertEqual(card['beam']['upc_flux'], 'chf0n0n')
        card.set_lo_beam_param('lpp', '1')
        self.assertEqual(card['beam']['upc_flux'], '')
        self.assertEqual(card.upc_ions(), (PROTON, PROTON))
        self.assertFalse(card['beam']['leptonic'])
        self.assertEqual(card['lpp1'], 1)
        card.check_validity()
        card.set_lo_beam_param('pdlabel', 'nn23lo1')

    def test_validity(self):
        """invalid labels, unavailable neutron tags, ions without upc_flux and
        upc_flux with a dressed-lepton density are refused"""
        card = self.ion_card('chf0n0n', ion=(92, 146))
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()
        card = self.ion_card('chf4n4n', ion=O16)
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()
        self.ion_card('chf2n2n', ion=O16).check_validity()
        card = bannermod.RunCardMG7()
        card.set('beam.upc_flux', 'chff0n0n', user=True)  # 8 characters
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()
        card = bannermod.RunCardMG7()
        card.set('beam.nb_proton1', 82, user=True)
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()
        card = self.ion_card()
        card.set('beam.lepton_density', 'isronlyll', user=True)
        with self.assertRaises(bannermod.InvalidRunCard):
            card.check_validity()

    def test_from_LO(self):
        """a madevent gamma-UPC run_card converts without dropped settings"""
        lo = upc_card(bannermod.RunCardLO, 'edff', beam1=AU197, beam2=PROTON)
        mg7, dropped = bannermod.RunCardMG7.from_LO(lo, warn=False)
        self.assertEqual(mg7['beam']['upc_flux'], 'edff')
        self.assertEqual(mg7.upc_ions(), (AU197, PROTON))
        self.assertEqual(dropped, [])


class TestGammaUPCMG7Luminosity(unittest.TestCase):
    """madgraph/mg7/upc_luminosity.py: beams, table range, and the tabulation
    by Source/PDF/gammaUPC/upc_luminosity_table.f"""

    def test_beams(self):
        """per-nucleon energies and madevent's LHE beam ids"""
        from madgraph.mg7 import upc_luminosity as upc
        self.assertEqual(upc.nucleon_energies((522080., 4000.), (PB208, PROTON)),
                         (2510., 4000.))
        self.assertEqual(upc.lhe_beam_id(PROTON), 2212)
        self.assertEqual(upc.lhe_beam_id(PB208), 1000822080)
        self.assertEqual(upc.lhe_beam_id(O16), 1000080160)

    def test_table_xmin(self):
        """the table starts at gamma-UPC's 1e-8, or the decade below tau_min"""
        from madgraph.mg7 import upc_luminosity as upc
        self.assertEqual(upc.table_xmin(1e-4), 1e-8)
        self.assertAlmostEqual(upc.table_xmin(3e-10) / 1e-10, 1.)
        self.assertAlmostEqual(upc.table_xmin(0.) / 1e-10, 1.)

    def test_tabulation(self):
        """a pp table: lhagrid1 layout (x1 knots, x2 knots, pid 22, x2 fastest),
        symmetric for identical beams, finite and non-negative, and cached"""
        if not misc.which('gfortran'):
            raise unittest.SkipTest('gfortran not available')
        from madgraph.mg7 import upc_luminosity as upc
        tmpdir = tempfile.mkdtemp(prefix='upc_table')
        try:
            pdf_dir = pjoin(MG5DIR, 'Template', 'Common', 'Source', 'PDF')
            gamma_dir = pjoin(tmpdir, 'PDF', 'gammaUPC')
            shutil.copytree(pjoin(pdf_dir, 'gammaUPC'), gamma_dir)
            shutil.copy(pjoin(pdf_dir, 'pdf.inc'), pjoin(tmpdir, 'PDF'))
            args = (gamma_dir, 'chff', (PROTON, PROTON), (6500., 6500.), 1e-2)
            path = upc.tabulate(*args, knots=4)
            with open(path) as fsock:
                lines = [l for l in fsock if not l.startswith(('#', 'PdfType', 'Format'))]
            self.assertEqual(lines[0].strip(), '---')
            xs = [float(v) for v in lines[1].split()]
            self.assertEqual(xs, [float(v) for v in lines[2].split()])
            self.assertEqual(len(xs), 9)
            self.assertAlmostEqual(xs[0], 1e-2)
            self.assertEqual(xs[-1], 1.)
            self.assertEqual(lines[3].strip(), '22')
            values = [float(l) for l in lines[4:4 + len(xs) ** 2]]
            self.assertEqual(lines[4 + len(xs) ** 2].strip(), '---')
            n = len(xs)
            for i in range(n):
                for j in range(n):
                    v = values[i * n + j]
                    self.assertTrue(v >= 0. and v == v, v)
                    self.assertAlmostEqual(v, values[j * n + i], delta=1e-10 * max(v, 1e-30))
            self.assertGreater(values[0], 0.)
            mtime = os.path.getmtime(path)
            self.assertEqual(upc.tabulate(*args, knots=4), path)
            self.assertEqual(os.path.getmtime(path), mtime)
        finally:
            shutil.rmtree(tmpdir)

    def test_parallel_tabulation(self):
        """jobs tabulating the same table at once wait for each other: one
        compilation, one table, no temporary file left behind"""
        if not misc.which('gfortran'):
            raise unittest.SkipTest('gfortran not available')
        import threading
        from madgraph.mg7 import upc_luminosity as upc
        tmpdir = tempfile.mkdtemp(prefix='upc_table')
        try:
            pdf_dir = pjoin(MG5DIR, 'Template', 'Common', 'Source', 'PDF')
            gamma_dir = pjoin(tmpdir, 'PDF', 'gammaUPC')
            shutil.copytree(pjoin(pdf_dir, 'gammaUPC'), gamma_dir)
            shutil.copy(pjoin(pdf_dir, 'pdf.inc'), pjoin(tmpdir, 'PDF'))
            args = (gamma_dir, 'chff', (PROTON, PROTON), (6500., 6500.), 1e-2)
            paths, errors = [], []

            def job():
                try:
                    paths.append(upc.tabulate(*args, knots=2))
                except Exception as error:  # reported by the main thread
                    errors.append(error)
            threads = [threading.Thread(target=job) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(set(paths)), 1)
            tables = os.listdir(pjoin(gamma_dir, 'tables'))
            self.assertEqual([t for t in tables if t.endswith('.tmp')], [])
            self.assertEqual(len([t for t in tables if t.endswith('.dat')]), 1)
            # a changed pdf.inc makes another table (and rebuilds the driver)
            with open(pjoin(tmpdir, 'PDF', 'pdf.inc'), 'a') as fsock:
                fsock.write('c touched\n')
            self.assertNotEqual(upc.table_path(*args, knots=2), paths[0])
        finally:
            shutil.rmtree(tmpdir)


class TestGammaUPCMG7Subprocess(unittest.TestCase):
    """a gamma-UPC run refuses the subprocesses with another incoming parton"""

    def test_non_photon_incoming(self):
        try:
            from madgraph.mg7.subprocess_madmatrix import MadgraphSubprocess
        except ImportError as error:
            raise unittest.SkipTest('mg7 not importable: %s' % error)
        import types
        photons = types.SimpleNamespace(
            meta={'incoming': [22, 22], 'outgoing': [15, -15],
                  'flavors': [{'options': [[22, 22, 15, -15]]}]},
            unmerged_meta=None)
        self.assertEqual(MadgraphSubprocess.non_photon_incoming(photons), [])
        quarks = types.SimpleNamespace(
            meta={'incoming': [2, -2], 'outgoing': [13, -13],
                  'flavors': [{'options': [[2, -2, 13, -13], [-2, 2, 13, -13],
                                           [22, 22, 13, -13]]}]},
            unmerged_meta=None)
        self.assertEqual(MadgraphSubprocess.non_photon_incoming(quarks), [-2, 2])
