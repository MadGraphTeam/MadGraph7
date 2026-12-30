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
################################################################################
"""FP64 FKS pair currents of the NLO real-emission libraries (madmatrix/nlo_pair_fp64.py)."""

import os
import tempfile
import unittest

from madmatrix import nlo_pair_fp64

GLUON_PAIR = 'VVV1P0_1<W_ACCESS, CD_ACCESS>( aloha_obj[4], aloha_obj[5], COUPs[0], 1.0, 0., 0., aloha_obj[10] );'
MOTHERS = ['vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[5], +1, cFlavors[iflavor][5], aloha_obj[5], 5 );',
           'vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[4], +1, cFlavors[iflavor][4], aloha_obj[4], 4 ); '
           'MADMATRIX_FLV_LANES( aloha_obj[4], 4 );']

PREAMBLE = '#ifndef HelAmps_sm_H\n#define HelAmps_sm_H 1\nnamespace madmatrix\n{\n'

EXTERNAL = '''  template<class M_ACCESS, class W_ACCESS>
  __host__ __device__ INLINE void
  %(external)s( const fptype_momenta momenta[], const fptype_amp mass, const fptype_amp_sv nhel, const int nsv,
          const int flv, ALOHAOBJ & vc, const int ipar ) ALWAYS_INLINE;

  template<class M_ACCESS, class W_ACCESS>
  __host__ __device__ INLINE void
  %(external)s( const fptype_momenta momenta[], const fptype_amp mass, const fptype_amp_sv nhel, const int nsv,
          const int flv, ALOHAOBJ & vc, const int ipar )
  {
    cxtype_amp_sv* w = W_ACCESS::kernelAccess( vc.w );
    w[0] = cxmake( fpamp_of_mom( M_ACCESS::kernelAccessIp4IparConst( momenta, 0, ipar ) ), nhel );
  }
'''

CURRENT = '''
  template<class W_ACCESS, class C_ACCESS>
  __device__ void
  VVV1P0_1( const ALOHAOBJ  & V2,
            const ALOHAOBJ  & V3,
            const fptype allCOUP[],
            const fptype Ccoeff,
            const fptype_denom & dM1,
            const fptype_denom & dW1,
            ALOHAOBJ  & V1 )
  {
    const cxtype_sv COUP = C_ACCESS::kernelAccessConst( allCOUP );
    const fptype_denom_sv dP1[4] = { -V1.pvec[0], -V1.pvec[1], -V1.pvec[2], -V1.pvec[3] };
    const cxtype_amp_sv denom = %(denom)s;
  }
}
#endif // HelAmps_sm_H
'''

SUM2 = 'madmatrix::denom_sum2( Ccoeff, COUP, dP1, V2.pvec, V3.pvec, dM1, dW1, 1., 1., true )'


class TestNLOPairFP64(unittest.TestCase):

    def test_gated_call_takes_inputs_in_call_order(self):
        gated = nlo_pair_fp64.gated_call(GLUON_PAIR, MOTHERS, [5, 4], fd_project=True)
        self.assertTrue(gated.startswith('MADMATRIX_PAIR_FP64( 5, 4, '))
        self.assertTrue(gated.endswith(') ' + GLUON_PAIR))
        first = gated.index('if( !pair_externals.ready[4] ) { jij64::vxxxxx64<M_ACCESS>( momenta, 0., '
                            'jij64::widen( hel_sv[4] ), +1, cFlavors[iflavor][4], pair_externals.fill( 4 ), 4 ); '
                            'MADMATRIX_FLV_LANES( pair_externals.wf[4], 4 ); }')
        second = gated.index('if( !pair_externals.ready[5] ) { jij64::vxxxxx64<M_ACCESS>( momenta, 0., '
                             'jij64::widen( hel_sv[5] ), +1, cFlavors[iflavor][5], pair_externals.fill( 5 ), 5 ); '
                             'MADMATRIX_FLV_LANES( pair_externals.wf[5], 5 ); }')
        self.assertLess(first, second)
        self.assertIn('jij64::VVV1P0_164( pair_externals.wf[4], pair_externals.wf[5], '
                      'jij64::widen( CD_ACCESS::kernelAccessConst( COUPs[0] ) ), '
                      '1.0, 0., 0., jOut ); jij64::fd_project( jOut );', gated)
        self.assertIn('jij64::to_fp32( jOut, aloha_obj[10], W_ACCESS::kernelAccess( aloha_obj[10].w ) );', gated)

    def test_quark_current_has_no_projection(self):
        call = 'FFV1_1<W_ACCESS, CD_ACCESS>( aloha_obj[4], aloha_obj[5], COUPs[1], 1.0, 0., 0., aloha_obj[7] );'
        mothers = ['oxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[4], +1, cFlavors[iflavor][4], aloha_obj[4], 4 );',
                   MOTHERS[0]]
        self.assertNotIn('fd_project', nlo_pair_fp64.gated_call(call, mothers, [4, 5], fd_project=False))

    def test_unexpected_forms_are_not_gated(self):
        crossed = ['vxxxxx( momenta, +1 * xic[4], cFlavors[iflavor][4], aloha_obj[4], xperm[4] );', MOTHERS[0]]
        self.assertIsNone(nlo_pair_fp64.gated_call(GLUON_PAIR, crossed, [4, 5], fd_project=True))
        axial = [MOTHERS[0], 'vxxxxxr<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[4], +1, cFlavors[iflavor][4], '
                             'aloha_obj[4], 4 );']
        self.assertIsNone(nlo_pair_fp64.gated_call(GLUON_PAIR, axial, [4, 5], fd_project=True))

    def write_helamps(self, directory, denom):
        externals = ''.join(EXTERNAL % {'external': name} for name in nlo_pair_fp64.EXTERNALS)
        with open(os.path.join(directory, 'HelAmps_sm.h'), 'w') as stream:
            stream.write(PREAMBLE + externals + CURRENT % {'denom': denom})

    def test_routines_are_retyped_and_included(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_helamps(directory, SUM2)
            nlo_pair_fp64.write_routines(directory, ['VVV1P0_1'])
            with open(os.path.join(directory, nlo_pair_fp64.ROUTINES_HEADER)) as stream:
                routines = stream.read()
            with open(os.path.join(directory, 'HelAmps_sm.h')) as stream:
                helamps = stream.read()
        self.assertIn('const cxv denom = jij64::pair_denom( Ccoeff, COUP, dM1, dW1, V2.pvec, V3.pvec );', routines)
        self.assertIn('VVV1P0_164( const A64  & V2,', routines)
        self.assertIn('vxxxxx64( const double momenta[]', routines)
        self.assertNotIn('fptype', routines)
        self.assertNotIn('W_ACCESS', routines)
        self.assertTrue(helamps.endswith('#include "%s"\n\n#endif // HelAmps_sm_H\n' % nlo_pair_fp64.ROUTINES_HEADER))

    def test_unknown_denominator_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_helamps(directory, 'madmatrix::denom_custom( Ccoeff, COUP, dP1, dM1, dW1 )')
            with self.assertRaisesRegex(ValueError, 'denominator in VVV1P0_1'):
                nlo_pair_fp64.write_routines(directory, ['VVV1P0_1'])


if __name__ == '__main__':
    unittest.main()
