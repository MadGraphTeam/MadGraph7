"""The couplings of the C++ virtual's bridge (madmatrix/loop_couplings.py). Their values are
checked against MadLoop's by tests/input_files/loop_virtual_harness.py (its 'couplings' line)."""

import re
import unittest

import madgraph.models.import_ufo as import_ufo
from madmatrix import loop_couplings


class TestLoopCouplings(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model('loop_sm', prefix=True)

    def write(self, couplings, parameters, zero_widths=()):
        text, externals, extra_scale = loop_couplings.write_loop_couplings(
            self.model, 'test', couplings, parameters, zero_widths)
        self.assertIsNone(extra_scale)
        return text, externals

    def test_split_by_scale(self):
        """An EW coupling is a constant of the model, a UV counterterm coupling (alpha_s and MU_R)
        is computed for each event, and the strong coupling and scale are not read from the card"""
        uv = next(c.name for key, cs in self.model['couplings'].items() if 'MU_R' in key for c in cs)
        ew = next(c.name for key, cs in self.model['couplings'].items() if key == ('aEWM1',) for c in cs)
        text, externals = self.write([ew, uv], ['mdl_MT', 'mdl_WT'])
        independent, event = text.split('static void event(')
        self.assertIn('m.%s = ' % ew, independent)
        self.assertIn('const Cx<R> %s = ' % uv, event)
        self.assertIn('couplings[0] = toComplex( m.%s );' % ew, event)
        self.assertIn('couplings[1] = toComplex( %s );' % uv, event)
        self.assertNotIn('aS', externals)
        self.assertNotIn('MU_R', externals)
        self.assertIn('mdl_MT', externals)

    def test_zero_widths(self):
        """The width of an external particle that the run compiles as zero is zero, whatever the card"""
        text, externals = self.write([], ['mdl_WT', 'mdl_WZ'], zero_widths=['mdl_WT', 'ZERO'])
        index = externals.index('mdl_WT')
        self.assertIn('m.mdl_WT = R( 0. ); // compiled as zero', text)
        self.assertNotIn('external[%d]' % index, text)
        self.assertIn('m.mdl_WZ = R( external[%d] );' % externals.index('mdl_WZ'), text)

    def test_constants_are_of_r(self):
        """Every constant of the expressions is an R, so that double-double keeps its precision"""
        couplings = [c.name for cs in self.model['couplings'].values() for c in cs]
        text, _ = self.write(couplings, [])
        body = text.split('struct LoopCouplings_test', 1)[1]
        for line in body.split('\n'):
            if ' = ' not in line or line.strip().startswith('//') or 'static constexpr' in line:
                continue
            bare = re.findall(r'(?<![\w.(])(\d+\.\d*)(?![\w.])', re.sub(r'R\( [^)]* \)', '', line))
            self.assertEqual(bare, [], line)

    def test_card_places_and_event_inputs(self):
        """The card's block and codes of each external parameter, then of aS and MU_R; an event takes
        G, aS and MU_R (MadLoop's G and AS, which its rescue promotes); the EW reference is aEWM1's"""
        text, externals = self.write([], ['mdl_MT', 'mdl_WT'])
        card = re.search(r'static constexpr CardEntry card\[(\d+)\] = \{ (.*) \};', text)
        self.assertEqual(int(card.group(1)), len(externals) + 2)
        nan = 'std::numeric_limits<double>::quiet_NaN()'
        self.assertTrue(card.group(2).endswith('{ "sminputs", 1, { 3, 0 }, %s }, { "loop", 1, { 1, 0 }, %s }' % (nan, nan)),
                        card.group(2))
        self.assertIn('{ "mass", 1, { 6, 0 }, 173.0 }', card.group(2))
        self.assertIn('const R& G, [[maybe_unused]] const R& aS, [[maybe_unused]] const R& MU_R, [[maybe_unused]] const R& MU_EXTRA, [[maybe_unused]] const double* running, Cx<R>* couplings', text)
        self.assertNotIn('G * G', text)
        self.assertIn('m.ew_reference = sqrt( R( 4. ) * pi<R>() / fabs( toReal( m.aEWM1 ) ) );', text)
        self.assertIn('static constexpr bool parameters_per_event = false;', text)
        self.assertIn('typedef LoopCouplings_test LoopCouplingsOfProcess;', text)

    def test_card_entry_fallback(self):
        """A card without an entry gives the model's value, as the Fortran's reader and the tree
        libraries' Parameters.cc do (a param card without DECAY 23): the WZ of loop_sm"""
        text, externals = self.write([], ['mdl_WZ'])
        self.assertIn('mdl_WZ', externals)
        self.assertIn('{ "decay", 1, { 23, 0 }, 2.441404 }', text)

    def test_parser_after_another_parser(self):
        """The cached parser reads with its own lexer, whatever parser was built since: an ALOHA
        parser built between two outputs (complex-mass scheme, another model) left the second
        with ALOHA's tokens ('mdl_G_UVt_FIN_ calls cond', 'Syntax error at =')"""
        import aloha.aloha_parsers as aloha_parsers
        loop_couplings.cpp.cache_clear()
        first = loop_couplings.cpp('cond(MT, 1., 2.) + (x if MT > 0 else y)')
        aloha_parsers.ALOHAExpressionParser()
        loop_couplings.cpp.cache_clear()
        self.assertEqual(loop_couplings.cpp('cond(MT, 1., 2.) + (x if MT > 0 else y)'), first)
        self.assertIn('COND(', first)
        self.assertIn('condif(', first)

    def test_unknown_coupling(self):
        with self.assertRaises(loop_couplings.LoopCouplingsError):
            self.write(['NOT_A_COUPLING'], [])


if __name__ == '__main__':
    unittest.main()
