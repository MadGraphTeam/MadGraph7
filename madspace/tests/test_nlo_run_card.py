"""The settings of the run card the NLO drivers refuse (check_run_card of
madgraph/mg7/nlo/core.py) rather than ignore: cuts by PDG code, functions of
the user (custom_fcts), more than one dynamical scale choice or PDF set,
beams of different energies for scattering, another frame of the matrix
elements and PineAPPL grids. The processes the drivers refuse with dressed
leptons (check_dressed): incoming photons and emission from the initial
state. The number of incoming particles of an output from its
proc_characteristics. The accuracy of an MC@NLO run from req_acc and the number
of events (event_accuracy of madgraph/mg7/nlo/mcatnlo.py). The cuts of the Born
for the bound on s_hat and for the mappings of the n-body part (born_cuts).
"""

import json
import os

import pytest
from madgraph.mg7.nlo.core import (
    born_cuts,
    check_dressed,
    check_run_card,
    incoming_count,
)
from madgraph.mg7.nlo.mcatnlo import event_accuracy

BASE = dict(
    ickkw=0,
    lpp1=1,
    lpp2=1,
    pdlabel="nn23nlo",
    pdfscheme=0,
    dynamical_scale_choice=[-1],
    lhaid=[244600],
    pt_min_pdg={},
    pt_max_pdg={},
    mxx_min_pdg={},
    custom_fcts=[],
    ebeam1=6500.0,
    ebeam2=6500.0,
)


# the same settings as the text of the card, as the references keep them
TEXT = dict(
    BASE,
    dynamical_scale_choice="-1",
    lhaid="244600",
    pt_min_pdg="{}",
    pt_max_pdg="{}",
    mxx_min_pdg="{}",
    custom_fcts="",
)


@pytest.mark.parametrize("base", [BASE, TEXT], ids=["values", "text"])
def test_defaults(base):
    """The defaults of the run card pass, also with an empty name in
    custom_fcts and the type entry of a dictionary."""
    check_run_card(base)
    check_run_card({**BASE, "custom_fcts": [""], "pt_min_pdg": {"__type__": 0.0}})


@pytest.mark.parametrize("key", ["pt_min_pdg", "pt_max_pdg", "mxx_min_pdg"])
@pytest.mark.parametrize("value", [{6: 100.0}, "{6: 100.0}", "{'6': 100.0}"])
def test_cuts_by_pdg(key, value):
    with pytest.raises(NotImplementedError, match=key):
        check_run_card({**BASE, key: value})


@pytest.mark.parametrize("value", [["cuts.f"], "cuts.f"])
def test_functions_of_the_user(value):
    with pytest.raises(NotImplementedError, match="custom_fcts"):
        check_run_card({**BASE, "custom_fcts": value})


@pytest.mark.parametrize(
    "key, value",
    [
        ("dynamical_scale_choice", [-1, 1]),
        ("dynamical_scale_choice", "-1, 1"),
        ("lhaid", [244600, 331700]),
        ("lhaid", "244600,331700"),
    ],
)
def test_lists(key, value):
    with pytest.raises(NotImplementedError, match=key):
        check_run_card({**BASE, key: value})


def test_beam_energies():
    """Beams of different energies are refused for scattering, not for a
    decay, whose beams enter nothing."""
    unequal = {**BASE, "ebeam1": 6500.0, "ebeam2": 2560.0}
    with pytest.raises(NotImplementedError, match="different energies"):
        check_run_card(unequal)
    check_run_card(unequal, incoming=1)


def test_incoming_count(tmp_path):
    """ninitial of SubProcesses/proc_characteristics, 2 without the file."""
    assert incoming_count(str(tmp_path)) == 2
    os.makedirs(tmp_path / "SubProcesses")
    with open(tmp_path / "SubProcesses" / "proc_characteristics", "w") as f:
        f.write("  ninitial = 1 \n  nexternal = 3\n")
    assert incoming_count(str(tmp_path)) == 1


@pytest.mark.parametrize("value", [[1, 3], "1,3", "[1, 2, 3]"])
def test_matrix_element_frame(value):
    check_run_card(dict(BASE, me_frame=[1, 2]))
    check_run_card(dict(BASE, me_frame="1, 2"))
    with pytest.raises(NotImplementedError, match="me_frame"):
        check_run_card(dict(BASE, me_frame=value))


@pytest.mark.parametrize("value", [True, "True", ".true."])
def test_pineappl(value):
    check_run_card(dict(BASE, pineappl="False"))
    with pytest.raises(NotImplementedError, match="PineAPPL"):
        check_run_card(dict(BASE, pineappl=value))


def dressed_output(tmp_path, born, reals, emitters):
    """A subprocess directory with the fks_configurations.json of a Born, its
    real flavors and the emitters j_fks (from 1) of its configurations."""
    configurations = dict(
        nincoming=2,
        born_flavors=[born],
        real_flavors=[reals],
        configurations=[dict(i_fks=len(born) + 1, j_fks=j) for j in emitters],
    )
    with open(tmp_path / "fks_configurations.json", "w") as stream:
        json.dump(configurations, stream)
    return str(tmp_path)


def test_dressed(tmp_path):
    """With dressed leptons a run takes the leptons of the beams with final
    emitters (e+ e- > t t~ [QCD]), and refuses incoming photons (which MadFKS
    takes with photons_from_lepton, with it off neither does) and emitters
    among the incoming leptons (e+ e- > mu+ mu- [QED])."""
    card = dict(BASE, lpp1=-3, lpp2=3, pdlabel="isronlyll")
    ttx = dressed_output(tmp_path, [-11, 11, 6, -6], [[-11, 11, 6, -6, 21]], [3, 4])
    check_dressed(ttx, card)
    check_dressed(ttx, dict(card, lpp1=1, lpp2=1))
    photon = dressed_output(tmp_path, [-11, 11, 13, -13], [[22, 11, 13, -13, 11]], [3])
    with pytest.raises(NotImplementedError, match="incoming 22"):
        check_dressed(photon, card)
    check_dressed(photon, dict(card, photons_from_lepton=False))
    # protons have their photons in their densities
    check_dressed(photon, dict(card, lpp1=1, lpp2=1))
    isr = dressed_output(tmp_path, [-11, 11, 13, -13], [[-11, 11, 13, -13, 22]], [1, 3])
    with pytest.raises(NotImplementedError, match="initial state"):
        check_dressed(isr, card)


def test_event_accuracy():
    """req_acc of the run card as the run interface of MG5aMC takes it: a
    positive value as it is, -1 as 1 / sqrt(events), 1e-3 above a million
    events. It refuses the values MG5aMC refuses, and -1 without events."""
    assert event_accuracy(0.003, 30000) == 0.003
    assert event_accuracy(0.003, 0) == 0.003
    assert event_accuracy(-1.0, 10000) == pytest.approx(0.01)
    assert event_accuracy(-1.0, 30000) == pytest.approx(30000**-0.5)
    assert event_accuracy(-1.0, 4000000) == 1e-3
    for req_acc, events in ((0.0, 100), (1.5, 100), (-1.0, 0)):
        with pytest.raises(ValueError, match="req_acc"):
            event_accuracy(req_acc, events)


CUTS = dict(
    ptj=20.0,
    jetradius=0.4,
    ptl=10.0,
    mll_sf=30.0,
    maxjetflavor=4,
    ptgmin=25.0,
    gamma_is_j=False,
)


def pairs(table):
    """The nonzero entries of a table of pairs by their indices."""
    n = len(table)
    return {(i, j): table[i][j] for i in range(n) for j in range(i) if table[i][j]}


def test_born_cuts_of_jets():
    """ptj for every jet of the mappings of the n-body part, also a single one,
    with jetradius between the pairs, and for two jets or more in the bound on
    s_hat."""
    one = [21, 21, 6, -6, 21]
    assert born_cuts(one, CUTS) is None
    cuts = born_cuts(one, CUTS, nbody=True)
    assert cuts.pt_min() == [0.0, 0.0, 20.0]
    assert pairs(cuts.dr_min()) == {}
    two = [21, 21, 6, -6, 21, 2]
    assert born_cuts(two, CUTS).pt_min() == [0.0, 0.0, 20.0, 20.0]
    assert pairs(born_cuts(two, CUTS).dr_min()) == {}
    cuts = born_cuts(two, CUTS, nbody=True)
    assert cuts.pt_min() == [0.0, 0.0, 20.0, 20.0]
    assert pairs(cuts.dr_min()) == {(3, 2): 0.4}
    assert born_cuts(two, dict(CUTS, ptj=0.0), nbody=True) is None


@pytest.mark.parametrize("flavors", [3, 4, 5])
def test_born_cuts_of_heavy_flavors(flavors):
    """The quarks up to maxjetflavor are jets."""
    cuts = born_cuts([2, -2, 4, -4, 5, -5, 21], dict(CUTS, maxjetflavor=flavors), True)
    c, b = (20.0 if flavors >= n else 0.0 for n in (4, 5))
    assert cuts.pt_min() == [c, c, b, b, 20.0]


def test_born_cuts_of_leptons():
    """mll_sf holds for the pairs of a lepton and its antilepton, not for those
    of the same sign."""
    for nbody in (False, True):
        cuts = born_cuts([2, -2, 11, -11, 11, -11], CUTS, nbody)
        assert cuts.pt_min() == [10.0] * 4
        mass = pairs(cuts.m_inv_min())
        assert mass == {(1, 0): 30.0, (2, 1): 30.0, (3, 0): 30.0, (3, 2): 30.0}


def test_born_cuts_of_photons():
    """The mappings have no cuts for a Born with photons, which can be
    recombined, the bound has those of the isolated photons."""
    pdgs = [2, -2, 11, -11, 22]
    assert born_cuts(pdgs, CUTS).pt_min() == [10.0, 10.0, 25.0]
    assert born_cuts(pdgs, CUTS, nbody=True) is None
