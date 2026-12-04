"""The toponium Fock states that MadGraph adds, when the model is loaded, to an
onia model (a UFO whose boundstates.py ships Fock states, e.g. sm_onia) that
has a top quark but no bound state of it.

They are the 18 n = 1 states of loop_sm_onia (branch onia_fks): field by field
the n = 1 bottomonium entries with b -> t (PDG 66x, 1066x, 2066x, 996xxxx),
LDME 1 GeV^(3+2L). Mass 345.2 GeV as in loop_sm_onia (the default onium_mass
of the onia card); the colour octets sit 0.2 GeV above, as the other octets of
sm_onia, which MadSpin's decays of an octet into its hadron need. The run sets
the top width to zero for them (export_v4.zero_constituent_widths): the
constituents are on shell in the NRQCD projection.

sm_onia itself is downloaded and not tracked by git: adding the states here
keeps it untouched, so a checkout that moves to another branch keeps a
working model.
"""

import os
import re

CONSTITUENTS = ['t', 't~']
MASS = 345.2
OCTET_MASS = 345.4
LDME = 1.0

# (pdg_code, name, spin = 2S+1, orbital, J, color, texname)
STATES = [
    (661, 'etat(1|1S01)', 1, 0, 0, 1, 'etat11S01'),
    (9961001, 'etat(1|1S08)', 1, 0, 0, 8, 'etat11S08'),
    (9960001, 'etat(1|3S18)', 3, 0, 1, 8, 'etat13S18'),
    (9966001, 'etat(1|1P18)', 1, 1, 1, 8, 'etat11P18'),
    (663, 'psit(1|3S11)', 3, 0, 1, 1, 'psit13S11'),
    (9961003, 'psit(1|1S08)', 1, 0, 0, 8, 'psit11S08'),
    (9960003, 'psit(1|3S18)', 3, 0, 1, 8, 'psit13S18'),
    (9963003, 'psit(1|3P08)', 3, 1, 0, 8, 'psit13P08'),
    (9964003, 'psit(1|3P18)', 3, 1, 1, 8, 'psit13P18'),
    (9965003, 'psit(1|3P28)', 3, 1, 2, 8, 'psit13P28'),
    (10663, 'ht(1|1P11)', 1, 1, 1, 1, 'ht11P11'),
    (9961013, 'ht(1|1S08)', 1, 0, 0, 8, 'ht11S08'),
    (10661, 'chit0(1|3P01)', 3, 1, 0, 1, 'chit013P01'),
    (9960011, 'chit0(1|3S18)', 3, 0, 1, 8, 'chit013S18'),
    (20663, 'chit1(1|3P11)', 3, 1, 1, 1, 'chit113P11'),
    (9960023, 'chit1(1|3S18)', 3, 0, 1, 8, 'chit113S18'),
    (665, 'chit2(1|3P21)', 3, 1, 2, 1, 'chit213P21'),
    (9960005, 'chit2(1|3S18)', 3, 0, 1, 8, 'chit213S18'),
]

PDG_CODES = frozenset(state[0] for state in STATES)

_TOP = re.compile(r"Particle\s*\(\s*pdg_code\s*=\s*6\s*,\s*name\s*=\s*'t'\s*,"
                  r"\s*antiname\s*=\s*'t~'")


def has_top(ufo_path):
    """True if the UFO directory defines the top quark (pdg 6, 't'/'t~')."""
    try:
        with open(os.path.join(ufo_path, 'particles.py')) as fsock:
            return bool(_TOP.search(fsock.read()))
    except (IOError, OSError):
        return False


def missing_states(boundstate_class, states, ufo_path):
    """The toponium Fock states to add to `states` (the Boundstate objects of
    a UFO's boundstates.py), as objects of `boundstate_class` (that UFO's
    object_library.Boundstate): all 18 when the model ships Fock states, has
    the top quark and has no bound state of tops nor any of these PDG codes,
    none otherwise."""
    if not states or boundstate_class is None or not has_top(ufo_path):
        return []
    for state in states:
        particles = [str(p).lower() for p in getattr(state, 'particles', [])]
        if 't' in particles or 't~' in particles:
            return []
        if abs(getattr(state, 'pdg_code', 0)) in PDG_CODES:
            return []
    out = []
    for pdg, name, spin, orbital, J, color, texname in STATES:
        out.append(boundstate_class(pdg_code=pdg, name=name, particles=list(CONSTITUENTS),
                                    mass=MASS if color == 1 else OCTET_MASS,
                                    principal=1, spin=spin, orbital=orbital, J=J,
                                    color=color, charge=0, ldme=LDME, texname=texname))
    return out
