# SPDX-License-Identifier: 0BSD
"""The Yukawa-mass fix of the shipped QCD+QED loop models' restriction cards
(transformation ``loop-qcd-qed-sm-yukawa-pole-masses-v1`` in the model
PROVENANCE.toml): the edits that turn the reference copy's card into the
shipped one.

The models' electroweak counterterms are written with the pole masses MT and
MB, and in 't Hooft-Feynman gauge the Goldstone couplings must equal
sqrt(2) m / v for the amplitude to be gauge independent; both need the
Yukawa mass equal to the pole mass. Three cards, copied from MG5_aMC's tree
``sm`` cards, set them apart:

* loop_qcd_qed_sm ``restrict_ckm.dat``: ymt 164.5 -> 173 (MT), ymb 4.2 -> 4.7
  (MB);
* loop_qcd_qed_sm ``restrict_no_widths.dat``: ymt 164.5 -> 174.3 (MT);
* loop_qcd_qed_sm_Gmu ``restrict_ckm.dat``: ymb 4.2 -> 4.7 (MB).

Every other card of the two models has every Yukawa mass equal to its pole
mass.
"""

from __future__ import annotations

YUKAWA_FIX = "loop-qcd-qed-sm-yukawa-pole-masses-v1"

_YMT_CKM = (b"    6 1.645000e+02 # ymt \n", b"    6 1.730000e+02 # ymt \n")
_YMT_NO_WIDTHS = (b"    6 1.645000e+02 # ymt \n", b"    6 1.743000e+02 # ymt \n")
_YMB = (b"    5 4.200000e+00 # ymb \n", b"    5 4.700000e+00 # ymb \n")

# model -> card -> edits (each old line occurs exactly once)
FIXES = {
    "loop_qcd_qed_sm": {
        "restrict_ckm.dat": (_YMT_CKM, _YMB),
        "restrict_no_widths.dat": (_YMT_NO_WIDTHS,),
    },
    "loop_qcd_qed_sm_Gmu": {"restrict_ckm.dat": (_YMB,)},
}


def yukawa_card_fix(model: str, file: str, data: bytes) -> bytes:
    """The shipped ``model``'s ``file`` from the reference copy's ``data``
    (unchanged for a file the fix does not touch)."""

    for old, new in FIXES.get(model, {}).get(file, ()):
        assert data.count(old) == 1, (model, file, old)
        data = data.replace(old, new)
    return data
