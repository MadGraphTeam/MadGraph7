# SPDX-License-Identifier: 0BSD
"""The quark-Goldstone counterterm fixes of the shipped loop models, as the
edits that turn a reference copy's file into the shipped one
(transformations ``loop-sm-goldstone-counterterms-v1`` and
``loop-qcd-qed-sm-goldstone-counterterms-v1`` in the model PROVENANCE.toml):
test_loop_v2_stock_loop_sm.py and test_loop_v2_ew_public_models.py compare
the shipped files with the reference copies through them.

loop_sm (MG5_aMC 3.7.0):

* the QCD R2 and UV counterterm vertices of c~ d G+ and t~ d G+ are added
  (V_R2_1082, V_R2_1083, V_UV_1082, V_UV_1083; couplings GC_R2_1016,
  GC_R2_1017, GC_UV_1016, GC_UV_1017), as c~ s G+ and t~ s G+ have them: the
  tree coupling (-I2x12, -I2x13 on FFS3) times 2 R2MixedFactor or the
  Yukawa counterterm of the up-type quark (UV_yuk_c, UV_yuk_t);
* the module bindings ``UV_4Gt`` and ``V_UV4G`` take their objects' names
  ``UV_4Ggt`` and ``V_UV1eps4G`` (no declaration changes).

loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu (UFOmodeldb, with the issue-1 model
patch):

* the QCD UV counterterm vertices of c~ d G+ and t~ d G+ are added
  (V_UV_cxdGp, V_UV_txdGp; couplings GC_UV_1016, GC_UV_1017: the FFS3 tree
  coupling -I212, -I213 times UV_yuk_c, UV_yuk_t), as c~ s G+ and t~ s G+
  have them, and that of c~ c H (V_UVHcc, coupling UV_Hcc: the tree coupling
  times UV_yuk_c), as t~ t H, b~ b H and c~ c G0 have it;
* V_UV_bxuGm sits on FFS3 (ProjP), the chirality of its tree vertex's b
  Yukawa (-I413), not on FFS1;
* c_UVtxdGp2EW and c_UVtxsGp2EW take the top mass counterterm
  ``2*tMass_UV_EW`` of their top-Yukawa component, written as c_UVtxbGp2EW;
  c_UVuxbGp2EW and c_UVcxbGp2EW lose it: their components are the u and c
  Yukawas, which have no electroweak mass counterterm in these models,
  written as c_UVuxsGp2EW and c_UVcxsGp2EW (and as their hermitian partners
  c_UVbxuGm1EW and c_UVbxcGm1EW);
* names: the couplings ``R2_sxcGm`` and ``R2_GBB2Cmu`` and the vertex
  ``V_sxcGm`` take their bindings' names (they were 'R2_cxsGm', 'R2_GBB2Cu'
  and 'V_sxcGpm'); the bindings ``R2_LLCplv``, ``UV_4Gt`` and ``V_UV4G``
  take their objects' names ``R2_QQCplv``, ``UV_4Ggt`` and ``V_UV1eps4G``
  (names the shipped data and fixtures look up); the vertex ``V_R2ZGmGp``
  takes its binding's name (it was 'V_R2AGmGp', the name of the photon
  vertex too).
"""

from __future__ import annotations

LOOP_SM_FIX = "loop-sm-goldstone-counterterms-v1"
QCD_QED_FIX = "loop-qcd-qed-sm-goldstone-counterterms-v1"

_LOOP_SM_COUPLINGS = b"""
# QCD R2 and UV counterterms of c~ d G+ and t~ d G+ (as of c~ s G+ and t~ s G+)

GC_R2_1016 = Coupling(name = 'GC_R2_1016',
                 value = '(-I2x12)*(R2MixedFactor*2.0)',
                 order = {'QED':1,'QCD':2})

GC_R2_1017 = Coupling(name = 'GC_R2_1017',
                 value = '(-I2x13)*(R2MixedFactor*2.0)',
                 order = {'QED':1,'QCD':2})

GC_UV_1016 = Coupling(name = 'GC_UV_1016',
                 value = '(-I2x12)*(UV_yuk_c)',
                 order = {'QED':1,'QCD':2})

GC_UV_1017 = Coupling(name = 'GC_UV_1017',
                 value = '(-I2x13)*(UV_yuk_t)',
                 order = {'QED':1,'QCD':2})
"""

_LOOP_SM_VERTICES = b"""
# QCD R2 and UV counter vertices of c~ d G+ and t~ d G+ (as of c~ s G+ and t~ s G+)

V_R2_1082 = CTVertex(name = 'V_R2_1082',
              particles = [ P.c__tilde__, P.d, P.G__plus__ ],
              color = [ 'Identity(1,2)' ],
              lorentz = [ L.FFS3 ],
              loop_particles = [[[P.G,P.c,P.d]]],
              couplings = {(0,0,0):C.GC_R2_1016},
              type = 'R2')

V_R2_1083 = CTVertex(name = 'V_R2_1083',
              particles = [ P.t__tilde__, P.d, P.G__plus__ ],
              color = [ 'Identity(1,2)' ],
              lorentz = [ L.FFS3 ],
              loop_particles = [[[P.G,P.t,P.d]]],
              couplings = {(0,0,0):C.GC_R2_1017},
              type = 'R2')

V_UV_1082 = CTVertex(name = 'V_UV_1082',
              particles = [ P.c__tilde__, P.d, P.G__plus__ ],
              color = [ 'Identity(1,2)' ],
              lorentz = [ L.FFS3 ],
              loop_particles = [[[P.G,P.c,P.d]]],
              couplings = {(0,0,0):C.GC_UV_1016},
              type = 'UV')

V_UV_1083 = CTVertex(name = 'V_UV_1083',
              particles = [ P.t__tilde__, P.d, P.G__plus__ ],
              color = [ 'Identity(1,2)' ],
              lorentz = [ L.FFS3 ],
              loop_particles = [[[P.G,P.t,P.d]]],
              couplings = {(0,0,0):C.GC_UV_1017},
              type = 'UV')
"""

_QCD_QED_COUPLINGS = (
    (
        b"# QCD UV counterterms of c~ d G+, t~ d G+ (as of c~ s G+, t~ s G+)"
        b" and c~ c H (as of t~ t H)\n"
    )
    + b"""
GC_UV_1016 = Coupling(name = 'GC_UV_1016',
                      value = '(-I212)*(UV_yuk_c)',
                      order = {'QED':1,'QCD':2})

GC_UV_1017 = Coupling(name = 'GC_UV_1017',
                      value = '(-I213)*(UV_yuk_t)',
                      order = {'QED':1,'QCD':2})

UV_Hcc = Coupling(name = 'UV_Hcc',
                 value = '-((complex(0,1)*yc)/cmath.sqrt(2))*UV_yuk_c',
                 order = {'QED':1,'QCD':2})
"""
)

_QCD_QED_VERTICES = (
    (
        b"# QCD UV counter vertices of c~ d G+, t~ d G+ (as of c~ s G+, t~ s G+)"
        b" and c~ c H (as of t~ t H)\n"
    )
    + b"""
V_UV_cxdGp = CTVertex(name = 'V_UV_cxdGp',
                     particles = [ P.c__tilde__, P.d, P.G__plus__ ],
                     color = [ 'Identity(1,2)' ],
                     lorentz = [ L.FFS3 ],
                     loop_particles = [[[P.G,P.c,P.d]]],
                     couplings = {(0,0,0):C.GC_UV_1016},
                     type = 'UV')

V_UV_txdGp = CTVertex(name = 'V_UV_txdGp',
                     particles = [ P.t__tilde__, P.d, P.G__plus__ ],
                     color = [ 'Identity(1,2)' ],
                     lorentz = [ L.FFS3 ],
                     loop_particles = [[[P.G,P.t,P.d]]],
                     couplings = {(0,0,0):C.GC_UV_1017},
                     type = 'UV')

V_UVHcc = CTVertex(name = 'V_UVHcc',
              particles = [ P.c__tilde__, P.c, P.H ],
              color = [ 'Identity(1,2)' ],
              lorentz = [ L.FFS5 ],
              loop_particles = [[[P.G,P.c]]],
              couplings = {(0,0,0):C.UV_Hcc},
              type = 'UV')
"""
)


def _qcd_qed_coupling_edits(charge: str) -> tuple[tuple[bytes, bytes, int], ...]:
    """(old, new, count) of CT_couplings.py: each old occurs exactly count
    times. ``charge`` is the model's charge counterterm as these couplings
    write it (the G_mu model's is the sum of two)."""

    e = charge
    return (
        # c_UVtxdGp2EW / c_UVtxsGp2EW: + 2*tMass_UV_EW, as c_UVtxbGp2EW.
        *(
            (
                f"value = '-(ee*MT*complexconjugate(CKM3{j})*(-2*SWCoup_UV_EW*MW**2 + "
                f"MW**2*sw*{q}Wcft_BAR_UV_EW_L + sw*(-WMass2_UV_EW + MW**2*(2*{e}"
                " + GpWcft_UV_EW + tWcft_UV_EW_R))))"
                "/(2.*cmath.sqrt(2)*MW**3*sw**2)'".encode(),
                f"value = '-(ee*complexconjugate(CKM3{j})*(-2*SWCoup_UV_EW*MT*MW**2 + "
                f"MT*MW**2*sw*{q}Wcft_BAR_UV_EW_L + sw*(-(WMass2_UV_EW*MT) + "
                f"MW**2*(2*{e}*MT + GpWcft_UV_EW*MT + 2*tMass_UV_EW + "
                "MT*tWcft_UV_EW_R))))/(2.*cmath.sqrt(2)*MW**3*sw**2)'".encode(),
                1,
            )
            for j, q in (("1", "d"), ("2", "s"))
        ),
        # c_UVuxbGp2EW / c_UVcxbGp2EW: no top mass counterterm, as c_UVuxsGp2EW.
        *(
            (
                f"value = '-(ee*{mass}*complexconjugate(CKM{i}3)*(-2*SWCoup_UV_EW*MT*"
                "MW**2 + MT*MW**2*sw*bWcft_BAR_UV_EW_L + sw*(-(WMass2_UV_EW*MT) + "
                f"MW**2*(2*{e}*MT + GpWcft_UV_EW*MT + 2*tMass_UV_EW + "
                f"MT*{q}Wcft_UV_EW_R))))/(2.*cmath.sqrt(2)*MT*MW**3*sw**2)'".encode(),
                f"value = '-(ee*{mass}*complexconjugate(CKM{i}3)*(-2*SWCoup_UV_EW*MW**2"
                " + MW**2*sw*bWcft_BAR_UV_EW_L + sw*(-WMass2_UV_EW + MW**2*(2*"
                f"{e} + GpWcft_UV_EW + {q}Wcft_UV_EW_R))))/(2.*cmath.sqrt(2)*MW**3*"
                "sw**2)'".encode(),
                1,
            )
            for i, q, mass in (("1", "u", "MU"), ("2", "c", "MC"))
        ),
        (
            b"R2_sxcGm = Coupling(name = 'R2_cxsGm',",
            b"R2_sxcGm = Coupling(name = 'R2_sxcGm',",
            1,
        ),
        (
            b"R2_GBB2Cmu = Coupling(name = 'R2_GBB2Cu',",
            b"R2_GBB2Cmu = Coupling(name = 'R2_GBB2Cmu',",
            1,
        ),
        (
            b"R2_LLCplv = Coupling(name = 'R2_QQCplv',",
            b"R2_QQCplv = Coupling(name = 'R2_QQCplv',",
            1,
        ),
        (
            b"UV_4Gt = Coupling(name = 'UV_4Ggt',",
            b"UV_4Ggt = Coupling(name = 'UV_4Ggt',",
            1,
        ),
    )


_QCD_QED_VERTEX_EDITS = (
    (
        b"""                     lorentz = [ L.FFS1 ],
                     loop_particles = [[[P.G,P.u,P.b]]],
                     couplings = {(0,0,0):C.GC_UV_1028},""",
        b"""                     lorentz = [ L.FFS3 ],
                     loop_particles = [[[P.G,P.u,P.b]]],
                     couplings = {(0,0,0):C.GC_UV_1028},""",
        1,
    ),
    (
        b"V_sxcGm = CTVertex(name = 'V_sxcGpm',",
        b"V_sxcGm = CTVertex(name = 'V_sxcGm',",
        1,
    ),
    (
        b"V_R2ZGmGp = CTVertex(name = 'V_R2AGmGp',",
        b"V_R2ZGmGp = CTVertex(name = 'V_R2ZGmGp',",
        1,
    ),
    (b"C.R2_LLCplv}", b"C.R2_QQCplv}", 6),
    (b"C.UV_4Gt,", b"C.UV_4Ggt,", 3),
    (b"V_UV4G = CTVertex(", b"V_UV1eps4G = CTVertex(", 1),
)

_LOOP_SM_COUPLING_EDITS = (
    (
        b"UV_4Gt = Coupling(name = 'UV_4Ggt',",
        b"UV_4Ggt = Coupling(name = 'UV_4Ggt',",
        1,
    ),
)

_LOOP_SM_VERTEX_EDITS = (
    (b"C.UV_4Gt,", b"C.UV_4Ggt,", 3),
    (b"V_UV4G = CTVertex(", b"V_UV1eps4G = CTVertex(", 1),
)

# model -> file -> (edits, the block appended at the end of the file)
FIXES = {
    "loop_sm": {
        "CT_couplings.py": (_LOOP_SM_COUPLING_EDITS, _LOOP_SM_COUPLINGS),
        "CT_vertices.py": (_LOOP_SM_VERTEX_EDITS, _LOOP_SM_VERTICES),
    },
    **{
        model: {
            "CT_couplings.py": (_qcd_qed_coupling_edits(charge), _QCD_QED_COUPLINGS),
            "CT_vertices.py": (_QCD_QED_VERTEX_EDITS, _QCD_QED_VERTICES),
        }
        for model, charge in (
            ("loop_qcd_qed_sm", "eCoup_UV_EW"),
            ("loop_qcd_qed_sm_Gmu", "(eCoup_a0_UV_EW+eCoup_DGmua0_UV_EW)"),
        )
    },
}


def goldstone_ct_fix(model: str, file: str, data: bytes) -> bytes:
    """The shipped ``model``'s ``file`` from the reference copy's ``data``
    (unchanged for a file the fixes do not touch); each edited string must
    occur as often as stated."""

    if file not in FIXES[model]:
        return data
    edits, block = FIXES[model][file]
    for old, new, count in edits:
        assert data.count(old) == count, (model, file, old[:80], data.count(old))
        data = data.replace(old, new)
    for line in block.splitlines():
        if b" = " in line and not line.startswith(b" "):
            binding = line.split(b" = ")[0]
            # A new record: its binding and its name are not in the file yet.
            assert b"\n" + binding + b" = " not in data, (model, file, binding)
            assert b"'" + binding + b"'" not in data, (model, file, binding)
    return data + block


def goldstone_ct_unfix(model: str, file: str, data: bytes) -> bytes:
    """The reference copy's ``file`` from the shipped ``model``'s ``data``:
    ``goldstone_ct_fix`` undone (its appended block removed, its edits
    reversed)."""

    if file not in FIXES[model]:
        return data
    edits, block = FIXES[model][file]
    assert data.endswith(block), (model, file)
    data = data[: -len(block)]
    for old, new, count in reversed(edits):
        assert data.count(new) == count, (model, file, new[:80], data.count(new))
        data = data.replace(new, old)
    return data
