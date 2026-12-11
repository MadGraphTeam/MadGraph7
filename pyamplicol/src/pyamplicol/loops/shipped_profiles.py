# SPDX-License-Identifier: 0BSD
"""Shipped ``[loop.model]`` declarations for loop models that declare none.

A UFO loop model states its counterterms but not their scheme. MG5_aMC's
loop_sm ships no ``pyamplicol_loop`` declaration, so a request on it needed
``[loop.model]`` and ``[loop.model.scheme]`` in its run card. pyAmpliCol ships
that declaration for the exact source it was written for: a profile applies to
a raw NLO source whose declarations (every UFO record collection, after the
structural source repairs) have one of its recorded digests
(``source_declarations_digest``), never to a model by name or path. A
restriction lives in the source's metadata, not in its declarations, so every
restriction of a source has its digest. The shipped copy of loop_sm
(``assets/models/ufo/loop_sm``) is MG5_aMC 3.7.0's directory with the seven
R2_GGGpGm couplings divided by 4 (their Vector_/Axial_ parameters are twice
the q q' G+ vertex couplings; transformation
loop-sm-r2-gggpgm-normalisation-v1 in the model PROVENANCE.toml) and the QCD
R2 and UV counterterms of c~ d G+ and t~ d G+ added
(loop-sm-goldstone-counterterms-v1); its profile accepts it, the copy with
the R2_GGGpGm fix alone and MG5_aMC's, in that order. The same holds for
H.-S. Shao's QCD+QED loop models loop_qcd_qed_sm and loop_qcd_qed_sm_Gmu (the
shipped copies: UFOmodeldb's with the model patch of UFOmodeldb issue 1 /
mg5amcnlo#475, CKM21 for CKM11 in the charm-down axial Goldstone parameters
AxialGpUx2D1 and AxialGmDx1U2, transformation
loop-qcd-qed-sm-ckm21-goldstone-axial-v1, and the quark-Goldstone
counterterm fixes loop-qcd-qed-sm-goldstone-counterterms-v1: the QCD UV
counterterms of c~ d G+, t~ d G+ and c~ c H added, V_UV_bxuGm on its tree
vertex's chirality, the top mass counterterm in the t~ d G+ and t~ s G+
electroweak ones and out of the u~ b G+ and c~ b G+ ones; the G_mu model's
Python-3 conversion changes no declaration, its patch's charge-counterterm
appends are folded into their constructors), whose digests are those after
the Goldstone-flag source repair. Their profiles also accept the copy with
the CKM21 fix alone, the copies the published patch gives (without either
fix), UFOmodeldb's models (60ee58bb, which took the patch's b-flavour R2
split, and 6ca4b120) and MG5_aMC's online-database downloads: these fixes,
the patch (R2_G0tt_{d,s,b} split by loop content, exactly unitary CKM, the
G_mu charge counterterm's b-mass term) and UFOmodeldb's R2_ZZHH fix
(1f13c48f / 6ca4b120) change values, counterterm vertices and loop labels,
not the scheme. A modified copy (e.g. a massive-muon variant) has other
declarations and therefore no profile.

An explicit ``[loop.model]`` or a declaration in the model's own metadata
always wins (``models.loop_declaration.resolve_loop_model_declaration``). Like every
declaration, a profile is declared, not certified.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyamplicol.models.loop_declaration import (
    LoopModelDeclaration,
    LoopSchemeDeclaration,
)

if TYPE_CHECKING:
    from pyamplicol.models.loop_import import RawLoopModel


@dataclass(frozen=True, slots=True)
class ShippedLoopProfile:
    """A shipped declaration (``declaration``) of the loop sources whose
    declarations digest (``source_declarations_digest``) is one of
    ``source_digests``; ``source`` names the source it was written for."""

    source: str
    source_digests: tuple[str, ...]
    declaration: LoopModelDeclaration


# MG5_aMC 3.7.0 models/loop_sm: QCD corrections, complete UV and R2
# counterterms, MadLoop's conventions ('t Hooft-Veltman, four-dimensional
# external states and gamma5, mass-dependent decoupling of heavy flavours,
# real on-shell masses). The declaration every pyAmpliCol loop_sm test and
# reference comparison has stated in its run card.
LOOP_SM_SCHEME = LoopSchemeDeclaration(
    dimensional_regularization="HV",
    external_states="physical-four-dimensional",
    gamma5="source-UFO-four-dimensional-prescription",
    renormalization="source-UFO mass-dependent decoupling",
    mass_scheme="real-on-shell",
    finite_restoration="source-UFO-local-rules",
    model_convention="loop_sm lhv=1 supplied QCD rules",
)


# H.-S. Shao's NLOCT models with QCD and QED corrections (arXiv:1804.10017),
# as MadLoop uses them: complete UV and R2 counterterms of both, MadLoop's
# conventions, on-shell electroweak renormalisation in the model's input
# scheme (alpha(MZ) for loop_qcd_qed_sm, G_mu for loop_qcd_qed_sm_Gmu), real
# on-shell masses. The declaration the electroweak tests state in their cards.
def _qcd_qed_scheme(inputs: str) -> LoopSchemeDeclaration:
    return LoopSchemeDeclaration(
        dimensional_regularization="HV",
        external_states="physical-four-dimensional",
        gamma5="source-UFO-four-dimensional-prescription",
        renormalization=(
            "source-UFO on-shell electroweak and mass-dependent QCD decoupling"
        ),
        mass_scheme="real-on-shell",
        finite_restoration="source-UFO-local-rules",
        model_convention=(f"loop_qcd_qed_sm{inputs} lhv=1 supplied QCD and QED rules"),
    )


LOOP_QCD_QED_SM_SCHEME = _qcd_qed_scheme("")
LOOP_QCD_QED_SM_GMU_SCHEME = _qcd_qed_scheme("_Gmu")
SHIPPED_LOOP_PROFILES = (
    ShippedLoopProfile(
        "MG5_aMC 3.7.0 models/loop_sm",
        # The shipped copy (the R2_GGGpGm normalisation fix and the c~ d G+ /
        # t~ d G+ counterterms) first, then the copy with the R2_GGGpGm fix
        # alone and MG5_aMC 3.7.0's directory as distributed.
        (
            "1e7b78a4e8fe6f2142b489babba32f7a73b6ff1fb44fb370fabc55e53c422b00",
            "0a52c79c35570eba4286e991b5e35e7a3f10b99d972ac13cda53b31f8a75d5de",
            "e2512823936595ee4848974146d20b1290de6ecd7cf48c5d03bb47e1466b1a77",
        ),
        LoopModelDeclaration(LOOP_SM_SCHEME, ("QCD",), True, True),
    ),
    # The shipped copy (UFOmodeldb 6ca4b120 with the issue-1 model patch, the
    # CKM21 fix and the quark-Goldstone counterterm fixes) first, then the
    # same with the CKM21 fix alone, the same without either (the copy the
    # published patch gives), UFOmodeldb 60ee58bb (the patch's b-flavour R2
    # split only), UFOmodeldb 6ca4b120 unpatched and MG5_aMC's online-database
    # download (R2_ZZHH before UFOmodeldb's fix).
    ShippedLoopProfile(
        "UFOmodeldb loop_qcd_qed_sm (alpha(MZ) scheme)",
        (
            "24ef028b900679b923d26a2cae01e2c0ccc080f951270418d75a695e5dc2966e",
            "b9c7879a17e90993158043b9770408c7ca0f846dd57ce69858ba3d6db8fe6a40",
            "0dc17624150975c9f751b744bb8cc096538489e84bbd75f5fb65fb20c36ab86b",
            "1555635eeb5b219264839f6fa1cb59e87c9c712878bb7a16587cef71da92f0b3",
            "580c029a2ae2ce1bfc58722897edfc9da0b809c5038d382404918b412d17b1e4",
            "1b9f65500b248fb8ecf4a28dae1258a1f48613403482a72a0c794d7cb3964f16",
        ),
        LoopModelDeclaration(LOOP_QCD_QED_SM_SCHEME, ("QCD", "QED"), True, True),
    ),
    ShippedLoopProfile(
        "UFOmodeldb loop_qcd_qed_sm_Gmu (G_mu scheme)",
        (
            "549c06f6aeb4cd45199487935404756e277397806b03f7ad1c08f1d5ecbab726",
            "f38150006edff809049863e38e6e8f9c43072979229471fc171bad5b3f398112",
            "97f39eeb340606a6810879079826900ddbb5f99c15c142e1ecd98f27bde354b7",
            "14ddd9435ffefdb8247ef93a4400fc39a646328e0e1cc26a618a4da58c3b3667",
            "b580d14a07e550b3ab9ba0800b486eccd35117defe4c948c052c2d9c08029f48",
            "588cb07a2e1691f8ee1038613f5fe8c4b768d68ad3c1df42b2ea28c8b2daeb6f",
        ),
        LoopModelDeclaration(LOOP_QCD_QED_SM_GMU_SCHEME, ("QCD", "QED"), True, True),
    ),
)


def source_declarations_digest(raw: RawLoopModel) -> str:
    """The sha256 of a raw NLO source's declarations: its schema version and
    every record collection (canonical JSON), after the structural source
    repairs (``covariant_model.repair_source_declarations``, idempotent).
    Independent of the source's path, name and restriction (metadata)."""

    from pyamplicol.loops.covariant_model import repair_source_declarations

    payload = repair_source_declarations(raw).to_dict()
    text = json.dumps(
        {
            "schema_version": payload["schema_version"],
            "collections": payload["collections"],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def shipped_loop_profile(raw: RawLoopModel) -> ShippedLoopProfile | None:
    """The shipped profile of ``raw`` (``source_declarations_digest``), or
    None."""

    digest = source_declarations_digest(raw)
    for profile in SHIPPED_LOOP_PROFILES:
        if digest in profile.source_digests:
            return profile
    return None


# ------------------------------------------- real-mass logarithm reading
#
# A separate record of the source, not part of the [loop.model] declaration
# (an explicit [loop.model] replaces that declaration and never drops this
# reading): how the scalar library reads MG5_aMC's sheet-shifted logarithm
# helpers (reglogm, reglogp, grreglog, the complex-mass override of reglog;
# ``scalar_frontend.real_mass_logarithm``) at real masses.
#
# * "source": as the model writes them, shifts included (the default: a
#   closed form can need the shift at real masses, e.g. the equal-mass B0
#   below threshold written as 2 + (i beta / 2) reglogp(z^2));
# * "principal": the principal logarithm outside the complex-mass scheme.
#   This asserts that the model's real-mass closed forms take their
#   continuous branch with the principal logarithm.
#
# A model declares the reading in its raw-source metadata
# (``REAL_MASS_LOGARITHMS_KEY``, a top-level variable of its UFO package):
# when the key exists its value must be exactly "principal" or "source";
# anything else (None, a callable, a module, any non-string) is the typed
# refusal ``real-mass-logarithms-declaration``. Without a declaration a model
# has the "principal" reading exactly when its own contents certify it: the
# sheet certificate (``real_mass_sheet_certificate``) of the model, computed
# from its records every time, is one of ``REAL_MASS_PRINCIPAL_CERTIFICATES``.
# No stored digest or metadata entry authorises the reading.
#
# The certificate's invariant (``real_mass_sheet_certificate``):
#   equal certificate => identical executed strings (every record of every
#   collection as written, the helper bindings and their scope) => identical
#   lowering and identical helper rewrite set.
# It is the fingerprint of the exact strings the scalar front end and the
# helper rewriter consume, after the structural repairs, character for
# character (``_internal.declaration_fingerprint``: no parse, no
# normalisation, no equivalence between spellings), except exactly what a
# restriction card or a numeric value override rewrites: the ``value`` and
# ``value_source`` of an external parameter whose value text is a number,
# which is what the scalar front end's own lowering of it says
# (``scalar_frontend.external_number``: the one reader of such a text). Any
# other difference from a recorded source, however equivalent it looks, is
# another model, read as written.
#
# The derivations of a raw model and what they do to it:
#   * metadata only (certificate unchanged): the loader's restriction (its card
#     text), ``models.loop_declaration.with_loop_model_declaration``,
#     ``models.loop_color_declaration.with_loop_color_declaration``,
#     ``models.loop_preparation.with_loop_preparation``,
#     ``models.loop_import.adapt_raw_ufo_model`` / ``with_module_declaration``,
#     and the restriction, simplification and fixed-zero records of
#     ``loops.model_restrictions.prepare_loop_restrictions``;
#   * external numeric values (excluded above): ``prepare_loop_restrictions``'s
#     card values, and ``load_raw_loop_model(value_overrides=...)`` of an
#     external parameter with a number;
#   * structural repairs (certified on the repaired form):
#     ``loops.covariant_model.repair_source_declarations``;
#   * the complex-mass derivation (``loops.model_cms``): always "source";
#   * anything else, e.g. ``value_overrides`` of an internal expression: another
#     model, read as written.
#
# The recorded certificates are those of H.-S. Shao's loop_qcd_qed_sm and
# loop_qcd_qed_sm_Gmu in the copies of their shipped profiles (the shipped
# copies, the same with the CKM21 fix alone, the same without it,
# UFOmodeldb 60ee58bb and 6ca4b120, MG5_aMC's downloads), whose counterterm
# closed forms were checked to need the principal logarithm at every
# real-mass point (UFOmodeldb issue 2; the CKM21 fix changes two Yukawa-CKM
# parameters and the quark-Goldstone counterterm fixes add and correct
# couplings built from the same counterterm parameters, no closed form). A
# repaired upstream text has another certificate and no reading.
REAL_MASS_LOGARITHMS_KEY = "pyamplicol_real_mass_logarithms"
REAL_MASS_LOGARITHM_READINGS = ("principal", "source")
REAL_MASS_PRINCIPAL_CERTIFICATES = frozenset(
    {
        # loop_qcd_qed_sm: the shipped copy, the same with the CKM21 fix alone,
        # the same without it, UFOmodeldb 60ee58bb, UFOmodeldb 6ca4b120,
        # MG5_aMC's download.
        "7242c046e654d21a09346a2d99d78fa8c92afd78dc8a90f1138f68f058822bd4",
        "3ac9535fc7010d02cfee381b9ab40114a3a3ab891c2fc10a591f1b9112f3113b",
        "862461f6e87d6c66136f992a8badfe8e8404cca729bae149df99284a4caee04f",
        "7ad4ad88f5d344ed34de47ddb61f3aee51beadf4c6ee189e013367f5a3318bf9",
        "b745b9fb71260bbb1b86870a553463c8ba21ae2a259065a9bc9a4a5b9088524c",
        "8eda14be4aeeaeb7aa50b5bf723be0564f5346d05b9cb1db0cbd64d0570af265",
        # loop_qcd_qed_sm_Gmu: the same six.
        "3be51d791438730f3af21c4d4a7261fc9b3f5df4c00f555803aea9ebf761495c",
        "9606c208ad21e76d0bff075ff87d2a6bafdc46f0a91f47ec256c4defa5c4cefa",
        "c426649a38b370874c9ecf5be253ea59c92dcfcbca9dd12a15b98b5d49b77c4c",
        "0e69054507ee63732f9c0c9a5eccb3f310d3279dec934d89b530cf04c0237091",
        "f71a4334b2b6302c863c21d6d4e0548e595413bdeee253c7eadd10863e922e14",
        "36138b6ef4af3ab0f2327b71b8dcd17c1f433fe8be61462043d54f5c0715ad56",
    }
)


def _sheet_shifted_names(raw: RawLoopModel) -> frozenset[str]:
    """The names bound to a sheet-shifted logarithm helper
    (``scalar_frontend.real_mass_logarithm``)."""

    from .scalar_frontend import helper_arguments, real_mass_logarithm

    records = raw.collections.get("functions", ())
    found = set()
    for name, index in raw.metadata.get("function_bindings", {}).items():
        if not isinstance(index, int) or not 0 <= index < len(records):
            continue
        fields = records[index]["fields"]
        arguments, body = helper_arguments(fields), fields.get("expr")
        if (
            arguments is not None
            and isinstance(body, str)
            and real_mass_logarithm(arguments, body) is not None
        ):
            found.add(str(name))
    return frozenset(found)


def real_mass_sheet_certificate(raw: RawLoopModel) -> str | None:
    """The certificate of ``raw``'s complete repaired declarations
    (``_internal.declaration_fingerprint.sheet_certificate``, the invariant
    above), or None for a model without a sheet-shifted helper."""

    from pyamplicol._internal.declaration_fingerprint import digest

    if not _sheet_shifted_names(raw):
        return None
    contents = {
        "collections": _plain(raw.collections),
        "bindings": _plain(raw.metadata.get("function_bindings", {})),
        "binding_scope": _plain(raw.metadata.get("function_binding_scope")),
    }
    key = digest(contents)
    if key not in _CERTIFICATES:
        from pyamplicol._internal.declaration_fingerprint import sheet_certificate

        from .covariant_model import repair_source_declarations
        from .scalar_frontend import external_number

        # The certified form is the repaired one (structural and idempotent:
        # a loaded and a repaired copy of a source share one certificate).
        repaired = repair_source_declarations(raw)
        _CERTIFICATES[key] = sheet_certificate(
            _plain(repaired.collections),  # type: ignore[arg-type]
            contents["bindings"],  # type: ignore[arg-type]
            contents["binding_scope"],
            numeric=lambda text: external_number(text) is not None,
        )
    return _CERTIFICATES[key]


# contents digest -> certificate (a pure function of the contents; computing
# it repairs the model).
_CERTIFICATES: dict[str, str | None] = {}


def _plain(value: object) -> object:
    """``value`` with mappings and sequences as JSON's (the records'
    read-only views included)."""

    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}  # type: ignore[union-attr]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def declared_real_mass_logarithm_reading(raw: RawLoopModel) -> str | None:
    """``raw``'s declared reading (``REAL_MASS_LOGARITHMS_KEY``), or None
    without the key; a present key with another value than "principal" or
    "source" is the typed refusal ``real-mass-logarithms-declaration``."""

    if REAL_MASS_LOGARITHMS_KEY not in raw.metadata:
        return None
    declared = raw.metadata[REAL_MASS_LOGARITHMS_KEY]
    if not isinstance(declared, str) or declared not in REAL_MASS_LOGARITHM_READINGS:
        raise_real_mass_declaration(repr(declared))
    return declared


def raise_real_mass_declaration(value: str) -> None:
    """The typed refusal of a declared reading that is neither reading."""

    from pyamplicol.loops.v2.refusals import LoopRequestUnsupportedValue

    raise LoopRequestUnsupportedValue(
        "real-mass-logarithms-declaration",
        f"the model declares {REAL_MASS_LOGARITHMS_KEY} = {value}; it must be "
        "exactly one of "
        + ", ".join(repr(reading) for reading in REAL_MASS_LOGARITHM_READINGS),
    )


def real_mass_logarithm_reading(raw: RawLoopModel) -> str:
    """``raw``'s reading of the sheet-shifted logarithm helpers at real
    masses (the record above): its declared one, else "principal" when its
    sheet certificate is recorded, else "source"."""

    declared = declared_real_mass_logarithm_reading(raw)
    if declared is not None:
        return declared
    if real_mass_sheet_certificate(raw) in REAL_MASS_PRINCIPAL_CERTIFICATES:
        return "principal"
    return "source"


__all__ = [
    "LOOP_QCD_QED_SM_GMU_SCHEME",
    "LOOP_QCD_QED_SM_SCHEME",
    "LOOP_SM_SCHEME",
    "REAL_MASS_LOGARITHMS_KEY",
    "REAL_MASS_LOGARITHM_READINGS",
    "REAL_MASS_PRINCIPAL_CERTIFICATES",
    "SHIPPED_LOOP_PROFILES",
    "ShippedLoopProfile",
    "declared_real_mass_logarithm_reading",
    "raise_real_mass_declaration",
    "real_mass_logarithm_reading",
    "real_mass_sheet_certificate",
    "shipped_loop_profile",
    "source_declarations_digest",
]
