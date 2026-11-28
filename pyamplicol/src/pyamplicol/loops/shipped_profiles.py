# SPDX-License-Identifier: 0BSD
"""Shipped ``[loop.model]`` declarations for loop models that declare none.

A UFO loop model states its counterterms but not their scheme. MG5_aMC's
loop_sm ships no ``pyamplicol_loop`` declaration, so a request on it needed
``[loop.model]`` and ``[loop.model.scheme]`` in its run card. pyAmpliCol
ships that declaration for the exact source it was written for: a profile
applies to a raw NLO source whose declarations (every UFO record collection,
after the structural source repairs) have one of its recorded digests
(``source_declarations_digest``), never to a model by name or path. The
shipped copy of loop_sm (``assets/models/ufo/loop_sm``), the MG5_aMC 3.7.0
directory itself and every restriction of either have the same digest: a
restriction lives in the source's metadata, not in its declarations. The
same holds for H.-S. Shao's QCD+QED loop models loop_qcd_qed_sm and
loop_qcd_qed_sm_Gmu (the shipped copies: UFOmodeldb's with the model patch of
UFOmodeldb issue 1 / mg5amcnlo#475; the G_mu model's Python-3 conversion
changes no declaration, its patch's charge-counterterm appends are folded into
their constructors), whose digests are those after the Goldstone-flag source
repair. Their profiles also accept UFOmodeldb's models (60ee58bb, which took
the patch's b-flavour R2 split, and 6ca4b120) and MG5_aMC's online-database
downloads: the patch (R2_G0tt_{d,s,b} split by loop
content, exactly unitary CKM, the G_mu charge counterterm's b-mass term) and
UFOmodeldb's R2_ZZHH fix (1f13c48f / 6ca4b120) change values and loop labels,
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
        ("e2512823936595ee4848974146d20b1290de6ecd7cf48c5d03bb47e1466b1a77",),
        LoopModelDeclaration(LOOP_SM_SCHEME, ("QCD",), True, True),
    ),
    # The shipped copy (UFOmodeldb 6ca4b120 with the issue-1 model patch)
    # first, then UFOmodeldb 60ee58bb (the patch's b-flavour R2 split only),
    # UFOmodeldb 6ca4b120 unpatched and MG5_aMC's online-database download
    # (R2_ZZHH before UFOmodeldb's fix).
    ShippedLoopProfile(
        "UFOmodeldb loop_qcd_qed_sm (alpha(MZ) scheme)",
        (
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
#   it hashes the complete repaired declarations as the scalar front end
#   executes them (every record of every collection, each string as its parsed
#   expression in a fixed, interpreter-independent encoding, and the helper
#   binding map), except exactly what a restriction card or a numeric value
#   override rewrites: the ``value`` and ``value_source`` of an external
#   parameter whose value is one of the loader's numeric representations
#   (``_internal.declaration_encoding``); any other difference from a recorded
#   source, in any spelling, is another model, read as written.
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
# copies, UFOmodeldb 60ee58bb and 6ca4b120, MG5_aMC's downloads), whose
# counterterm closed forms were checked to need the principal logarithm at
# every real-mass point (UFOmodeldb issue 2). A repaired upstream text has
# another certificate and no reading.
REAL_MASS_LOGARITHMS_KEY = "pyamplicol_real_mass_logarithms"
REAL_MASS_LOGARITHM_READINGS = ("principal", "source")
REAL_MASS_PRINCIPAL_CERTIFICATES = frozenset(
    {
        # loop_qcd_qed_sm: the shipped copy, UFOmodeldb 60ee58bb, UFOmodeldb
        # 6ca4b120, MG5_aMC's download.
        "25c04c8b26034ed605b6aa89645ef6b460b3e36cdca190029c123fffd06599f5",
        "6f48decd8e24c2736cb09d04a2baa1d8ffb35bb23e33c2508b921a1f95501cd0",
        "557cd819b410109047b925cdd02902f5488b4812271840949c00b91b56c42090",
        "d9ebb1e8b0519d268e3d52999013e4321b469bcdfe09cdc138d0b8b3f371ae90",
        # loop_qcd_qed_sm_Gmu: the same four.
        "71767e853906756649f7bf4290ad203b0a4c98a530acd5a2fb1549721980057a",
        "2f1fd1b9a364c1fdd8a0e30996973fa85020dbb8cb72f0795eddfd3e0c48aeb8",
        "4a43a9a304956513bbb72c7bde6f8cd9a804531490043ce73e1d7fa2a8c9f175",
        "1c0fe583583b061e21ca4a8a41580523cabb86c8f04427c5b1f4b908d1bb3b08",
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
    (``_internal.declaration_encoding.sheet_certificate``, the invariant
    above), or None for a model without a sheet-shifted helper or with a
    declaration the encoding does not know."""

    if not _sheet_shifted_names(raw):
        return None
    contents = {
        "collections": _plain(raw.collections),
        "bindings": _plain(raw.metadata.get("function_bindings", {})),
        "binding_scope": _plain(raw.metadata.get("function_binding_scope")),
    }
    key = hashlib.sha256(_canonical_json(contents).encode("ascii")).hexdigest()
    if key not in _CERTIFICATES:
        from pyamplicol._internal.declaration_encoding import sheet_certificate

        from .covariant_model import repair_source_declarations

        # The certified form is the repaired one (structural and idempotent:
        # a loaded and a repaired copy of a source share one certificate).
        repaired = repair_source_declarations(raw)
        _CERTIFICATES[key] = sheet_certificate(
            _plain(repaired.collections),  # type: ignore[arg-type]
            contents["bindings"],  # type: ignore[arg-type]
            contents["binding_scope"],
        )
    return _CERTIFICATES[key]


# contents digest -> certificate (a pure function of the contents; computing
# it parses every expression).
_CERTIFICATES: dict[str, str | None] = {}


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )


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
