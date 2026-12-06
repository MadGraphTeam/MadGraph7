# SPDX-License-Identifier: 0BSD
"""Four-leg legacy O1 of the v2 observables beyond the default tier (WP2.5;
nightly).

The directed, spin and helicity-resolved outputs of the four-leg legacy
records (g g > g g and d d~ > g g with its member s s~ > g g; full colour, LC
and NLC) at 200 bits, and in binary64 at the points and records the default
tier leaves out (``o1_nightly``).
"""

from __future__ import annotations

import pytest

from .test_loop_v2_observables import (
    DIRECTED_DEFAULT,
    FOUR_LEG_RECORDS,
    RESOLVED_DEFAULT,
    RESOLVED_RECORDS,
    assert_directed_legacy,
    assert_helicity_resolved_legacy,
    o1_id,
    o1_nightly,
    observable_builder,
)

pytestmark = pytest.mark.loop_nightly


@pytest.fixture(scope="module")
def generate(loop_sm_compiled_model, loop_native):
    return observable_builder(loop_sm_compiled_model, loop_native)


@pytest.fixture(scope="module")
def stored(loop_sm_compiled_model, loop_native, tmp_path_factory):
    """``stored(name, process)``: the stored observable columns of process
    ``process`` of the legacy record ``name`` as a loaded artifact has them
    (its ``StoredObservableSlice`` and member): generated through the public
    API (``test_loop_v2_stored_process._generate``) and loaded with
    ``Runtime.load``, once per record."""

    from pyamplicol import Runtime

    from .test_loop_v2_stored_process import _generate

    artifacts: dict = {}
    loaded: dict = {}

    def load(name, process):
        if name not in artifacts:
            root = tmp_path_factory.mktemp(f"stored-{name}")
            artifacts[name] = _generate(loop_sm_compiled_model, name, root)
        if (name, process) not in loaded:
            runtime = Runtime.load(artifacts[name], process=process)
            backend = runtime._backend._observable_runtime()
            loaded[name, process] = (backend._observables, backend._member)
        return loaded[name, process]

    return load


@pytest.mark.parametrize(
    ("name", "carrier", "points"),
    o1_nightly(DIRECTED_DEFAULT, FOUR_LEG_RECORDS),
    ids=o1_id,
)
def test_four_leg_directed_and_spin_outputs_equal_legacy(
    generate, name, carrier, points
):
    assert_directed_legacy(generate, name, carrier, points)


@pytest.mark.parametrize(
    ("name", "carrier", "points"),
    o1_nightly(RESOLVED_DEFAULT, RESOLVED_RECORDS),
    ids=o1_id,
)
def test_four_leg_helicity_resolved_outputs_equal_legacy(
    generate, stored, name, carrier, points
):
    assert_helicity_resolved_legacy(generate, name, carrier, points, stored)
