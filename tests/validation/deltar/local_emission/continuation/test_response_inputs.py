"""Negative controls for event pairing and signed shower-input migrations."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff as hf
import response_inputs as ip


def summary(variant, two=True):
    target = variant == "nlo15"
    pdf = "13" if variant == "nominal" else "15"
    state = "OVERRIDDEN" if target else "ok"
    alpha, order = ("0.119", 2) if target else ("0.118", 1)
    settings = "".join(
        f"  {module}:alphaSvalue = 0.118   {state} ({alpha})\n"
        f"  {module}:alphaSorder = 1     {state} ({order})\n"
        for module in ("TimeShower", "SpaceShower"))
    h = ("lhe_fnv1a64 = a42\nseed = 1234\nevent_seeds = on\nexit_status = 0\n"
         f"  PDF:pSet = {pdf}   ok ({pdf})\n" + settings)
    if two:
        h += "optin_h_instance_settings (changed or mismatched, verified after init):\n"
        if target:
            h += settings
    return h


@pytest.mark.parametrize("variant", ["pdf15", "nlo15"])
@pytest.mark.parametrize("two", [False, True])
def test_steering_and_instances(variant, two):
    base = summary("nominal", two)
    control = summary(variant, two)
    ip.check_headers(base, control, variant)
    assert hf.check_inputs(control, variant) == 1 + int(two)
    params = hf.coupling_control(variant)
    assert params[:2] == ["--pdf", "15"]
    assert ("--allow-unsafe" in params) == (variant == "nlo15")
    assert params.count("--set") == (4 if variant == "nlo15" else 0)
    for cls in "H S S0 W F".split():
        record = ["same"]
        assert hf.change(record, dict(flags="", cls=cls), variant, 1.) == (record, True)
    with pytest.raises(ValueError):
        ip.check_headers(base, summary(variant, not two), variant)


@pytest.mark.parametrize("text", ["a42", "seed = 1234", "event_seeds = on", "exit_status = 0",
                                  "(15)", "(0.119)", "(2)", "SpaceShower:alphaSorder"])
def test_header_failure(text):
    head = summary("nlo15")
    bad = head.replace(text, "changed", 1)
    with pytest.raises(ValueError):
        ip.check_headers(summary("nominal"), bad, "nlo15")


def test_misplaced_or_missing_second_instance():
    p, q = summary("nlo15").split("optin_h_instance_settings (")
    q, last = q.rstrip().rsplit("\n", 1)
    for record in (p+"optin_h_instance_settings ("+q, p+last+"\noptin_h_instance_settings ("+q,
                   summary("nlo15")+"optin_h_instance_settings ("):
        with pytest.raises(ValueError):
            hf.check_inputs(record, "nlo15")
    with pytest.raises(ValueError):
        hf.coupling_control("unexpected")


def test_clusters_and_covariance():
    rng = np.random.default_rng(417)
    n = 1000
    w = rng.choice([-1., 1.], size=n, p=[.05, .95])
    tables = [dict(w=w, v=rng.uniform(size=n)) for _ in range(3)]
    edges = [0., .2, .4, .65, .8]
    sample = ip.measure(tables, "v", edges, .01)
    cols, test = ip.compare(sample, sample, (0, -1, 1))
    assert test["rank"] == len(edges)-1
    assert test["chi2"] == 0
    direct = ip.moments(ip.matrix(tables[2], "v", edges)-ip.matrix(tables[1], "v", edges), .01)
    assert np.allclose(direct[0], cols["cand"])
    assert np.allclose(np.diag(direct[1]), cols["delta_se"]**2/2)
    identical = ip.measure([tables[0]]*3, "v", edges, .01)
    cols, test = ip.compare(identical, identical, (1, -1, 0))
    assert test["rank"] == 0 and test["chi2"] == 0
    tables[0]["w"] = w * -1
    with pytest.raises(ValueError, match="inclusive"):
        ip.measure(tables, "v", edges, 0.)


def test_small_denominators_and_empty_bins():
    x = (np.array([0., -.1, .5, 1.]), np.diag([0., .1, .1, .01]))
    out, _ = ip.compare(x, x, (1,))
    assert out["ratio"] == ["", "", "", 1.]
    assert out["ratio_se"][-1] == pytest.approx(np.sqrt(.02))
