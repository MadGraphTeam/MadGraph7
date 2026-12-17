"""An archive may join a reference-only audit to a restored mode-3 one."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("dr3_archive", Path(__file__).with_name("archive.py"))
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def test_union():
    standard = dict(export="ref", neg=4)
    new = dict(export="new", neg=0, sites=8)
    assert archive.columns([standard, new]) == archive.columns([new, standard]) == ["export", "neg", "sites"]


def test_archive_flags():
    options = dict(mode=3, kernel=2, pt0=2., sudakov_remnant=True, screen=1,
                   shared=0., fsr_ptmin=0., density=1., ratio=1.5, project=False,
                   ordering=2, ordered=False, isr_cover=True, isr_restore=True,
                   hf_guard=True, born_scales=False)
    cfg = dict(options, process="jet", events=200, folds=2, cut=1.,
               common_ceiling=True, fixed_hard=True, no_pdf=False,
               fixed_scales=False, level=2, start=1., ptj=30.)
    stamps = {"deltar_"+k: str(v) for k, v in options.items()}
    stamps.update(deltar_qcut="1.0", deltar_running="False", deltar_run_hard="False",
                  deltar_dipoles="False", deltar_pdf="True", nevents="200",
                  folding="2 2 1", ptj="30", shower_scale_factor="1.0",
                  mcatnlo_delta="True", settings_source="RunMaterial",
                  parton_shower="PYTHIA8", pdlabel="nn23nlo")
    archive.verify_restored("jet_w2n", cfg, stamps)
    for value in (1, 2):
        v8 = dict(cfg, isr_shape=value)
        stamp = dict(stamps, deltar_isr_shape=str(value))
        archive.verify_restored('jet_shaped', v8, stamp)
        for a, b in [(v8, stamps), (cfg, stamp), (dict(v8, isr_restore=False), stamp)]:
            with pytest.raises(ValueError, match='deltar_isr_shape'):
                archive.verify_restored('jet_shaped', a, b)
    for value in (1, 2, 3):
        v7 = dict(cfg, evolution=value, level=None)
        stamp = dict(stamps, deltar_evolution=str(value), deltar_running="True")
        archive.verify_restored("jet_live", v7, stamp)
        for a, b in [(v7, stamps), (cfg, stamp), (v7, dict(stamp, deltar_evolution="0"))]:
            with pytest.raises(ValueError, match="deltar_evolution"):
                archive.verify_restored("jet_live", a, b)
    for k in stamps:
        with pytest.raises(ValueError, match=k):
            archive.verify_restored("jet_w2n", cfg, {key: v for key, v in stamps.items() if key != k})
    for k, v in dict(deltar_running="True", deltar_hf_guard="False", folding="1 1 1",
                     deltar_pdf="False", ptj="15.0", settings_source="Cards").items():
        with pytest.raises(ValueError, match=k):
            archive.verify_restored("jet_w2n", cfg, dict(stamps, **{k: v}))
    with pytest.raises(ValueError, match="isr_restore"):
        archive.verify_restored("jet_w2n", dict(cfg, isr_restore=False), stamps)
