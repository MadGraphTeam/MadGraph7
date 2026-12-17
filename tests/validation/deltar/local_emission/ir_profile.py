"""Map a Pythia Simple shower profile to the 13 TeV QCD benchmark.

Only the ISR regularisation and the massive gluon threshold are imported.
Scale choices and shower couplings in the run card remain independent.
"""
import hashlib
import math


def read_record(data):
    fields = {}
    end = False
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if end:
            raise ValueError("trailing data after end of shower profile")
        if line == "end":
            end = True
            continue
        key, sep, value = (s.strip() for s in line.partition("="))
        if not key or not sep or key in fields or not value:
            raise ValueError(f"malformed or duplicate shower field {key!r}")
        fields[key] = value
    if not end or fields.get("format") != "1":
        raise ValueError("missing end marker or unknown shower profile format")
    return fields


def scales(data):
    record = read_record(data)

    def number(name):
        try:
            value = float(record[name])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"missing or invalid {name}") from exc
        if not math.isfinite(value) or value < 0.:
            raise ValueError(f"nonfinite or negative {name}")
        return value

    # The validation process fixes the beams and uses MCmasses_PYTHIA8.inc.
    # Its ISR evolution variable is the global recoil reconstruction.
    expected = {"beams.idA": 2212, "beams.idB": 2212,
                "beams.eA": 6500., "beams.eB": 6500., "beams.eCM": 13000.,
                "isr.qcd": 1, "fsr.qcd": 1, "isr.dipoleRecoil": 0,
                "isr.mc": 1.5, "isr.mb": 4.8, "fsr.mc": 1.5, "fsr.mb": 4.8,
                "isr.forcedCharm": math.sqrt(2)*1.5,
                "isr.forcedBottom": math.sqrt(2)*4.8}
    for key, value in expected.items():
        if not math.isclose(number(key), value, rel_tol=1.e-10):
            raise ValueError(f"{key} incompatible with the pp benchmark")
    return {"pt0": number("isr.pT0"), "fsr_ptmin": number("fsr.pTmin"),
            "isr_ptmin": number("isr.pTmin"), "pythia": number("pythia.version"),
            "sha256": hashlib.sha256(data).hexdigest()}


def configure(args):
    """Keep unprofiled CLI defaults, reject ambiguous profile overrides."""
    if args.ir_profile is None:
        for name in ("pt0", "fsr_ptmin"):
            if getattr(args, name) is None:
                setattr(args, name, 0.)
        return
    if args.mode != 3 or args.ordering not in (1, 2):
        raise ValueError("--ir-profile requires --mode 3 --ordering 1 or 2")
    info = scales(args.ir_profile.read_bytes())
    for key in ("pt0", "fsr_ptmin"):
        value = getattr(args, key)
        if value is not None and value != info[key]:
            raise ValueError(f"explicit {key} conflicts with shower profile")
    args.pt0, args.fsr_ptmin = info["pt0"], info["fsr_ptmin"]
    args.ir_scales = info
