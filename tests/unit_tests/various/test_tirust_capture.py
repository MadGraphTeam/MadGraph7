"""Pure tests of the TIRust capture/replay tooling (no bridge, compiler or physics)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools" / "tirust_capture"


def load(name):
    spec = importlib.util.spec_from_file_location("tirust_capture_" + name, TOOLS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trace = load("tirust_trace")
prepare = load("prepare_replay")
gate = load("dd_gate")


def dp_record(n, rank, status=0, check=0, inputs=True, output=None):
    data = bytes([1]) + struct.pack("<7id", n, rank, 0, 1, check, 1, status, 1e-6)
    if not inputs:
        return data + bytes([0])
    data += bytes([1])
    data += struct.pack(f"<{4 * n}d", *range(4 * n))
    data += struct.pack(f"<{n * n}d", *([0.5] * n * n))
    data += struct.pack(f"<{2 * n}d", *([1.0, -0.0] * n))
    data += struct.pack("<d", 91.0)
    olen = 0 if status else 4 * trace.coefficient_count(rank)
    data += struct.pack("<Q", olen)
    values = output if output is not None else [float(k) for k in range(2 * olen)]
    return data + struct.pack(f"<{2 * olen}d", *values)


def qp_record(n, rank, status=0, with_inputs=False):
    data = bytes([5 if with_inputs else 2]) + struct.pack("<7id", n, rank, 0, 1, 0, 1, status, 2e-6)
    if with_inputs:
        records = [b"a" * 64 * 4 * n, b"b" * 64 * n * n, b"c" * 128 * n, b"d" * 64]
        data += struct.pack("<4Q", *map(len, records)) + b"".join(records)
        out = b"" if status else b"e" * 128
        data += struct.pack("<Q", len(out)) + out
    return data


def register(n, rank):
    return bytes([3]) + struct.pack("<3id", n, rank, 0, 1e-3)


def clear():
    return bytes([4]) + struct.pack("<d", 1e-7)


class TraceFormatTests(unittest.TestCase):
    def test_coefficient_counts_match_madloop(self):
        self.assertEqual([trace.coefficient_count(r) for r in range(7)], [1, 5, 15, 35, 70, 126, 210])

    def test_round_trip_all_record_kinds(self):
        data = (register(3, 2) + dp_record(3, 2) + dp_record(4, 3, status=1) + qp_record(2, 1)
                + qp_record(2, 1, with_inputs=True) + clear() + dp_record(2, 0, check=1, inputs=False) + clear())
        records = trace.parse_bytes(data)
        self.assertEqual([r["kind"] for r in records], [3, 1, 1, 2, 5, 4, 1, 4])
        first = records[1]
        self.assertEqual(first["shifts"], tuple(float(k) for k in range(12)))
        self.assertEqual(first["mu2"], 91.0)
        self.assertEqual(first["output_length"], 4 * 15)
        self.assertEqual(len(first["output"]), 2 * 4 * 15)
        self.assertEqual(records[2]["output_length"], 0)
        self.assertEqual(records[4]["scale"], b"d" * 64)
        self.assertFalse(records[6]["has_inputs"])

    def test_summary_counts_segments_and_failures(self):
        data = (register(3, 2) + dp_record(3, 2) + dp_record(3, 2, status=1) + clear()
                + dp_record(3, 2, check=1) + qp_record(3, 2) + clear() + clear())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.1"
            path.write_bytes(data)
            summary = trace.summarize(path)
        self.assertEqual(summary["segments"], 2)
        self.assertEqual(summary["totals"]["dp"], 3)
        self.assertEqual(summary["totals"]["dp_failed"], 1)
        self.assertEqual(summary["segments_with_dp_failures"], 1)
        self.assertEqual(summary["segments_with_qp_calls"], 1)
        self.assertEqual(summary["by_key"]["dp:n3:r2:check1"]["calls"], 1)
        self.assertEqual(summary["registrations"], [[3, 2, 0]])

    def test_truncated_and_inconsistent_records_are_rejected(self):
        whole = dp_record(3, 2)
        with self.assertRaises(trace.TraceError):
            trace.parse_bytes(whole[:-8])
        with self.assertRaises(trace.TraceError):
            trace.parse_bytes(bytes([9]))
        bad = bytearray(dp_record(3, 2, status=1))
        bad[-8:] = struct.pack("<Q", 60)
        with self.assertRaises(trace.TraceError):
            trace.parse_bytes(bytes(bad))


class ReplayPreparationTests(unittest.TestCase):
    SOURCE = "EmbedderOptions { precision_tiers: true, tier_margin_bits: 0, double_double_headroom_bits: 26, .. }"

    def test_headroom_override_changes_only_that_setting(self):
        text, previous = prepare.set_headroom(self.SOURCE, 40)
        self.assertEqual(previous, 26)
        self.assertEqual(text, self.SOURCE.replace("bits: 26", "bits: 40"))
        self.assertEqual(prepare.production_headroom(self.SOURCE), 26)

    def test_headroom_override_is_strict(self):
        with self.assertRaises(ValueError):
            prepare.set_headroom(self.SOURCE + self.SOURCE, 40)
        with self.assertRaises(ValueError):
            prepare.set_headroom("no setting", 40)
        with self.assertRaises(ValueError):
            prepare.set_headroom(self.SOURCE, 106)

    def test_vendor_bridge_has_one_production_headroom(self):
        self.assertIsInstance(prepare.production_headroom((ROOT / "vendor/tirust/src/lib.rs").read_text()), int)

    def test_replay_build_leaves_cargo_build_dir_to_the_environment(self):
        # Shared build hosts may require Cargo intermediates in a site cache.
        with tempfile.TemporaryDirectory() as tmp:
            sources, workspace = Path(tmp) / "sources", Path(tmp) / "replay"
            (sources / "crates" / "iregi-rust").mkdir(parents=True)
            (sources / "crates" / "iregi-rust" / "Cargo.toml").write_text("[package]\n")

            def cargo(command, cwd, env, check):
                binary = workspace / "target" / "replay" / "replay"
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_bytes(b"replay")

            for build_dir in (None, str(Path(tmp) / "site-build-cache")):
                with self.subTest(build_dir=build_dir), mock.patch.dict(os.environ), \
                        mock.patch.object(prepare.subprocess, "run", side_effect=cargo) as run:
                    os.environ.pop("CARGO_BUILD_BUILD_DIR", None)
                    if build_dir:
                        os.environ["CARGO_BUILD_BUILD_DIR"] = build_dir
                    prepare.prepare(workspace, sources, "h26", build=True)
                    env = run.call_args.kwargs["env"]
                    self.assertEqual(env.get("CARGO_BUILD_BUILD_DIR"), build_dir)
                    self.assertEqual(env["CARGO_TARGET_DIR"], str(workspace.resolve() / "target"))

    def test_manifest_points_at_local_sources_and_pinned_symbolica(self):
        revision = prepare.symbolica_revision()
        manifest = prepare.cargo_manifest("/w/bridge-h40", "/w/sources/tirust", revision)
        self.assertIn('madloop-tirust = { path = "/w/bridge-h40", features = ["poles-only"] }', manifest)
        self.assertIn('iregi-rust = { path = "/w/sources/tirust/crates/iregi-rust" }', manifest)
        self.assertEqual(manifest.count(revision), 3)
        self.assertIn("[profile.replay]", manifest)


def call(i, delta, *, seg=0, n=4, rank=3, status=0, rec_status=0, identical=True, error=0.0):
    return {"i": i, "seg": seg, "n": n, "rank": rank, "check": 0, "rec_status": rec_status, "status": status,
            "delta": delta, "identical": identical, "max_rel": error, "max_comp_rel": error}


DIRECT = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
DD = [0, 1, 1, 0, 0, 0, 0, 1, 0, 0]
T256 = [0, 1, 0, 1, 0, 0, 0, 0, 1, 0]


# Models how `cargo metadata` resolves the directories the script asks about:
# CARGO_HOME's config.toml, the environment, and {cargo-cache-home}.
FAKE_CARGO = """\
import json, os, sys, tomllib
from pathlib import Path
if os.environ.get("FAKE_CARGO_FAILS"):
    sys.exit(101)
home = Path(os.environ.get("CARGO_HOME") or Path(os.environ["HOME"]) / ".cargo")
config = tomllib.loads((home / "config.toml").read_text()) if (home / "config.toml").is_file() else {}
build = config.get("build", {})
root = Path.cwd() / "vendor" / "tirust"
target = (os.environ.get("CARGO_TARGET_DIR") or os.environ.get("CARGO_BUILD_TARGET_DIR")
          or build.get("target-dir") or str(root / "target"))
build_dir = os.environ.get("CARGO_BUILD_BUILD_DIR") or build.get("build-dir") or target
print(json.dumps({"target_directory": target, "workspace_root": str(root),
                  "build_directory": build_dir.replace("{cargo-cache-home}", str(home))}))
"""


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class EnvironmentScriptTests(unittest.TestCase):
    """tools/tirust_env.sh may choose CARGO_HOME but never Cargo's build-dir."""
    TOOLS = ("rustc cc gcc c++ gfortran ar make patch m4 cmake pkg-config "
             "typst pdftoppm curl wget").split()
    LOCAL_HOME = str(ROOT / ".tirust-build" / "cargo-home")
    LOCAL_TARGET = str(ROOT / ".tirust-build" / "target")
    SITE = "/site/{workspace-path-hash}"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stubs = self.root / "bin"
        self.stubs.mkdir()
        for tool in self.TOOLS:  # The script only checks that each tool exists.
            (self.stubs / tool).write_text("#!/bin/sh\nexit 0\n")
            (self.stubs / tool).chmod(0o755)
        (self.stubs / "python3").symlink_to(sys.executable)
        (self.stubs / "cargo").write_text(f"#!{sys.executable}\n" + FAKE_CARGO)
        (self.stubs / "cargo").chmod(0o755)

    def source(self, cargo_config=None, path=None, **environment):
        home = self.root / "home"
        shutil.rmtree(home, ignore_errors=True)
        (home / ".cargo").mkdir(parents=True)
        if cargo_config is not None:
            (home / ".cargo" / "config.toml").write_text(cargo_config)
        environment = dict(environment, HOME=str(home), PATH=path or f"{self.stubs}:{os.environ['PATH']}",
                           MPLCONFIGDIR=str(self.root / "mpl"), SYMBOLICA_LOCK_DIR=str(self.root / "locks"))
        script = ('set -u; source "$1" >/dev/null || exit 1; '
                  'for v in CARGO_HOME CARGO_BUILD_BUILD_DIR CARGO_TARGET_DIR; do echo "${!v-unset}"; done')
        # --norc and no inherited stdin: a shell that believes sshd started it reads
        # the host's bashrc, which may export site Cargo settings.
        result = subprocess.run([shutil.which("bash"), "--norc", "--noprofile", "-c", script, "bash",
                                 str(ROOT / "tools" / "tirust_env.sh")], env=environment,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, check=True)
        return result.stdout.splitlines()

    def test_local_cargo_home_only_where_cargo_resolves_the_same_directories(self):
        site, local, target = self.SITE, self.LOCAL_HOME, self.LOCAL_TARGET
        cache_home = "{cargo-cache-home}/build/{workspace-path-hash}"
        for config, environment, expected in (
                (None, {}, [local, "unset", target]),
                ('[net]\noffline = true\n# build-dir = "/old"\n', {}, [local, "unset", target]),
                # A build-dir only ~/.cargo/config.toml sets, in any TOML form.
                (f'[build]\nbuild-dir = "{site}"\n', {}, ["unset", "unset", target]),
                (f'build = {{ "build-dir" = "{site}" }}\n', {}, ["unset", "unset", target]),
                # An exported build-dir does not depend on CARGO_HOME ...
                (f'[build]\nbuild-dir = "{site}"\n', {"CARGO_BUILD_BUILD_DIR": site}, [local, site, target]),
                # ... unless it is based on the Cargo home.
                (None, {"CARGO_BUILD_BUILD_DIR": cache_home}, ["unset", cache_home, target]),
                (f'[build]\nbuild-dir = "{site}"\n', {"CARGO_HOME": "/cargo"}, ["/cargo", "unset", target]),
                (None, {"CARGO_HOME": "/cargo", "CARGO_BUILD_BUILD_DIR": site}, ["/cargo", site, target]),
                # A configured target-dir is exported instead of the default.
                ('[build]\ntarget-dir = "/site-target"\n', {}, ["unset", "unset", "/site-target"]),
                (None, {"CARGO_BUILD_TARGET_DIR": "/cbtd"}, [local, "unset", "/cbtd"]),
                (None, {"CARGO_TARGET_DIR": "/ctd"}, [local, "unset", "/ctd"]),
                # When Cargo cannot tell, keep its own home and the old target default.
                (None, {"FAKE_CARGO_FAILS": "1"}, ["unset", "unset", target])):
            with self.subTest(config=config, environment=environment):
                self.assertEqual(self.source(config, **environment), expected)

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required")
    def test_real_cargo_keeps_a_build_dir_set_only_in_the_users_cargo_home(self):
        real = self.root / "real-bin"
        real.mkdir()
        (real / "cargo").symlink_to(shutil.which("cargo"))
        (self.stubs / "cargo").unlink()
        path = f"{real}:{self.stubs}:{os.environ['PATH']}"
        rustup = {"RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup"))}
        build = str(self.root / "site" / "{workspace-path-hash}")
        self.assertEqual(self.source(None, path, **rustup)[:2], [self.LOCAL_HOME, "unset"])
        for config in (f'[build]\nbuild-dir = "{build}"\n', f'build = {{ build-dir = "{build}" }}\n'):
            with self.subTest(config=config):
                self.assertEqual(self.source(config, path, **rustup)[:2], ["unset", "unset"])


class DoubleDoubleGateTests(unittest.TestCase):
    def write(self, directory, name, rows):
        path = Path(directory) / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_reference_errors_on_dd_calls_decide_the_gate(self):
        with tempfile.TemporaryDirectory() as d:
            production = self.write(d, "p", [call(0, DIRECT), call(1, DD), call(2, DD, seg=1)])
            reference = self.write(d, "r", [call(0, DIRECT), call(1, T256, identical=False, error=3e-12),
                                            call(2, T256, seg=1)])
            result = gate.analyse(production, [("h105", reference)])
        self.assertTrue(result["qualified"])
        report = result["references"]["h105"]
        self.assertEqual(result["dd_calls"], 2)
        self.assertEqual(report["dd_calls_compared"], 2)
        self.assertEqual(report["bit_identical"], 1)
        self.assertEqual(report["above_flag"], 1)
        self.assertEqual(report["above_fail"], 0)
        self.assertEqual(report["flagged"][0]["i"], 1)

    def test_large_error_or_status_change_fails(self):
        with tempfile.TemporaryDirectory() as d:
            production = self.write(d, "p", [call(0, DD), call(1, DD)])
            reference = self.write(d, "r", [call(0, T256, identical=False, error=2e-9),
                                            call(1, T256, status=1, identical=False, error=None)])
            result = gate.analyse(production, [("h40", reference)])
        self.assertFalse(result["qualified"])
        self.assertEqual(result["references"]["h40"]["above_fail"], 2)

    def test_nondeterministic_production_replay_is_not_qualified(self):
        with tempfile.TemporaryDirectory() as d:
            production = self.write(d, "p", [call(0, DD, identical=False, error=1e-16)])
            reference = self.write(d, "r", [call(0, T256)])
            result = gate.analyse(production, [("h40", reference)])
        self.assertFalse(result["qualified"])

    def test_reference_without_higher_tier_is_counted_not_compared(self):
        with tempfile.TemporaryDirectory() as d:
            production = self.write(d, "p", [call(0, DD)])
            reference = self.write(d, "r", [call(0, DD)])
            report = gate.analyse(production, [("h40", reference)])["references"]["h40"]
        self.assertEqual(report["dd_calls_compared"], 0)
        self.assertEqual(report["dd_calls_still_dd_in_reference"], 1)
        self.assertEqual(report["dd_calls_without_higher_tier_in_reference"], 1)

    def test_misaligned_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            production = self.write(d, "p", [call(0, DD)])
            reference = self.write(d, "r", [call(0, T256, seg=3)])
            with self.assertRaises(ValueError):
                gate.analyse(production, [("h40", reference)])


if __name__ == "__main__":
    unittest.main()
