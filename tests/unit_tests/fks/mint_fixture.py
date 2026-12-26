"""Runtime modules for MINT tests that do not export a physical subprocess."""
from pathlib import Path


TEMPLATES = Path(__file__).resolve().parents[3] / "Template/NLO/SubProcesses"


def mint_runtime_modules(work):
    # The generic integrator imports the vector driver's storage. Its allocator
    # requires process-specific dimensions, and these tests never call it.
    driver = (TEMPLATES / "driver.f90").read_text()
    declarations = driver[:driver.index("public :: allocate_storage")]
    data = work / "driver_storage.f90"
    data.write_text(declarations + "\nend module driver_vec\n")
    # mc_finite provides is_finite, the finiteness test of the NLO code, to
    # the MINT modules compiled after these.
    # fo_MC_integer (mint_module) calls get_MC_integer of MC_integer.f, which
    # these tests never reach.
    stub = work / "mc_integer_stub.f90"
    stub.write_text("subroutine get_MC_integer(this_dim,niint,iint,vol)\n"
                    "integer this_dim,niint,iint\ndouble precision vol\n"
                    "stop 99\nend subroutine\n")
    return [str(TEMPLATES.parent / "Source/BornSupport/mc_finite.f90"),
            str(data), str(TEMPLATES / "mc_decision_ledger.f90"),
            str(TEMPLATES / "mc_batch_trace.f90"), str(stub)]
