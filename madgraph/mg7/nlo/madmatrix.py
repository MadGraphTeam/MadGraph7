"""The matrix elements of MadMatrix of an NLO output with C++ matrix elements
(output --me_exporter=mg7) for the integrands of madspace, in place of the libraries
of the Fortran provider (nlo/libraries.py). They evaluate batches of points in the
threads of madspace, without a worker process.

The P* directory names them in nlo_born_manifest.json and nlo_real_manifest.json,
and the run that compiled the output puts them into lib. The Born gives the squared
orders, amp2 of all its diagrams (the channels of MadFKS take some of them, see
MatrixElement of madspace), the color-correlated Borns, the weights of the color
flows and the helicity-flip interferences, from which MatrixElement takes the spin
correlation. The virtual, the extra counterterms, the Sudakov approximation and the
scale of the user stay with the provider, whose virtual is then that of the output
as well, in C++, in the worker processes, since its reductions keep global state."""

import json
import os
import re

REAL_BACKEND = "nlo_real_backend.inc"
BORN_BACKEND = os.path.join("Source", "BornSupport", "mc_born_madmatrix_build.inc")


def _constant(path, name):
    """The value of a character constant of a Fortran include file."""
    with open(path) as f:
        return re.search(rf"\b{name}\s*=\s*[\"']([^\"']*)[\"']", f.read()).group(1)


def _supported(entry, orders, wanted):
    """Whether a library gives the squared orders wanted, in their order, at any
    couplings: none with couplings that run or that do not scale with g."""
    return (
        [list(o) for o in orders] == [list(o) for o in wanted]
        and not entry.get("running")
        and not entry.get("physical_g")
    )


def madmatrix_libraries(provider, name):
    """The paths of the libraries of MadMatrix that can take the place of those of a
    provider, born and real_<r> by real matrix element, none for an output with
    Fortran matrix elements."""
    directory = provider.directory
    paths = {}
    manifests = {}
    for kind in ("born", "real"):
        path = os.path.join(directory, f"nlo_{kind}_manifest.json")
        if not os.path.isfile(path):
            return {}
        with open(path) as f:
            manifests[kind] = json.load(f)
    born, real = manifests["born"], manifests["real"]
    if len(born["flavours"]) > 1:
        raise NotImplementedError(
            f"{name}: matrix elements with several flavors, write the output after "
            "set nlo_flavor_grouping False and generate"
        )
    root = os.path.dirname(os.path.dirname(os.path.realpath(directory)))
    build = os.path.join(root, BORN_BACKEND)

    def path(entry, model, backend):
        # as the loaders of the output, nlo_real_bridge.cc and mc_born_madmatrix.f90
        file = "libmadmatrix{}_{}_{}_{}_{}.so".format(
            _constant(build, "mmb_libtag"),
            model,
            entry["library_process_id"],
            backend,
            _constant(build, "mmb_fptype"),
        )
        result = os.path.join(root, "lib", file)
        if not os.path.isfile(result):
            raise FileNotFoundError(f"{name}: no {result}, compile the output")
        return result

    if not born.get("fortran_reason") and _supported(
        born, born["squared_orders"], provider.orders["born"]
    ):
        paths["born"] = path(
            born, born["library_model"], _constant(build, "mmb_default_backend")
        )
    backend = _constant(os.path.join(directory, REAL_BACKEND), "default_backend")
    for r, entry in enumerate(real["real_matrix_elements"]):
        if _supported(entry, entry["local_squared_orders"], provider.orders["nlo"]):
            paths[f"real_{r}"] = path(entry, real["library_model"], backend)
    return paths
