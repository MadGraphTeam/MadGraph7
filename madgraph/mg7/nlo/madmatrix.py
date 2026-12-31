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
as well, in C++, in the worker processes, since its reductions keep global state.

With merged flavors (nlo_flavor_grouping) a library evaluates all the flavors of a
P* directory, and the drivers take a subprocess per flavor class of it (Subprocess of
provider.py), whose matrix elements get the index of its flavor."""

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


def _flavor_index(flavors, pdgs, name):
    """The index of a flavor among those of a library, -1 for a library of one."""
    if len(flavors) == 1:
        return -1
    if list(pdgs) not in flavors:
        raise ValueError(f"{name}: no matrix element of MadMatrix for {pdgs}")
    return flavors.index(list(pdgs))


def madmatrix_libraries(provider, name):
    """The libraries of MadMatrix that can take the place of those of a provider, born
    and real_<r> by real matrix element, none for an output with Fortran matrix
    elements: per name the path and the index of the flavor, -1 for a library of
    one."""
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
    configurations = provider.fks_configurations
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
        paths["born"] = (
            path(born, born["library_model"], _constant(build, "mmb_default_backend")),
            _flavor_index(born["flavours"], configurations["born_pdgs"], name),
        )
    backend = _constant(os.path.join(directory, REAL_BACKEND), "default_backend")
    entries = real["real_matrix_elements"]
    if "real_matrix_elements" in configurations:
        # those of the flavor class
        entries = [
            entries[r["matrix_element"] - 1]
            for r in configurations["real_matrix_elements"]
        ]
    for r, entry in enumerate(entries):
        if _supported(entry, entry["local_squared_orders"], provider.orders["nlo"]):
            paths[f"real_{r}"] = (
                path(entry, real["library_model"], backend),
                _flavor_index(
                    entry["local_flavours"], configurations["real_flavors"][r][0], name
                ),
            )
    return paths
