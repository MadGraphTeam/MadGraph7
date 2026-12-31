"""The matrix elements of the Fortran provider of a subprocess (nlo/provider.py)
as UMAMI libraries with the provisional NLO keys of umami.h. The C++ NLO integrands
take their matrix elements through MatrixElement from these libraries. In an output
with C++ matrix elements (--me_exporter=mg7) the Born and the reals are the libraries
of MadMatrix instead (nlo/madmatrix.py).

The libraries are C++ (fks_provider_umami.cpp of template_files/mg7) and run
the Fortran in worker processes, as MadLoop runs for the loop-induced
processes: the libraries of a P* directory share a pool of processes, from
which each call takes one, so that the threads of madspace evaluate in
parallel. ProviderLibraries writes the data of the subprocess that they need
(fks_provider_libraries.dat), builds them (build_libraries) and loads them.
With merged flavors a subprocess is one of the flavor classes of its directory
(Subprocess of nlo/provider.py), with the names class<k>_<name> for the libraries
below, tables and processes of its own, and evaluates at the FKS configurations of
that class.

One library per matrix element, as at LO, with no FKS rows: the scheme stays
on the side of the caller.

- born: the Born of the subprocess per Born order (squared_orders), amp2 of
  the Born diagrams of the channels of MadFKS (diagram_amp2), the
  colour-correlated Born <T_i . T_j> B of every pair i < j of the coloured
  Born legs, flattened as in umami.h (color_correlated), and the
  spin-correlated Born (spin_correlated) with the polarization of the leg of
  spin_legs replaced by its vector. It reports the signed colour
  representations of the Born legs in the physical leg order.
- real_<r>: the real of the real matrix element r (real_me - 1 of the FKS
  configurations) per NLO order (squared_orders).
- loop: the virtual per NLO order (loop), its finite part and the
  coefficients of 1/eps and 1/eps^2 as MadLoop gives them at the
  renormalization scale of the input scale, the return code of MadLoop
  (loop_return_code, -1 for a point at which it crashed) and the accuracy it
  estimates (loop_accuracy). As in MadFKS the finite part of an order with an
  accuracy worse than 5%, or that is not finite, is zero.
- extra_<e>: the Born of extra counterterm e of the mixed QCD-QED corrections
  per order of that Born (squared_orders) and its spin correlation at the
  mother of the configurations with the counterterm (spin_correlated), the
  Born of MadFKS times the ratio of the identical-particle factors of the Born
  of the subprocess and of the counterterm, which makes it the Born of the
  counterterm with its own factor. Orders that the NLO orders do not reach
  are zero.
- scale: the reference scale of the user (user_dynamical_scale) at the
  kinematics of the real process, as ren_scale, fact_scale1 and fact_scale2,
  for a CustomFunction of type scale.
- born_plain and born_scale: the Born without the spin inputs and output and
  the reference scale at the Born, for the n-body stream of Catani-Seymour.
- color_flows: the weights of the colour flows of the Born
  (color_flow_weights, one per colour flow of the color count), jamp2 of the
  Born as FortranProvider.color_flows gives it, with which MC@NLO picks the
  colour flow of the Born among the leading ones. It takes g_ew = e only.
- born_mcatnlo: the born with color_flow_weights as well, the Born of the
  MC@NLO integrand.
- ew_sudakov: with --ewsudakov, the blocks of the Sudakov approximation of
  the EW corrections per helicity combination of the Born (the provisional
  ew_sudakov outputs of umami.h): the base amplitude squared at the LO1 and
  the LO2, its derivatives with respect to the six parameters of its
  parameter renormalization and its interferences with the interference
  amplitudes, as FortranProvider.ew_sudakov gives them. None without
  --ewsudakov. Its blocks carry e of the model, so it takes g_ew = e only.

The provider gives its blocks at g_s = 1, so the libraries take alpha_s =
1 / (4 pi) and refuse other strong couplings. Its blocks carry e of the model,
from the QED coupling of the counterterms, and the libraries take any g_ew by
multiplying each order with (g_ew / e) to its power of e, so that g_ew = e
gives the blocks as they are and g_ew = 1 gives them without e. They boost
the momenta and the spin vectors to the partonic centre-of-mass frame, as
fks_blocks does, and keep the restrictions of the provider: colour
correlations exist for the pairs MadFKS registers (with two coloured legs at
least), spin correlations for the Born legs that are the mother (a gluon or a
photon) of an FKS configuration, one spin leg per point. The spin-correlated
Born for a transverse vector v (orthogonal to the leg, v^2 = -1 for k_perp of
FKS) is B / 2 + Re(e A) of FortranProvider.spin_correlated, times the square
of the transverse part of v in general, zero for a vector along the leg.
Without a spin leg it is zero. For the Born of an extra counterterm the spin
leg is the mother of any configuration with the counterterm, A its
azimuthal part at the counterterm of the second splitting type (zero for a
quark mother).

UMAMI returns a status code without a message: the libraries print the reason of
an error to stderr, and a worker writes to fks_provider_worker.log of its P*
directory.
"""

import ctypes
import math
import os

import numpy as np

from madgraph.mg7.nlo.madmatrix import madmatrix_libraries
from madgraph.mg7.nlo.provider import build_libraries, write_if_changed

# the coupling of the blocks at g_s = 1
ALPHA_S = 1 / (4 * math.pi)
# the blocks of the statistics of fks_provider_umami.cpp, what it counts for each,
# and the points of the virtual by their stability: stable, stable at higher
# precision, of an accuracy not established or not reached, failed
STATISTICS = ("real", "born", "links", "virtual", "ew_sudakov")
COUNTS = ("requests", "points", "evaluations", "seconds")
LOOP_STATUS = ("stable", "rescued", "uncertain", "failed")
# the libraries of the provider that the Born of MadMatrix replaces
BORNS = ("born", "born_plain", "born_mcatnlo", "color_flows")


class ProviderLibraries:
    """The UMAMI libraries of a FortranProvider (see the module): add_to
    builds them and adds them to a context."""

    def __init__(self, provider, name=None):
        self.provider = provider
        self.name = name or provider.directory
        configurations = provider.configurations
        self.born_orders = len(provider.orders["born"])
        self.nlo_orders = len(provider.orders["nlo"])
        # e of the blocks
        _, alpha, _ = provider.couplings()
        self.e = math.sqrt(4 * math.pi * alpha)
        self.color_representations = born_color_representations(provider)
        colored = [leg for leg, r in enumerate(self.color_representations) if r != 1]
        self.color_pairs = [
            (a, b) for k, a in enumerate(colored) for b in colored[k + 1 :]
        ]
        # colour correlations need two coloured legs
        self.has_color = len(colored) >= 2
        # per configuration its linked Borns, (m, n, pair)
        self._links = [self._linked_borns(c) for c in range(len(configurations))]
        # per Born leg the configuration whose mother it is, a gluon or a
        # photon with that correction in the split orders, one with all linked
        # Borns if there is one, whose Born then comes with them
        self.spin_configuration = {}
        for c, configuration in enumerate(configurations):
            mother = {21: provider.qcd_pos, 22: provider.qed_pos}.get(
                configuration["ij_pdg"]
            )
            if mother is None or mother < 0:
                continue
            leg = mother_leg(configuration)
            first = self.spin_configuration.setdefault(leg, (c, mother))
            if self._complete(c) and not self._complete(first[0]):
                self.spin_configuration[leg] = (c, mother)
        # per real matrix element a configuration of it
        self.real_configuration = {}
        for c, configuration in enumerate(configurations):
            self.real_configuration.setdefault(configuration["real_me"] - 1, c)
        self.real_count = len(provider.fks_configurations["real_flavors"])
        missing = set(range(self.real_count)) - set(self.real_configuration)
        if missing:
            raise ValueError(f"{self.name}: no configuration of the reals {missing}")
        self.extra_count = len(provider.orders.get("extra_born", []))
        self.color_count = provider.color_flow_count()
        # the sizes of the Sudakov approximation of the EW corrections
        self.ew_sudakov = provider.ew_sudakov_info()
        self.names = [
            "born",
            "born_plain",
            "born_mcatnlo",
            "color_flows",
            *(f"real_{r}" for r in range(self.real_count)),
            "loop",
            *(f"extra_{e}" for e in range(self.extra_count)),
            "scale",
            "born_scale",
        ]
        if self.ew_sudakov is not None:
            self.names.append("ew_sudakov")
        # with merged flavors the libraries and their tables of the flavor class
        flavor_class = provider.flavor_class
        self._prefix = "" if flavor_class is None else f"class{flavor_class}_"
        self._tables_path = os.path.join(
            provider.directory,
            (
                "fks_provider_libraries.dat"
                if flavor_class is None
                else f"fks_provider_libraries_class{flavor_class}.dat"
            ),
        )
        self._functions = None
        # the libraries of MadMatrix in their place, and the arguments of the
        # MatrixElement of the Born for its diagrams, vector bosons and flavor
        self._madmatrix = madmatrix_libraries(provider, self.name)
        self._madmatrix_apis = {}
        self.born_options = {}
        if "born" in self._madmatrix:
            self.born_options = dict(
                incoming_count=provider.incoming,
                diagrams=[c["diagram"] - 1 for c in provider.channels()],
                flavor=self._madmatrix["born"][1],
            )
        # per real matrix element the arguments of its MatrixElement
        self.real_options = [
            dict(flavor=self._madmatrix.get(f"real_{r}", (None, -1))[1])
            for r in range(self.real_count)
        ]

    def real_indices(self):
        """Per FKS configuration its real matrix element, an index of
        reals."""
        return [c["real_me"] - 1 for c in self.provider.configurations]

    def spin_legs(self):
        """Per FKS configuration the Born leg of its mother (from 0) for a
        gluon or photon mother whose correction the split orders have, the
        leg of its spin correlation, -1 for the others."""
        legs = []
        for configuration in self.provider.configurations:
            leg = mother_leg(configuration)
            vector = configuration["ij_pdg"] in (21, 22)
            legs.append(leg if vector and leg in self.spin_configuration else -1)
        return legs

    def extra_indices(self):
        """Per FKS configuration its extra counterterm, an index of extras,
        -1 for none."""
        return [c.get("extra_cnt_index", -1) for c in self.provider.configurations]

    def extra_spin_legs(self):
        """Per FKS configuration with an extra counterterm the Born leg of
        its mother (from 0), -1 for the others."""
        return [
            mother_leg(c) if c.get("extra_cnt_index", -1) >= 0 else -1
            for c in self.provider.configurations
        ]

    def add_to(self, context):
        """The MatrixElementApi of the libraries in context: born, reals (a
        list by real matrix element), loop, extras (a list by extra
        counterterm), scale, born_plain (the Born without the spin inputs and
        output), born_scale (the reference scale at the Born), color_flows
        (the weights of the colour flows of the Born), born_mcatnlo (the
        Born with them, for MC@NLO) and ew_sudakov (None without
        --ewsudakov)."""
        directory = self.provider.directory
        write_if_changed(self._tables_path, self._table_text())
        replaced = [name for name in self.names if name in self._madmatrix]
        if "born" in self._madmatrix:
            replaced += BORNS
        names = [name for name in self.names if name not in replaced]
        paths = build_libraries(
            directory, {name: self._prefix + name for name in names}, self.provider.log
        )
        if self._functions is None:
            self._functions = ctypes.CDLL(
                os.path.join(os.path.dirname(directory), "libfks_provider.so")
            )
            self._start = self._counts()
        card = os.path.join(directory, "param_card.dat")
        apis = {
            name: context.load_matrix_element(path, card)
            for name, path in paths.items()
        }
        self._madmatrix_apis = {
            name: context.load_matrix_element(path, card)
            for name, (path, _) in self._madmatrix.items()
        }
        apis.update(self._madmatrix_apis)
        if "born" in self._madmatrix:
            apis.update((name, apis["born"]) for name in BORNS)
            if apis["born"].color_representations() != self.color_representations:
                raise ValueError(f"{self.name}: other colors of the Born of MadMatrix")
        self._loop = apis["loop"]
        return dict(
            born=apis["born"],
            reals=[apis[f"real_{r}"] for r in range(self.real_count)],
            loop=apis["loop"],
            extras=[apis[f"extra_{e}"] for e in range(self.extra_count)],
            scale=apis["scale"],
            born_plain=apis["born_plain"],
            born_scale=apis["born_scale"],
            color_flows=apis["color_flows"],
            born_mcatnlo=apis["born_mcatnlo"],
            ew_sudakov=apis.get("ew_sudakov"),
        )

    def loop(self, sample_helicity):
        """The virtual as the MatrixElement of an NLO integrand, with
        sample_helicity that of one helicity per point, picked by a random
        number of its own, for processes where this is faster
        (provider_pick_helicity of fks_provider.f)."""
        from madspace import MatrixElement as element

        inputs = [
            element.momenta_in,
            element.alpha_s_in,
            element.g_ew_in,
            element.scale_in,
        ]
        if sample_helicity:
            inputs.append(element.random_helicity_in)
        return element(
            self._loop,
            inputs,
            [element.loop_out],
            sample_random_inputs=sample_helicity,
        )

    def _counts(self):
        size = len(STATISTICS) * len(COUNTS)
        values = (ctypes.c_double * (size + len(LOOP_STATUS)))()
        self._functions.fks_provider_statistics(os.fsencode(self._tables_path), values)
        return np.array(values)

    def statistics(self):
        """The calls of the blocks by the libraries since add_to, with those of
        the provider itself, as FortranProvider.statistics: the seconds are
        summed over the threads and those of the links, which come with the
        Born, are in those of the Born. The virtual has the number of points
        by status as well."""
        result = {name: dict(entry) for name, entry in self.provider.statistics.items()}
        if self._functions is None:
            return result
        counts = self._counts() - self._start
        for name, row in zip(STATISTICS, counts.reshape(-1, len(COUNTS))):
            for key, value in zip(COUNTS, row):
                result[name][key] += float(value) if key == "seconds" else int(value)
        status = counts[len(STATISTICS) * len(COUNTS) :]
        result["virtual"]["status"] = dict(zip(LOOP_STATUS, (int(n) for n in status)))
        for name, api in self._madmatrix_apis.items():
            entry = result["born" if name == "born" else "real"]
            calls, points, seconds = api.call_statistics()
            entry["requests"] += calls
            entry["points"] += points
            entry["evaluations"] += points
            entry["seconds"] += seconds
        return result

    def close(self):
        """Ends the worker processes of the libraries, which otherwise stay
        until the context is gone or until they have been idle for some minutes.
        The libraries remain usable, a call starts other processes."""
        if self._functions is not None:
            self._functions.fks_provider_end_workers(os.fsencode(self._tables_path))

    def _linked_borns(self, configuration):
        """The linked Borns of a configuration (from 0) as (m, n, pair), the
        legs of its real process and the index of the pair of coloured Born
        legs."""
        entry = self.provider.configurations[configuration]
        if not entry["need_color_links"]:
            return []
        i_fks = entry["i_fks"]
        links = []
        for m, n in self.provider.link_pairs(configuration):
            pair = tuple(sorted(v - 1 - (v > i_fks) for v in (m, n)))
            if m != n and pair in self.color_pairs:
                links.append((m, n, self.color_pairs.index(pair)))
        return links

    def _complete(self, configuration):
        """Whether a configuration has the linked Borns of all pairs."""
        pairs = {pair for _, _, pair in self._links[configuration]}
        return self.has_color and len(pairs) == len(self.color_pairs)

    def _positions(self, orders, correction=None):
        """The split-order positions of orders, raised by the coupling of a
        correction if given, -1 beyond the NLO orders."""
        positions = []
        for order in orders:
            try:
                positions.append(
                    self.provider.position(order)
                    if correction is None
                    else self.provider.counterterm_position(order, correction)
                )
            except ValueError:
                positions.append(-1)
        return positions

    def tables(self):
        """The numbers of the subprocess for fks_provider_umami.cpp by name,
        FKS configurations and legs of the real process from 1 as in the
        Fortran, the others from 0."""
        provider = self.provider
        fortran = provider.fortran_configurations
        born, nlo = provider.orders["born"], provider.orders["nlo"]
        extra_born = provider.orders.get("extra_born", [])
        tables = dict(
            particles=[provider.particle_count],
            incoming=[provider.incoming],
            positions=[provider.size],
            split_orders=[provider.split_order_count],
            configurations=[provider.fortran_configuration_count],
            first_configuration=[fortran[0] if fortran else 1],
            channels=[provider.fortran_channel_count],
            channel_indices=provider.channel_indices,
            color_flows=[self.color_count],
            e=[self.e],
            color_representations=self.color_representations,
            color_pairs=[len(self.color_pairs)],
            born_positions=self._positions(born),
            nlo_positions=self._positions(nlo),
        )
        if provider.qed_pos >= 0:
            powers = dict(born=born, nlo=nlo)
            powers.update((f"extra_{e}", orders) for e, orders in enumerate(extra_born))
            for name, orders in powers.items():
                tables[f"{name}_e_powers"] = [o[provider.qed_pos] for o in orders]
        # the linked Borns: from the configuration of the Born, or from several
        # that have all pairs together
        linked = any(c["need_color_links"] for c in provider.configurations)
        if linked and provider.qcd_pos < 0:
            raise ValueError(f"{self.name}: no QCD in the split orders")
        complete = [c for c in range(len(self._links)) if self._complete(c)]
        tables["born_configuration"] = (
            [fortran[complete[0]]] if complete else tables["first_configuration"]
        )
        tables["link_positions"] = (
            self._positions(born, provider.qcd_pos) if linked else [-1] * len(born)
        )
        for c in complete:
            tables[f"links_{fortran[c]}"] = [v for link in self._links[c] for v in link]
        seen, configurations = set(), []
        for c, links in enumerate(self._links):
            new = [link for link in links if link[2] not in seen]
            if new:
                seen.update(pair for _, _, pair in new)
                configurations.append(fortran[c])
                tables[f"some_links_{fortran[c]}"] = [v for link in new for v in link]
        tables["link_configurations"] = configurations
        if linked and len(seen) != len(self.color_pairs):
            raise ValueError(f"{self.name}: no colour link of some coloured Born legs")
        for leg, (c, mother) in self.spin_configuration.items():
            positions = self._positions(born, mother)
            tables[f"spin_{leg}"] = [fortran[c], mother, *positions]
        for r, c in self.real_configuration.items():
            tables[f"real_{r}"] = [fortran[c]]
        for e in range(self.extra_count):
            # the configurations with the counterterm take the same columns
            columns = {
                c: [column[1:] for column in provider.extra_columns(c)]
                for c, entry in enumerate(provider.configurations)
                if entry.get("extra_cnt_index", -1) == e
            }
            if not columns:
                raise ValueError(
                    f"{self.name}: no configuration of extra counterterm {e}"
                )
            first = min(columns)
            if any(column != columns[first] for column in columns.values()):
                raise ValueError(
                    f"{self.name}: the configurations of extra counterterm {e} take "
                    "different orders of its Born"
                )
            row, _, factor = columns[first][0]
            tables[f"extra_{e}"] = [fortran[first], row, factor]
            tables[f"extra_{e}_positions"] = [
                -1 if position is None else position
                for _, position, _ in columns[first]
            ]
        if self.ew_sudakov is not None:
            tables["helicity_count"] = [self.ew_sudakov["helicity_count"]]
            tables["interference_count"] = [self.ew_sudakov["interference_count"]]
        return tables

    def _table_text(self):
        # repr gives every digit
        def text(value):
            return repr(float(value)) if isinstance(value, float) else str(int(value))

        lines = (
            " ".join([name, *(text(v) for v in values)])
            for name, values in self.tables().items()
        )
        return "\n".join(lines) + "\n"


def matrix_element_calls(provider, libraries):
    """The calls of the matrix elements of a provider and of its libraries, None
    before they are made."""
    return provider.statistics if libraries is None else libraries.statistics()


def close_matrix_elements(provider, libraries):
    """Ends the processes of a provider and of its libraries, None before they
    are made."""
    if libraries is not None:
        libraries.close()
    provider.close()


def mother_leg(configuration):
    """The Born leg of the mother of an FKS configuration (from 0)."""
    i_fks, j_fks = configuration["i_fks"], configuration["j_fks"]
    return j_fks - 1 - (j_fks > i_fks)


def born_color_representations(provider):
    """The signed colour representation of each Born leg (1, 3, -3 or 8) in
    the physical leg order, as UMAMI_META_COLOR_REPRESENTATIONS gives it, from
    the real legs of the first configuration that emits a gluon or a photon,
    which leaves its mother with the representation of j_fks. The
    configurations give the representations of the particles."""
    for configuration in provider.configurations:
        i_fks = configuration["i_fks"]
        if configuration["real_pdgs"][i_fks - 1] in (21, 22):
            colors = list(configuration["real_colors"])
            del colors[i_fks - 1]
            return colors
    raise ValueError("no FKS configuration that emits a gluon or a photon")
