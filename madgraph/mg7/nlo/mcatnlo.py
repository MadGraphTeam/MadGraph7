"""The MC@NLO integrand of madspace on an aMC@NLO output: per subprocess (a P*
directory) and Born channel of MadFKS the MCatNLOChannelIntegrand of
madspace, with the matrix elements of the Fortran provider (nlo/provider.py)
as UMAMI libraries (nlo/libraries.py) and the PDFs, alpha_s, scales and cuts
of the run card, as sigintF of driver_mintMC.f evaluates a point: the
explicit sum over the FKS configurations (FKSExplicitSum), the MC
counterterms at the sampled color flow of the Born (MCSubtractionAtFixedFlow),
the S event of each flavor of the Born and the H event of each configuration
and real flavor. MCatNLORun integrates them through the C++ event generator
of madspace (MCatNLOIntegrand), as the grid setup of an MC@NLO run of MG5aMC:

    python -m madgraph.mg7.nlo.mcatnlo OUTPUT [--name RUN] [--accuracy ACC]
        [--madnis-batches N] [--events N] [--max-overweight F]

with the cross section and the ABS cross section in the info.json of the run
and, with events, unweighted events in events.lhe of the run, as the event
step of MG5aMC writes them: each point gives one of its S and H events,
picked with the probability of its absolute value (pick_unweight_contr of
MadFKS), with the ABS cross section as weight and the sign of the picked
one, the colors of the S event (the Born flow) or of the H event, the
shower scale of the event as SCALUP and the alpha of QED of the model as
AQEDUP. The maximum weight of a channel leaves the points with a part F of
the cross section above it (MAX_OVERWEIGHT by default). Their events keep
the larger weight, so that the events stay unbiased, where MG5aMC cuts off
what is above its bound. The LHE file has IDWTUP -4, the
#aMCatNLO line of MadFKS after the particles of every event (1 for S, 2 for
H events, with i_fks and j_fks) and the <MCatNLOMatching> block that the
shower interface of MG5aMC reads. The events are on the masses of the
shower (MCmasses_<shower>.inc) as put_on_MC_mshell of MadFKS puts them: each
event regenerated at its random numbers with the masses of its flavors, then
the radiated pair of an H event and the incoming partons on their masses,
the event of MadGraph where that fails (mass_shell).

A point is a Born of the channel and the variables of the radiation, which
every FKS configuration shares. The Born mapping is that of the channel
without the floor on sqrt(s_hat) of the final-state emitters (one Born for
all configurations, as MadFKS checks with FKSExplicitSum), with the bound of
the cuts on s_hat as the lower bound of the real emission of the incoming
emitters and as the shift of the sampling of s_hat. An incoming emitter
samples xi_hat = r^2 by default, and log(1 - xi) as MadGraph7
(isr_xi_hat_log) with xi_sampling "logarithmic", so that a point reaches the
events of MadFKS at the random numbers of MINT for the radiation. The n-body
part is spread over the radiation with the quadratic sampling either way, as
MadFKS does. With the logarithmic sampling the S events so combine the
n-body part and the real emission at different densities, which raises the
ABS cross section (4.7% for p p > e+ e-, so more negative weights) and the
errors (see FKSRun of nlo.fks for when it pays off).

With mcatnlo_delta of the run card (Pythia8 only, as MadFKS) the integrand
is that of MC@NLO-Delta (arXiv:2002.12716): the no-emission probability of
the Sudakov tables of SubProcesses/sudakov.f of the output in place of
bogus_probne_fun (compute_delta of MadFKS, MCatNLODelta of madspace), and
the events carry the starting scales of the shower per pair of color
connected particles as the scalup_i_j attributes of <scales>, with SCALUP -1
for the H events, as MadFKS writes them for
Beams:setDipoleShowerStartingScalesFromLHEF of Pythia8.

With --madnis-batches the grid iterations adapt the VEGAS grids and the
virtual trick, a MadNIS training of that many batches per subprocess turns
each grid into a Flow (NLORun of nlo.core), and the integration and the
events take the flows. The flows learn the sum of the absolute values of the
S and H events without the virtual, the weight that the grids adapt to and
the unweighting takes. The random numbers of the color flow, the shower
scale and the choice of the event stay uniform.

Covered: QCD corrections of hadron or lepton beams, Pythia8 and Herwig7
(Herwig7 without a massive outgoing emitter, as MadFKS), MC@NLO-Delta with
Pythia8. Not covered yet: dressed leptons, elastic photons, QED
corrections, extra counterterms, tagged photons, the scale of the user, the
Sudakov approximation of the EW corrections and the resonance-local recoil.
"""

import argparse
import logging
import math
import os

from madgraph.mg7.nlo.core import (
    NLORun,
    born_cuts,
    born_topology,
    check_dressed,
    flag,
    integer,
    madspace,
    real,
    run_cuts,
    scale_parameters,
)
from madgraph.mg7.nlo.fks import XI_SAMPLINGS, check_xi_sampling
from madgraph.mg7.nlo.provider import FortranProvider, subprocess_name

SHOWERS = ("PYTHIA8", "HERWIG7")
# the part of the cross section in points above the maximum weights of the
# channels. The S and H events have rare large weights, so that a smaller part
# costs many points: with 1% p p > e+ e- j takes 3 times as many as with 3%, for
# events with 4% more statistical power
MAX_OVERWEIGHT = 0.03
# the LHAPDF numbers of the PDF sets of pdlabel (setrun.f of the NLO template)
PDF_SETS = {"nn23lo": 246800, "nn23lo1": 247000, "nn23nlo": 244800}
# the Sudakov tables of MC@NLO-Delta by the path of their source
_SUDAKOV = {}


def sudakov_tables(directory, context):
    """The MCatNLOSudakov of the Sudakov tables of MC@NLO-Delta of the output
    of a subprocess directory (SubProcesses/sudakov.f), read once per output,
    with their globals defined in the context."""
    from madspace.nlo.mcatnlo import read_sudakov

    path = os.path.realpath(
        os.path.join(os.path.dirname(os.path.normpath(directory)), "sudakov.f")
    )
    if path not in _SUDAKOV:
        _SUDAKOV[path] = read_sudakov(path)
    sudakov = _SUDAKOV[path]
    if not context.global_exists("mcatnlo_sudakov_values"):
        sudakov.initialize_globals(context)
    return sudakov


def amcatnlo_line(event_kind, i_fks=0, j_fks=0):
    """The #aMCatNLO line of an event of MadFKS (format 201 of write_event.f
    without reweighting): 1 for an S event, 2 for an H event, i_fks, j_fks,
    the father of the FKS pair (j_fks), the color partner (0, it is drawn
    per event) and the unused scales and reweighting entries."""
    father = min(i_fks, j_fks)
    zero = f"{0.0:14.8E}"
    return (
        f"#aMCatNLO {event_kind} {i_fks:2d} {j_fks:2d} {father:2d} {0:2d}"
        f" {zero} {zero}  {0:2d} {0:2d} {0:2d}" + f" {zero}" * 5
    )


class MCatNLOSubprocessIntegrand:
    """The MC@NLO integrand of one subprocess (a P* directory) of an aMC@NLO
    output, per Born channel of MadFKS, as nlo.core runs it.

    Args:
        directory: the P* directory.
        run_card: the run card by lower-case names (read_run_card of
            nlo.core), with parton_shower the shower.
        param_card: the param card as read_param_card of nlo.core gives it.
        couplings: the Couplings of the run (nlo.core).
        context: the context of the libraries.
        n_f, n_l: the light quarks and massless leptons of the model.
        color_flows: the color flows of the Born and whether each is
            leading, those of fks_configurations.json by default
            (born_color_flows of madspace.nlo.mcatnlo).
        configurations: the content of fks_configurations.json in place of
            that of the subprocess, with the same FKS configurations and
            matrix elements, for its flavors.
        xi_sampling: the sampling of xi of an incoming emitter, "quadratic"
            (xi_hat = r^2) or "logarithmic" (log(1 - xi), as MadGraph7), see
            the module.

    Raises:
        NotImplementedError: for what the module does not cover.
    """

    # the probabilities of a choice of the channels of info.json, none since
    # every point sums the FKS configurations
    choice_key = "configuration_probabilities"
    # the pole check of nlo.core takes the provider
    takes_virtual = True

    def __init__(
        self,
        directory,
        run_card,
        param_card,
        couplings,
        context,
        n_f,
        n_l,
        color_flows=None,
        configurations=None,
        xi_sampling="quadratic",
    ):
        ms = madspace()
        from madspace.nlo import nlo_scale
        from madspace.nlo.fks import (
            fks_configuration_mapping,
            fks_configurations,
            fks_coupling_orders,
            fks_cuts,
            fks_soft_virtual,
            fks_splitting_kernels,
            fks_subtraction,
        )
        from madspace.nlo.mcatnlo import (
            born_color_flows,
            mcatnlo_born,
            mcatnlo_delta,
            mcatnlo_h_event_scale,
            mcatnlo_luminosity,
            mcatnlo_shower_scale,
            mcatnlo_spin_vector,
            mcatnlo_subtraction,
            read_mc_masses,
        )

        self.name = subprocess_name(directory)
        self.context = context
        self.shower = str(run_card["parton_shower"]).upper()
        if self.shower not in SHOWERS:
            raise NotImplementedError(
                f"nlo.mcatnlo: the shower {self.shower}, not one of {SHOWERS}"
            )
        self.delta = flag(run_card.get("mcatnlo_delta", False))
        if self.delta and self.shower != "PYTHIA8":
            raise NotImplementedError("nlo.mcatnlo: MC@NLO-Delta with Pythia8 only")
        check_dressed(directory, run_card)
        beams = (integer(run_card["lpp1"]), integer(run_card["lpp2"]))
        if abs(beams[0]) not in (0, 1) or abs(beams[1]) not in (0, 1):
            raise NotImplementedError(
                f"nlo.mcatnlo: beams {beams}, only hadrons or leptons without "
                "densities"
            )
        scales = scale_parameters(run_card)
        if scales["dynamical_scale_choice"] in (0, 10):
            raise NotImplementedError("nlo.mcatnlo: the scale of the user")
        self.provider = FortranProvider(directory)
        self.configurations = data = configurations or self.provider.fks_configurations
        self.incoming = data["nincoming"]
        refused = None
        if self.incoming != 2:
            refused = "decays"
        elif any(list(c["splitting_type"]) != ["QCD"] for c in data["configurations"]):
            refused = "QCD corrections only"
        elif self.provider.tagged_factors() is not None:
            refused = "tagged photons"
        elif self.provider.ew_sudakov_info() is not None:
            refused = "the Sudakov approximation"
        if refused is not None:
            self.provider.close()
            raise NotImplementedError(f"nlo.mcatnlo: {refused}")
        _, self.alpha, _ = self.provider.couplings()
        born_pdgs = data["born_pdgs"]
        masses = [
            float(param_card["mass"].get(str(abs(pdg)), 0.0)) for pdg in born_pdgs
        ]
        self.energy = energy = 2 * math.sqrt(
            real(run_card["ebeam1"]) * real(run_card["ebeam2"])
        )
        leptonic = beams == (0, 0)
        self.beams = beams
        self.leptonic = leptonic
        self.beam_energies = (real(run_card["ebeam1"]), real(run_card["ebeam2"]))
        # the masses of the shower of the events (put_on_MC_mshell)
        self.mc_masses = read_mc_masses(
            os.path.join(
                os.path.dirname(os.path.normpath(directory)),
                f"MCmasses_{self.shower}.inc",
            )
        )
        # one Born for all configurations: the bound of the cuts on s_hat is
        # the lower bound of the incoming emitters and the shift of s_hat
        cuts = born_cuts(born_pdgs, run_card)
        floor = 0.0
        if cuts is not None and not leptonic:
            floor = ms.fks_sqrt_s_hat_min(cuts, masses[self.incoming :])
        self.s_hat_floor = floor
        self.xi_sampling = check_xi_sampling(xi_sampling)
        channels = self.provider.channels()
        mappings = [
            ms.PhaseSpaceMapping(
                born_topology(masses, self.incoming, channel),
                energy,
                leptonic=leptonic,
                s_hat_shift=floor**2 if floor > 0 else None,
            )
            for channel in channels
        ]
        self.born_mapping = born = mappings[0]
        # xi of an incoming emitter as xi_sampling, the n-body part spread
        # with the quadratic sampling
        self.mappings = [
            fks_configuration_mapping(
                mapping,
                data,
                s_hat_min=floor**2,
                xi_sampling=check_xi_sampling(xi_sampling),
            )
            for mapping in mappings
        ]
        self.kinematics = [ms.FKSKinematics(mapping) for mapping in self.mappings]
        self.dimension = self.kinematics[0].arg_types()["random"].shape[0]
        self.kernels = fks_splitting_kernels(born, data)
        self.subtraction = fks_subtraction(born, data, mcatnlo=True, n_f=n_f)
        self.soft_virtual = fks_soft_virtual(born, data, n_l=n_l, n_f=n_f)
        self.orders = fks_coupling_orders(data)
        self.cuts = fks_cuts(born, data, **run_cuts(run_card))
        self.scale = nlo_scale(len(born_pdgs) + 1, self.incoming, **scales)
        self.running_coupling = couplings.running
        (
            self.luminosity,
            self.real_flavors,
            self.born_flavors,
            self.real_born_flavors,
        ) = mcatnlo_luminosity(
            data, pdf_grid=None if leptonic else couplings.pdf, beams=beams
        )
        flows, leading = color_flows or born_color_flows(data)
        self.color_flow = ms.MCatNLOColorFlow([bool(flag) for flag in leading])
        self.spin_vector = mcatnlo_spin_vector(born, data)
        self.mc_born = mcatnlo_born(born, data)
        self.counterterm = ms.MCatNLOCounterterm(
            fks_configurations(born, data),
            flows,
            list(born.external_masses()),
            len(data["orders"]["nlo"]),
            self.shower,
        )
        self.split = mcatnlo_subtraction(born, data, delta=self.delta)
        mass_block = {int(pdg): float(m) for pdg, m in param_card["mass"].items()}
        beam_energies = real(run_card["ebeam1"]) + real(run_card["ebeam2"])
        shower_options = dict(
            shower_scale_factor=real(run_card.get("shower_scale_factor", 1.0)),
            max_jet_flavor=integer(run_card["maxjetflavor"]),
            bw_cutoff=real(run_card.get("bwcutoff", 15.0)),
        )
        self.shower_scale = mcatnlo_shower_scale(
            born_pdgs, channels, mass_block, leptonic, beam_energies, **shower_options
        )
        # the H events: per configuration the reference scale of its real
        # process along the real configuration of each Born channel
        # (real_from_born_conf), clustered in the frame of the Born, and their
        # shower scales with the colors of the Born flows
        self.real_shower_scales, self.real_channels = [], []
        # the real configuration of the first Born channel, for the masses of
        # the H events in the LHE file
        self.real_topology_channels = []
        for c, configuration in enumerate(data["configurations"]):
            real_channels, real_from_born = self.provider.real_channels(c)
            self.real_topology_channels.append(real_channels[0])
            self.real_shower_scales.append(
                mcatnlo_shower_scale(
                    configuration["real_pdgs"],
                    real_channels,
                    mass_block,
                    leptonic,
                    beam_energies,
                    partonic_frame=False,
                    **shower_options,
                )
            )
            self.real_channels.append([index - 1 for index in real_from_born])
        flow_data = dict(
            data, born_color_flows=dict(flows=flows, leading=list(leading))
        )
        self.h_event_scale = mcatnlo_h_event_scale(
            born,
            flow_data,
            self.shower,
            shower_options["shower_scale_factor"],
            beam_energies,
        )
        # MC@NLO-Delta: the no-emission probability with the Sudakov tables of
        # the output and the PDFs of the Born flavors
        self.delta_generator = None
        if self.delta:
            self.delta_generator = mcatnlo_delta(
                born,
                flow_data,
                sudakov_tables(directory, context),
                pdf_grid=None if leptonic else couplings.pdf,
                beams=beams,
                charm_mass=mass_block.get(4, 0.0),
                bottom_mass=mass_block.get(5, 0.0),
                max_jet_flavor=shower_options["max_jet_flavor"],
                shower_scale_factor=shower_options["shower_scale_factor"],
                collider_energy=beam_energies,
            )
        self.flow_data = flow_data
        self.born_masses = masses
        self.born_channels = channels
        # the n-body part at the first configuration with a soft singularity,
        # as proc_map(group, 1) of driver_mintMC.f
        self.nbody_configuration = next(
            k
            for k, c in enumerate(data["configurations"])
            if c["real_pdgs"][c["i_fks"] - 1] in (21, 22)
        )
        self.channel_count = len(channels)
        self.configuration_count = len(data["configurations"])
        self.nlo_count = len(data["orders"]["nlo"])
        self.born_count = len(data["orders"]["born"])
        self.born_pdgs = born_pdgs

    def channel_dimension(self, index):
        return self.dimension

    def channel_name(self, index):
        return f"{self.name} channel {index + 1}"

    def libraries(self, context):
        """The MatrixElementApi of the matrix elements of the provider as
        UMAMI libraries in the context (ProviderLibraries of
        nlo/libraries.py, added once)."""
        from madgraph.mg7.nlo.libraries import ProviderLibraries

        if getattr(self, "_libraries", None) is None:
            self._libraries = ProviderLibraries(self.provider, self.name)
            self._apis = self._libraries.add_to(context)
        return self._apis

    def channel_integrand(self, channel, context, sample_helicity=False):
        """The MCatNLOChannelIntegrand of a channel, with the matrix elements
        of the provider as UMAMI libraries in the context. The libraries
        evaluate at the e of the model, so that the blocks are those of the
        provider, with sample_helicity the virtual of one helicity per point."""
        return madspace().MCatNLOChannelIntegrand(
            **self.channel_arguments(channel, context, sample_helicity)
        )

    def channel_arguments(self, channel, context, sample_helicity=False):
        """The arguments of the MCatNLOChannelIntegrand of a channel by name,
        as channel_integrand takes them."""
        ms = madspace()
        element = ms.MatrixElement
        apis = self.libraries(context)
        born_outputs = [
            element.squared_orders_out,
            element.diagram_amp2_out,
            element.spin_correlated_out,
            element.color_flow_weights_out,
        ]
        if self._libraries.has_color:
            born_outputs.append(element.color_correlated_out)
        born = element(
            apis["born_mcatnlo"],
            [
                element.momenta_in,
                element.alpha_s_in,
                element.g_ew_in,
                element.spin_legs_in,
                element.spin_vectors_in,
            ],
            born_outputs,
            **self._libraries.born_options,
        )
        reals = [
            element(
                api,
                [element.momenta_in, element.alpha_s_in, element.g_ew_in],
                [element.squared_orders_out],
                **options,
            )
            for api, options in zip(apis["reals"], self._libraries.real_options)
        ]
        loop = self._libraries.loop(sample_helicity)
        return dict(
            kinematics=self.kinematics[channel],
            kernels=self.kernels,
            subtraction=self.subtraction,
            soft_virtual=self.soft_virtual,
            orders=self.orders,
            shower_scale=self.shower_scale,
            real_shower_scales=self.real_shower_scales,
            real_channels=self.real_channels,
            h_event_scale=self.h_event_scale,
            color_flow=self.color_flow,
            spin_vector=self.spin_vector,
            mc_born=self.mc_born,
            counterterm=self.counterterm,
            split=self.split,
            cuts=self.cuts,
            scale=self.scale,
            running_coupling=self.running_coupling,
            luminosity=self.luminosity,
            real_flavors=self.real_flavors,
            born_flavors=self.born_flavors,
            real_born_flavors=self.real_born_flavors,
            born=born,
            reals=reals,
            loop=loop,
            real_indices=self._libraries.real_indices(),
            spin_legs=self._libraries.spin_legs(),
            color_representations=apis["born"].color_representations(),
            channel=channel,
            nbody_configuration=self.nbody_configuration,
            g_ew=self._libraries.e,
            alpha=self.alpha,
            delta=self.delta_generator,
        )

    def matrix_element_calls(self):
        from madgraph.mg7.nlo.libraries import matrix_element_calls

        return matrix_element_calls(self.provider, getattr(self, "_libraries", None))

    def generator_integrand(
        self,
        channel,
        context,
        prefix,
        fraction,
        min_fraction,
        bins,
        histograms,
        jets,
        flow=None,
        discrete=None,
        madnis_training=False,
    ):
        """The MCatNLOIntegrand of a channel for the C++ event generator (see
        nlo.core): channel_integrand with a VEGAS grid of bins bins and the
        virtual trick from fraction down to min_fraction, its globals with
        the prefix defined in the context. With a flow, the integrand takes
        it instead of the VEGAS grid and keeps the globals of the integrand
        before it, for the MadNIS training with madnis_training. It has no
        histograms and no discrete choice (the FKS configurations are
        summed)."""
        if histograms or discrete is not None:
            raise NotImplementedError(
                "nlo.mcatnlo: histograms and a DiscreteFlow of the MC@NLO integrand"
            )
        ms = madspace()
        adaptive_map = flow
        if flow is None:
            adaptive_map = ms.VegasMapping(
                self.channel_dimension(channel), bins, prefix
            )
        generator = ms.MCatNLOIntegrand(
            self.channel_integrand(channel, context, self.sample_helicity),
            adaptive_map,
            prefix,
            virtual_fraction=fraction,
            min_virtual_fraction=min_fraction,
            madnis_training=madnis_training,
        )
        if flow is None:
            generator.initialize_globals(context)
        return generator

    def event_integrand(
        self, channel, context, prefix, fraction, min_fraction, bins, offset, flow=None
    ):
        """The MCatNLOIntegrand of a channel with events (see
        generator_integrand) on the VEGAS grid or the flow and the virtual
        trick of an integration with the same prefix, the subprocesses of its
        events from offset on in the LHECompleter of the run
        (lhe_subprocesses), on the masses of the shower (mass_shell)."""
        ms = madspace()
        adaptive_map = flow
        if flow is None:
            adaptive_map = ms.VegasMapping(
                self.channel_dimension(channel), bins, prefix
            )
        generator = ms.MCatNLOIntegrand(
            self.channel_integrand(channel, context, self.sample_helicity),
            adaptive_map,
            prefix,
            virtual_fraction=fraction,
            min_virtual_fraction=min_fraction,
            events=True,
            subprocess_offset=offset,
            mass_shell=self.mass_shell(channel),
        )
        generator.initialize_globals(context)
        return generator

    def mass_shell(self, channel, mc_masses=None):
        """The MCatNLOMassShell of the events of a channel, as
        put_on_MC_mshell of MadFKS puts them on the masses of the shower of
        MCmasses_<shower>.inc (or mc_masses, {absolute PDG code: mass}; an
        empty one keeps the masses of MadGraph): one mass set per flavor of
        the Born with the Born mapping of the channel at the masses of the
        generation of its S event, and per FKS configuration and real flavor
        with an FKSMapping of the Born mapping at the masses of the
        generation of its H event, the same mapping as the kinematics of the
        configuration but for the masses (mcatnlo_shower_masses of
        madspace.nlo.mcatnlo). Sets with the same masses are one."""
        from madspace.nlo.mcatnlo import mcatnlo_shower_masses

        ms = madspace()
        data = self.configurations
        incoming = self.incoming
        masses_mc = self.mc_masses if mc_masses is None else mc_masses
        topology = self.born_channels[channel]
        shift = self.s_hat_floor**2 if self.s_hat_floor > 0 else None
        mappings, mc_rows, mg_rows, sets = [], [], [], {}

        def born_mapping(masses):
            return ms.PhaseSpaceMapping(
                born_topology(masses, incoming, topology),
                self.energy,
                leptonic=self.leptonic,
                s_hat_shift=shift,
            )

        def add(key, build, written, mg):
            if key not in sets:
                sets[key] = len(mappings)
                mappings.append(build())
                mc_rows.append(list(written))
                mg_rows.append(list(mg))
            return sets[key]

        s_sets = []
        born_mg = list(self.born_masses) + [0.0]
        for flavor in data["born_flavors"]:
            generation, written = mcatnlo_shower_masses(
                flavor, self.born_masses, masses_mc, incoming
            )
            s_sets.append(
                add(
                    ("S", tuple(generation), tuple(written)),
                    lambda g=generation: born_mapping(g),
                    written + [0.0],
                    born_mg,
                )
            )
        real_masses = self.h_event_scale.real_masses()
        h_sets = []
        for c, configuration in enumerate(data["configurations"]):
            i_fks, j_fks = configuration["i_fks"] - 1, configuration["j_fks"] - 1
            mg = list(real_masses[c])
            row = []
            for flavor in data["real_flavors"][configuration["real_me"] - 1]:
                generation, written = mcatnlo_shower_masses(
                    flavor, mg, masses_mc, incoming, i_fks, j_fks
                )
                born = generation[:i_fks] + generation[i_fks + 1 :]
                row.append(
                    add(
                        ("H", i_fks, j_fks, tuple(born), tuple(written), tuple(mg)),
                        lambda b=born, i=i_fks, j=j_fks: ms.FKSMapping(
                            born_mapping(b),
                            i,
                            j,
                            self.s_hat_floor**2,
                            "asymmetric",
                            [],
                            self.xi_sampling,
                        ),
                        written,
                        mg,
                    )
                )
            h_sets.append(row)
        return ms.MCatNLOMassShell(
            mappings,
            mc_rows,
            mg_rows,
            s_sets,
            h_sets,
            self.dimension,
            *self.beam_energies,
        )

    def lhe_subprocesses(self, process_id=1):
        """The SubprocArgs of the LHECompleter of the events of the
        subprocess: its S events (the Born, a color index per Born flow and a
        flavor index per flavor of the Born), then the H events of each FKS
        configuration (its real process, the color index 2 flow + side and a
        flavor index per real flavor), with summed helicities and without
        resonances, with the masses of the param card."""
        from madspace.nlo.mcatnlo import mcatnlo_event_colors

        ms = madspace()
        data = self.flow_data
        flows, h_events = mcatnlo_event_colors(data)
        incoming = self.incoming

        def subprocess(masses, channel, color_flows, flavors, comment):
            return ms.SubprocArgs(
                process_id=process_id,
                topologies=[born_topology(masses, incoming, channel)],
                permutations=[[]],
                diagram_indices=[[]],
                diagram_color_indices=[[]],
                color_flows=[[tuple(leg) for leg in flow] for flow in color_flows],
                helicities=[[9.0] * len(masses)],
                pdg_ids=[[list(flavor)] for flavor in flavors],
                event_comment=comment,
            )

        result = [
            subprocess(
                self.born_masses,
                self.born_channels[0],
                flows,
                data["born_flavors"],
                amcatnlo_line(1),
            )
        ]
        real_masses = self.h_event_scale.real_masses()
        for c, configuration in enumerate(data["configurations"]):
            colors = [
                h_events[c][flow][side] for flow in range(len(flows)) for side in (0, 1)
            ]
            result.append(
                subprocess(
                    list(real_masses[c]),
                    self.real_topology_channels[c],
                    colors,
                    data["real_flavors"][configuration["real_me"] - 1],
                    amcatnlo_line(2, configuration["i_fks"], configuration["j_fks"]),
                )
            )
        return result

    def close(self):
        from madgraph.mg7.nlo.libraries import close_matrix_elements

        close_matrix_elements(self.provider, getattr(self, "_libraries", None))


def event_accuracy(req_acc, events):
    """The accuracy on the ABS cross section that an MC@NLO run of MG5aMC takes
    from req_acc of the run card and its number of events
    (amcatnlo_run_interface.py): req_acc where it is positive, and where it is
    negative 1 / sqrt(events), 1e-3 for more than a million events."""
    if req_acc == 0 or req_acc > 1:
        raise ValueError(
            f"nlo.mcatnlo: req_acc of the run card is {req_acc:g}, not between 0 "
            "and 1 or -1 for the accuracy from the number of events"
        )
    if req_acc > 0:
        return req_acc
    if events <= 0:
        raise ValueError(
            "nlo.mcatnlo: req_acc -1 of the run card takes the accuracy from the "
            "number of events, which is 0"
        )
    return max(1 / math.sqrt(events), 1e-3)


class MCatNLORun(NLORun):
    """The integration of the MC@NLO integrand of madspace on an aMC@NLO
    output, the grid setup of an MC@NLO run of MG5aMC: per subprocess and
    Born channel of MadFKS the MCatNLOIntegrand through the C++ event
    generator, whose VEGAS grids and errors take the sum of the absolute
    values of the S and H events (the ABS cross section that MINT
    integrates), with the cross section, their sum. The shower is
    parton_shower of the run card (Pythia8 or Herwig7). See NLORun of
    nlo.core for the arguments, accuracy the target on the ABS cross
    section, by default that of req_acc of the run card for the events of the
    run, or for nevents of the run card without events (event_accuracy),
    xi_sampling the sampling of xi of an incoming emitter (see the module).
    With madnis_batches the integration and the events take the flows of a
    MadNIS training on the sum of the absolute values of the S and H events
    (see NLORun). With events after the integration that many events in
    events.lhe of the run (generate_events), with about the part
    max_overweight of the cross section in points above the maximum weights.
    Histograms are not there yet.
    """

    scheme = "mcatnlo"
    work_directory = "madspace_mcatnlo"
    integrand_class = MCatNLOSubprocessIntegrand
    # the signed sum of the events (the cross section) among the values of
    # the states: the ABS weight, the virtual residual, the signed weight
    process_value = 2
    with_histograms = False

    def __init__(
        self,
        output,
        name="madspace_mcatnlo",
        accuracy=None,
        xi_sampling="quadratic",
        events=0,
        max_overweight=MAX_OVERWEIGHT,
        **options,
    ):
        from madgraph.mg7.nlo.core import read_run_card

        if accuracy is None:
            run_card = read_run_card(os.path.realpath(output), options.get("run_card"))
            accuracy = event_accuracy(
                real(run_card.get("req_acc", -1)),
                int(events) or integer(run_card["nevents"]),
            )
        if options.get("madnis_discrete"):
            raise NotImplementedError(
                "nlo.mcatnlo: no DiscreteFlow, the FKS configurations are summed"
            )
        self.xi_sampling = check_xi_sampling(xi_sampling)
        self.event_count = int(events)
        self.max_overweight = float(max_overweight)
        self.events = None
        self.flows = None
        super().__init__(output, name=name, accuracy=accuracy, **options)

    def make_integrands(self, directories, n_f, n_l):
        return [
            self.integrand_class(
                directory,
                self.run_card,
                self.param_card,
                self.couplings,
                self.context,
                n_f,
                n_l,
                xi_sampling=self.xi_sampling,
            )
            for directory in directories
        ]

    def train_madnis(self, integrands, fractions):
        """The flows of NLORun.train_madnis, kept for the events."""
        self.flows = super().train_madnis(integrands, fractions)
        return self.flows

    def after_integration(self, config):
        if self.event_count > 0:
            self.events = self.generate_events()

    def generate_events(self):
        """Unweighted MC@NLO events after the integration, as the event step of
        MG5aMC: the MCatNLOIntegrand of every channel with events
        (MCatNLOSubprocessIntegrand.event_integrand) on the grids or the flows
        and the virtual trick of the integration, which stay as they are,
        through a survey of one batch per channel for the first maximum weights
        and the generation of the EventGenerator, which unweights them on the
        absolute value of their weights and keeps their signs, combined into
        events.lhe of the run with an LHECompleter of the S and H events of
        every subprocess (lhe_subprocesses). The events average to the cross
        section, each with the ABS cross section and the sign of its weight
        (IDWTUP -4, event_norm average of MG5aMC), those above the maximum
        weight of their channel with their larger weight. Gives the path, the
        count and the cross sections of the events."""
        ms = madspace()
        subprocesses, offsets = [], []
        for integrand in self.integrands:
            offsets.append(len(subprocesses))
            subprocesses += integrand.lhe_subprocesses()
        directory = os.path.join(self.run_path, "events")
        os.makedirs(directory, exist_ok=True)
        config = ms.GeneratorConfig()
        config.cpu_batch_size = self.batch
        config.vegas_adaptive = False
        config.start_batch_size = self.batch
        config.survey_min_iters = 1
        config.survey_max_iters = 1
        config.max_overweight_truncation = self.max_overweight
        config.target_count = self.event_count
        # AQEDUP, the alpha of the model as MadFKS writes it
        config.alpha_qed = self.integrands[0].alpha
        generators = []
        for number, channel in enumerate(self.channels):
            subprocess = self.integrands.index(channel.integrand)
            integrand = channel.integrand.event_integrand(
                channel.index,
                self.context,
                f"nlo{number}",
                self.fks_params["VirtualFraction"],
                self.fks_params["MinVirtualFraction"],
                self.bins,
                offsets[subprocess],
                None if self.flows is None else self.flows[number][0],
            )
            generators.append(
                ms.ChannelEventGenerator(
                    contexts=[self.context],
                    integrand=integrand,
                    event_file=os.path.join(directory, f"events{number}.npy"),
                    weight_file=os.path.join(directory, f"weights{number}.npy"),
                    config=config,
                    subprocess_index=subprocess,
                    name=channel.name,
                    histograms=None,
                )
            )
        event_generator = ms.EventGenerator(
            contexts=[self.context],
            channels=generators,
            seed=self.seed + 2,
            config=config,
        )
        self.write_status("events")
        event_generator.survey()
        event_generator.generate()
        completer = ms.LHECompleter(
            subproc_args=subprocesses,
            bw_cutoff=real(self.run_card.get("bwcutoff", 15.0)),
        )
        status = event_generator.status()
        path = os.path.join(self.run_path, "events.lhe")
        event_generator.combine_to_lhe(path, completer, self.lhe_meta(status))
        return dict(
            path=path,
            count=self.event_count,
            sigma=status.mean,
            error=status.error,
            abs=dict(sigma=status.mean_abs, error=status.error_abs),
        )

    def lhe_meta(self, status):
        """The <init> block and the headers of the events: the beams of the
        run card, the PDF set of the hadron beams, IDWTUP -4 (signed weights
        that average to the cross section), one process with the cross
        section of the events and the ABS cross section as XMAXUP, and the run
        card, the param card and the process card of the output."""
        ms = madspace()
        card = self.run_card
        leading = self.integrands[0]
        pdgs, authors, sets = [], [], []
        for k, lpp in enumerate(leading.beams):
            if lpp == 0:
                pdgs.append(int(leading.born_pdgs[k]))
                authors.append(0)
                sets.append(0)
                continue
            pdgs.append(2212 if lpp > 0 else -2212)
            authors.append(0)
            label = str(card.get("pdlabel", "nn23nlo")).strip().lower()
            sets.append(
                integer(card.get("lhaid", 0))
                if label == "lhapdf"
                else PDF_SETS.get(label, 0)
            )
        headers = [
            ms.LHEHeader(
                name="MCatNLOMatching",
                content=self.matching_contract(),
                escape_content=False,
            )
        ]
        for name, path in (
            ("MG5ProcCard", ("Cards", "proc_card_mg5.dat")),
            ("MGRunCard", ("Cards", "run_card.dat")),
            ("slha", ("Cards", "param_card.dat")),
        ):
            path = os.path.join(self.output, *path)
            if os.path.exists(path):
                with open(path) as f:
                    headers.append(
                        ms.LHEHeader(name=name, content=f.read(), escape_content=False)
                    )
        return ms.LHEMeta(
            beam1_pdg_id=pdgs[0],
            beam2_pdg_id=pdgs[1],
            beam1_energy=real(card["ebeam1"]),
            beam2_energy=real(card["ebeam2"]),
            beam1_pdf_authors=authors[0],
            beam2_pdf_authors=authors[1],
            beam1_pdf_id=sets[0],
            beam2_pdf_id=sets[1],
            weight_mode=-4,
            processes=[ms.LHEProcess(status.mean, status.error, status.mean_abs, 1)],
            headers=headers,
        )

    def matching_contract(self):
        """The text of the <MCatNLOMatching> block of the events, which the
        shower interface of MG5aMC reads (contract_from_generation of
        madgraph.various.mcatnlo_shower from the cards of the run), with the
        colored final-state particles of the Born, the same in every
        subprocess or -1, and no resonances in the events."""
        from madgraph.various import banner, mcatnlo_shower
        from madspace.nlo.mcatnlo import SM_COLORS

        path = os.path.join(self.output, "SubProcesses", "proc_characteristics")
        characteristics = (
            banner.ProcCharacteristic(path) if os.path.exists(path) else None
        )
        # the values of the run card that the contract takes, as values (the
        # card holds them as text)
        card = self.run_card
        values = dict(
            parton_shower=str(card["parton_shower"]).upper(),
            mcatnlo_delta=flag(card.get("mcatnlo_delta", False)),
            ickkw=integer(card.get("ickkw", 0)),
            ptj=real(card.get("ptj", 0.0)),
            shower_scale_factor=real(card.get("shower_scale_factor", 1.0)),
            lpp1=integer(card["lpp1"]),
            lpp2=integer(card["lpp2"]),
        )
        contract = mcatnlo_shower.contract_from_generation(
            self.output,
            values,
            characteristics,
            event_files=(),
            fks_params=os.path.join(self.output, "Cards", "FKS_params.dat"),
        )
        colored = {
            sum(
                1
                for pdg in integrand.born_pdgs[integrand.incoming :]
                if SM_COLORS.get(abs(int(pdg)), 1) != 1
            )
            for integrand in self.integrands
        }
        contract.set(
            "born_coloured_partons", colored.pop() if len(colored) == 1 else -1
        )
        contract.set("scanned_events", self.event_count)
        return contract.to_text()

    def result(self):
        """The cross section (the sum of the S and H events) and the ABS
        cross section (that of their absolute values), in total and per
        subprocess, and the shower."""

        def entry(subprocess=None):
            sigma, error = self.combination([0, 0, 1], subprocess)
            absolute, abs_error = self.combination([1, 0, 0], subprocess)
            return dict(
                sigma=sigma,
                error=error,
                abs=dict(sigma=absolute, error=abs_error),
            )

        result = dict(
            entry(),
            shower=self.integrands[0].shower,
            mcatnlo_delta=self.integrands[0].delta,
            subprocesses={
                integrand.name: entry(integrand.name) for integrand in self.integrands
            },
            unit="pb",
        )
        if self.events is not None:
            result["events"] = self.events
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="The MC@NLO cross section of madspace on an aMC@NLO output"
    )
    parser.add_argument("output", help="the aMC@NLO output")
    parser.add_argument("--name", default="madspace_mcatnlo", help="the run name")
    parser.add_argument(
        "--accuracy",
        type=float,
        help="the accuracy on ABS, by default from req_acc and the number of events",
    )
    parser.add_argument(
        "--grid-points", type=int, help="points per channel of the first grid iteration"
    )
    parser.add_argument("--grid-iterations", type=int, help="grid iterations")
    parser.add_argument("--points", type=int, help="points per channel and iteration")
    parser.add_argument("--max-iterations", type=int, help="integration iterations")
    parser.add_argument("--seed", type=int, help="the seed (iseed of the run card)")
    parser.add_argument(
        "--threads", type=int, default=-1, help="threads of the event generator"
    )
    parser.add_argument(
        "--xi-sampling",
        choices=XI_SAMPLINGS,
        default="quadratic",
        help="the sampling of xi of an incoming emitter",
    )
    parser.add_argument(
        "--madnis-batches",
        type=int,
        default=0,
        help="batches of a MadNIS training per subprocess",
    )
    parser.add_argument(
        "--events", type=int, default=0, help="unweighted events after the run"
    )
    parser.add_argument(
        "--max-overweight",
        type=float,
        default=MAX_OVERWEIGHT,
        help="part of the cross section in points above the maximum weights, whose "
        "events keep their larger weight",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run = MCatNLORun(
        args.output,
        xi_sampling=args.xi_sampling,
        name=args.name,
        accuracy=args.accuracy,
        grid_points=args.grid_points,
        grid_iterations=args.grid_iterations,
        points=args.points,
        max_iterations=args.max_iterations,
        seed=args.seed,
        threads=args.threads,
        madnis_batches=args.madnis_batches,
        events=args.events,
        max_overweight=args.max_overweight,
    )
    result = run.run()
    kind = "MC@NLO-Delta" if result["mcatnlo_delta"] else "MC@NLO"
    print(
        f"{kind} ({result['shower']}): {result['sigma']:.6e} +- "
        f"{result['error']:.2e} pb, ABS {result['abs']['sigma']:.6e} +- "
        f"{result['abs']['error']:.2e} pb"
    )
    for name, entry in result["subprocesses"].items():
        print(f"  {name}: {entry['sigma']:.6e} +- {entry['error']:.2e}")
    if "events" in result:
        events = result["events"]
        print(f"{events['count']} events in {events['path']}")
    return result


if __name__ == "__main__":
    main()
