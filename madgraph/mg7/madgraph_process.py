"""The run of one process directory: cards, integration, events and output."""

import contextlib
import glob
import json
import math
import os
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time

from madgraph.mg7.common import backend_of, fptype_of, interference_helicities_summed, lhe_helicities, lhe_weight_info, logger, me_parameters, mlm_pdf_ladder, ms, new_run_path, resolve_auto_backend, resolve_seed, resolve_verbosity
from madgraph.various import misc
from madgraph.various.banner import RunCardMG7
from madgraph.models.check_param_card import ParamCard
from madgraph.models.model_reader import Alphas_Runner
from madgraph.iolibs import amplicol_generation
from madgraph.mg7 import gridpack_madspin
from madgraph.mg7 import helicity_choice as helicity_choice_module
from madgraph.mg7 import hwu_output
from madgraph.mg7 import lepton_density as lepton_density_module
from madgraph.mg7 import upc_luminosity as upc_luminosity_module
import madgraph.various.py8_bstrahl as py8_bstrahl
from madgraph.mg7 import npy_to_lhe
from madgraph.mg7 import options
from madgraph.mg7 import plots
from madgraph.mg7 import precision_check
from madgraph.mg7 import systematics_summary
from madgraph.mg7.bootstrap import INSTALL_DIR as _INSTALL_DIR
from madgraph.mg7.bootstrap import MG_ROOT as _MG_ROOT
from madgraph.mg7.bootstrap import MADSPACE_DIR as _MADSPACE_DIR
from madgraph.mg7.bootstrap import MADTREX_DIR as _MADTREX_DIR
from madgraph.mg7.bootstrap import MADTREX_INSTALL_DIR as _MADTREX_INSTALL_DIR
from madgraph.mg7.bootstrap import MG_ROOT as _MG_ROOT
from madgraph.iolibs.template_files.mg7.custom_function_loader import load_custom_function
from madgraph.mg7.observables import CutItem, HistItem, build_observable, clean_pids, observable_pids
from madgraph.mg7.options import lhapdf_paths
from madgraph.mg7.postprocess import _find_event_file
from madgraph.mg7.model_widths import _proc_characteristic
from madgraph.mg7.subprocess_amplicol import (
    AmplicolSubprocess, amplicol_parameters, amplicol_subproc_args, event_flavors,
    is_amplicol, lc_flavor_mode, quark_lines,
)
from madgraph.mg7.subprocess_madmatrix import (
    MadgraphSubprocess, PhaseSpace, SurveyEstimate, build_multi_channel_data,
    check_unique_channel_names,
)

# From this many subprocess directories to compile, the standard headers are
# precompiled once ('make PCH=1', see madmatrix.mk): each file of a small process
# spends most of its time parsing them. Below, building the precompiled header
# costs about what it saves.
PCH_MIN_SUBPROCESSES = 4


class GenerationControl:
    """While the events are generated, Ctrl-C opens a menu on the terminal of
    the run to stop early, or to change the number of requested events or of
    CPU threads. The generation pauses while the menu is open (the batches in
    flight finish), and goes on after MENU_TIMEOUT seconds without an answer.
    Ctrl-C again, in the menu or once a stop is requested, aborts the run as
    Ctrl-C always did (KeyboardInterrupt, no events written).

    Stopping early keeps the events generated so far: every channel keeps its
    share of the integral, so the channel with the fewest events for its share
    limits the total (see ms.EventGenerator.request_stop). The menu shows an
    estimate of that total.

    Without a terminal in the foreground (nohup, a background job, a cluster),
    write the commands into <run dir>/control, one per line: `stop`,
    `nevents <n>`, `nb_core <n>`, then `kill -INT <pid>`. Without that file
    either, the signal stops the generation.

    Outside the generation (while the events are written, ...), Ctrl-C keeps
    its usual meaning; only while `armed` does it open the menu. A run started
    with SIGINT ignored (a background job of a script) keeps ignoring it."""

    MENU_TIMEOUT = 60

    def __init__(self, event_generator, run_path, pretty=False):
        self.event_generator = event_generator
        # the menu shows the changes, a log line would break it
        self.pretty = pretty
        self.control_path = os.path.join(run_path, "control")
        self.armed = False
        self.installed = False
        self.previous = None
        # a second Ctrl-C while the menu is open, or after a stop, aborts
        self.in_menu = False
        self.stopping = False
        # changes not applied yet, shown by the menu
        self.pending_events = None
        self.pending_threads = None

    def __enter__(self):
        # signal handlers can only be installed from the main thread
        if threading.current_thread() is not threading.main_thread():
            return self
        previous = signal.getsignal(signal.SIGINT)
        # ignored on purpose (a background job of a script) or not set from
        # Python: leave it alone
        if previous is None or previous == signal.SIG_IGN:
            return self
        ms.EventGenerator.request_stop(False)
        self.previous = signal.signal(signal.SIGINT, self.handle)
        self.installed = True
        logger.info("Ctrl-C: menu to stop early or change the number of events or threads "
                    "(without a terminal: commands in %s, then kill -INT %d)",
                    self.control_path, os.getpid())
        return self

    def __exit__(self, *exc):
        if self.installed:
            signal.signal(signal.SIGINT, self.previous)
            ms.EventGenerator.request_stop(False)
            self.installed = False
        return False

    def abort(self, signum, frame):
        """What Ctrl-C did before this handler: by default KeyboardInterrupt."""
        if callable(self.previous):
            return self.previous(signum, frame)
        if self.previous == signal.SIG_IGN:
            return None
        raise KeyboardInterrupt

    def handle(self, signum, frame):
        if not self.armed or self.in_menu or self.stopping:
            return self.abort(signum, frame)
        # an error here would abort the generation it is meant to steer
        try:
            if os.path.exists(self.control_path):
                self.run_control_file()
                # below its log lines
                self.event_generator.redraw_progress()
                return
            tty = self.open_tty()
            if tty is None:
                self.stop()
                return
            self.in_menu = True
            try:
                self.menu(*tty)
            finally:
                self.in_menu = False
                for stream in tty:
                    stream.close()
            self.event_generator.redraw_progress()
        except Exception as error:
            logger.warning("Ctrl-C ignored, it failed with %s: %s",
                           type(error).__name__, error)

    def stop(self):
        logger.info("stopping the generation, the events generated so far will be written "
                    "(Ctrl-C again to abort)")
        self.stopping = True
        ms.EventGenerator.request_stop()

    def set_events(self, count):
        self.event_generator.set_target_count(count)
        self.pending_events = count
        if not (self.pretty and self.in_menu):
            logger.info("requested events set to %d (from the end of the running batches)",
                        count)

    def set_threads(self, count):
        self.event_generator.set_thread_count(count)
        self.pending_threads = count
        if not (self.pretty and self.in_menu):
            logger.info("CPU threads set to %d (from the end of the running batches)", count)

    def run_control_file(self):
        with open(self.control_path) as f:
            lines = f.read().splitlines()
        # consumed, so that the next signal does not replay it
        os.remove(self.control_path)
        stop = False
        for line in lines:
            words = line.split("#", 1)[0].split()
            if not words:
                continue
            command, value = words[0].lower(), words[1:]
            try:
                if command == "stop" and not value:
                    stop = True
                elif command == "nevents" and len(value) == 1 and int(value[0]) > 0:
                    self.set_events(int(value[0]))
                elif command in ("nb_core", "cpu_thread_pool_size") and len(value) == 1 \
                        and int(value[0]) > 0:
                    self.set_threads(int(value[0]))
                else:
                    raise ValueError
            except ValueError:
                logger.warning("%s: ignored invalid command %r "
                               "(stop, nevents <n> or nb_core <n>)", self.control_path, line)
        if stop:
            self.stop()

    @staticmethod
    def open_tty():
        """A reader and a writer on the terminal of the run, if it is in the
        foreground: reading from it in a background job would stop the process
        (SIGTTIN)."""
        try:
            fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
        except OSError:
            return None
        try:
            if os.tcgetpgrp(fd) != os.getpgrp():
                os.close(fd)
                return None
        except OSError:
            os.close(fd)
            return None
        # a terminal is not seekable, which a text stream opened "r+" needs
        reader = open(fd, encoding="utf-8", errors="replace")
        writer = open(os.dup(fd), "w", encoding="utf-8")
        return reader, writer

    def ask(self, reader, writer, question):
        """A line read from the terminal, None after MENU_TIMEOUT seconds."""
        writer.write(question)
        writer.flush()
        ready, _, _ = select.select([reader], [], [], self.MENU_TIMEOUT)
        if not ready:
            writer.write("\n")
            return None
        return reader.readline().strip()

    def ask_count(self, reader, writer, question):
        answer = self.ask(reader, writer, question)
        try:
            count = int(float(answer)) if answer else 0
        except ValueError:
            count = 0
        if count <= 0:
            writer.write("  not a positive number, nothing changed\n")
            return None
        return count

    def menu(self, reader, writer):
        while True:
            status = self.event_generator.status()
            target = status.count_target
            threads = self.event_generator.cpu_thread_count()
            # applied once the running batches are committed
            if self.pending_events not in (None, target):
                target = f"{target} -> {self.pending_events}"
            else:
                self.pending_events = None
            if self.pending_threads not in (None, threads):
                threads = f"{threads} -> {self.pending_threads}"
            else:
                self.pending_threads = None
            estimate, channel, fraction = self.event_generator.stop_estimate()
            if channel:
                limit = (f"limited by channel {channel} "
                         f"with {100 * fraction:.3g} % of the integral")
            else:
                limit = "all channels have their share"
            if estimate > 0:
                stop = f"stop now and write about {estimate} events ({limit})"
            else:
                stop = f"stop now: no events can be written yet ({limit})"
            writer.write(
                "\n"
                "MG7 generation paused (the running batches finish)\n"
                f"  events: {status.count_unweighted:.0f} / {target}, "
                f"CPU threads: {threads}\n"
                f"  1) {stop}\n"
                "  2) change the number of requested events\n"
                "  3) change the number of CPU threads\n"
                f"  0) continue (default, also after {self.MENU_TIMEOUT} s)\n"
                "  Ctrl-C) abort the run, no events written\n"
            )
            answer = self.ask(reader, writer, "choice: ")
            if answer == "1":
                self.stop()
                return
            if answer == "2":
                count = self.ask_count(
                    reader, writer, f"number of events ({status.count_unweighted:.0f} generated so far): ")
                if count is not None:
                    self.set_events(count)
            elif answer == "3":
                count = self.ask_count(reader, writer, "number of CPU threads: ")
                if count is not None:
                    self.set_threads(count)
            elif answer in (None, "", "0"):
                return
            else:
                writer.write(f"  unknown choice {answer!r}\n")


class MadgraphProcess:
    # write each event's squared matrix element into the events (the
    # "matrix_element" column of events.npy), for MadtRex to normalise its
    # reweighting with instead of evaluating it again; set before survey()
    store_matrix_elements = False

    # monochromatic beams of massive incoming particles: s per subprocess,
    # see beam_kinematics; set by init_beam
    massive_beams = False

    # set by a cluster job, which only writes the data/ of a gridpack: the rest
    # is the same for all of them, and written once for the merged gridpack
    gridpack_data_only = False
    # the madspin switch of the launch (True/False), None when not known: what
    # [gridpack] include_madspin = auto follows (see gridpack_madspin)
    madspin_switch = None

    def __init__(self, extra_make_args=(), split_flavors=False, run_card_path=None,
                 steering_only=False):
        # appended to the make command that builds the matrix elements
        self.extra_make_args = list(extra_make_args)
        # one subprocess per flavour of a decay (split_decay_flavors)
        self.split_flavors = split_flavors
        # a cluster job reads the card made for it
        self.run_card_path = run_card_path or os.path.join("Cards", "run_card.toml")
        self.madnis_trained = False
        self.lhe_completer = None
        self.load_cards()
        if steering_only:
            return
        self.init_backend()
        self.init_event_dir()
        self.init_context()
        self.init_custom_functions()
        self.init_surrogate()
        self.init_cuts()
        self.init_histograms()
        self.init_generator_config()
        self.init_beam()
        self.init_subprocesses()

    @classmethod
    def for_steering(cls) -> "MadgraphProcess":
        """A process that has only read the cards, for the steering of a
        cluster run: it builds the matrix elements and writes gridpacks, but
        integrates nothing itself."""
        return cls(steering_only=True)

    def load_cards(self) -> None:
        self.run_card = RunCardMG7(self.run_card_path)
        misc.configure_gzip(self.run_card.gzip_configuration())
        # Resolved once so every generator built during this run shares the same
        # seed; the concrete value (even if randomly drawn) is recorded in each
        # generator's info.json.
        self.run_seed = resolve_seed(self.run_card["run"]["seed"])
        self.param_card_path = os.path.join("Cards", "param_card.dat")
        self.param_card = ParamCard(self.param_card_path)
        with open(os.path.join("SubProcesses", "subprocesses.json")) as f:
            self.subprocess_data = json.load(f)
        merge_subprocesses = self.run_card["phasespace"]["merge_subprocesses"]
        if merge_subprocesses and self.run_card.is_ckkwl_merged():
            # the merging cut is built per subprocess from its leg flavours
            logger.warning(
                "merge_subprocesses is not supported with a CKKW-L merging cut "
                "(ktdurham/ptlund); the subprocesses are kept separate"
            )
            merge_subprocesses = False
        if merge_subprocesses and self.run_card["scale"]["dynamical_scale_choice"] in (
                "mlm", "ckkwl"):
            # A merged subprocess bundles matrix elements whose legs differ -
            # q q~ > l l g next to q g > l l q - while the MLM clustering is
            # built once per subprocess from a single assignment of flavours to
            # legs. It would cluster the gluon-initiated elements as if their
            # beam were a quark, and pick the history per diagram from the
            # weights of one element only.
            logger.warning(
                "merge_subprocesses is not supported with dynamical_scale_choice "
                "= %s; the subprocesses are kept separate",
                self.run_card["scale"]["dynamical_scale_choice"]
            )
            merge_subprocesses = False
        if merge_subprocesses:
            with open(os.path.join("SubProcesses", "merged_subprocesses.json")) as f:
                self.merged_subprocess_data = json.load(f)
        else:
            self.merged_subprocess_data = None
            self.drop_amplicol_without_lc_flavors()
        self.warn_amplicol_many_quark_lines()

        self.init_decay_mode()
        self.init_me_frame()
        if interference_helicities_summed(self.run_card):
            count = sum(1 for meta in self.subprocess_data if meta.get("interference"))
            if count:
                logger.info(
                    "interference_helicity = summed: the weight of the %d interference "
                    "subprocess(es) is the helicity sum, and their helicities are "
                    "written as 9 in the LHE", count)

    def init_me_frame(self) -> None:
        """Resolve the run card's me_frame into the list of external particles
        whose momentum sum defines the frame the matrix element is evaluated in.

        Empty (the default) means no boost: the matrix element sees the momenta
        in the frame they are generated in. Unlike madevent, which hands its
        matrix element momenta that are already in the partonic centre of mass,
        madspace generates them in the lab frame, so asking for madevent's own
        frame ([1, 2]) does mean an actual boost here. It changes nothing for a
        Lorentz invariant matrix element (only the rounding), but it is what
        defines the polarisation axes of a polarised one.

        The particle numbers are checked here rather than only in madspace,
        which would not see them until the integrands are built -- long after
        the matrix-element libraries have been compiled. Every subprocess is
        checked against its own particles: an output can mix multiplicities
        (p p > z j and p p > z j j, say, for MLM merging), and madspace builds
        one matrix element per subprocess, each refusing a particle it does not
        have. That is stricter than madevent, which ignores the particles a
        process does not have and so changes the frame from one multiplicity
        to the next without a word.
        """
        me_frame = list(self.run_card["beam"]["me_frame"])
        pdgs = [clean_pids(meta["incoming"]) + clean_pids(meta["outgoing"])
                for meta in self.subprocess_data]
        counts = sorted({len(pdg_list) for pdg_list in pdgs})
        for meta, pdg_list in zip(self.subprocess_data, pdgs):
            for index in me_frame:
                if 1 <= index <= len(pdg_list):
                    continue
                process = "%s > %s" % (
                    " ".join(str(pid) for pid in meta["incoming"]),
                    " ".join(str(pid) for pid in meta["outgoing"]),
                )
                mixed = (
                    f"; this output mixes subprocesses with "
                    f"{', '.join(str(count) for count in counts)} external "
                    "particles, and me_frame has to name particles every one "
                    "of them has"
                    if len(counts) > 1 else ""
                )
                raise ValueError(
                    f"me_frame particle {index} out of range: subprocess "
                    f"{process} has {len(pdg_list)} external particles{mixed}"
                )
        if len(me_frame) == 1:
            # A massless particle has no rest frame: its momentum squares to
            # zero, so the boost divides by it and every momentum comes back as
            # a NaN, silently. Name the mistake instead.
            massless = [pdg_list[me_frame[0] - 1] for pdg_list in pdgs
                        if self.get_mass(pdg_list[me_frame[0] - 1]) == 0.]
            if massless:
                raise ValueError(
                    f"me_frame = {me_frame} asks for the rest frame of particle "
                    f"{me_frame[0]}, which is massless (pdg "
                    f"{sorted(set(massless))}) and has none. Name a massive "
                    "particle, or several particles whose sum is massive."
                )
        self.me_frame = me_frame
        self.incoming_count = 1 if self.is_decay else 2

    def init_decay_mode(self) -> None:
        """Decide whether this directory is a decay (1 -> n) or a collision.

        Read off the exported process rather than the run card: the two cannot
        then disagree. MadSpin generates its decay matrix elements this way.
        """
        incoming_counts = {
            len(clean_pids(meta["incoming"])) for meta in self.subprocess_data
        }
        if incoming_counts - {1, 2}:
            raise ValueError(
                f"processes with {sorted(incoming_counts)} incoming particles "
                "are not supported"
            )
        if len(incoming_counts) > 1:
            raise ValueError(
                "cannot mix decays and collisions in one output directory"
            )
        self.is_decay = incoming_counts == {1}
        if not self.is_decay:
            self.decaying_mass = None
            single = [meta["outgoing"] for meta in self.subprocess_data
                      if len(clean_pids(meta["outgoing"])) == 1]
            # EVA beams are leptonic but sample x, as a PDF does, and a
            # gamma-UPC luminosity samples s_hat whatever beam.leptonic says
            if (single and self.run_card["beam"]["leptonic"]
                    and not self.run_card["beam"].get("eva", False)
                    and not self.run_card["beam"]["upc_flux"]):
                raise ValueError(
                    f"2 -> 1 processes ({single[0]} ...) need beams with a PDF "
                    "(leptonic = false in [beam], or beam.eva): with fixed beam "
                    "energies the one-particle phase space is a delta function "
                    "in s_hat"
                )
            return

        masses = {
            self.get_mass(clean_pids(meta["incoming"])[0])
            for meta in self.subprocess_data
        }
        if len(masses) > 1:
            raise ValueError(
                f"decaying particles have different masses: {sorted(masses)}"
            )
        self.decaying_mass = masses.pop()
        if self.decaying_mass <= 0.0:
            raise ValueError("the decaying particle must have a non-zero mass")
        self.drop_closed_channels()
        if getattr(self, "split_flavors", False):
            self.split_decay_flavors()

    def split_decay_flavors(self) -> None:
        """Integrate every flavour of a decay subprocess on its own.

        A subprocess can hold several flavours with different matrix elements
        (z > d d~ g and z > u u~ g in one P1_z_QQxg): its integrand samples
        them, and its result is their sum. The widths of compute_decay_widths
        need each of them, so each flavour becomes a subprocess of its own,
        with the same matrix-element library and flavour index and the
        diagrams active for it (see _single_flavor_metas).
        """
        if self.merged_subprocess_data is not None:
            raise ValueError(
                "split_flavors needs merge_subprocesses = false: "
                "merged_subprocesses.json indexes the unsplit subprocesses"
            )
        self.subprocess_data = [
            single
            for meta in self.subprocess_data
            for single in _single_flavor_metas(meta)
        ]

    def drop_amplicol_without_lc_flavors(self) -> None:
        """Remove the [amplicol] subprocesses whose flavours all have more than
        two quark lines under lc_flavors = two_lines(_resample): they are
        neglected, or reached by the flavour switch of the other subprocesses."""
        mode = lc_flavor_mode(self.run_card)
        if mode == "all":
            return
        kept = [
            meta for meta in self.subprocess_data
            if not is_amplicol(meta)
            or any(quark_lines(f["options"][0]) <= 2 for f in meta["flavors"])
        ]
        if len(kept) < len(self.subprocess_data):
            logger.info(
                "lc_flavors = %s: %d [amplicol] subprocesses without a flavour of "
                "at most two quark lines are skipped",
                mode,
                len(self.subprocess_data) - len(kept),
            )
        self.subprocess_data = kept

    def warn_amplicol_many_quark_lines(self) -> None:
        """Warn under lc_flavors = all about [amplicol] subprocesses with
        flavours of more than two quark lines, whose events can be slow."""
        if lc_flavor_mode(self.run_card) != "all":
            return
        count = sum(
            1 for meta in self.subprocess_data
            if is_amplicol(meta)
            and any(quark_lines(f["options"][0]) > 2 for f in meta["flavors"])
        )
        if count:
            logger.warning(
                "lc_flavors = all: %d [amplicol] subprocesses have flavours with more "
                "than two quark lines; in the current version their event generation "
                "might be slow. lc_flavors = two_lines neglects these flavours and "
                "fixes this, at the cost of a bias that is typically at the per-mille "
                "level.",
                count,
            )

    def drop_closed_channels(self) -> None:
        """Remove subprocesses the decaying particle is too light to produce.

        A multiparticle decay definition enumerates every vertex the model
        allows, closed ones included: "t > b w+, w+ > all all" yields
        t > b t b~ (and b W+ Z, b W+ h, ...), which need more mass than the top
        has. Their partial width is exactly zero, but the phase-space mapping
        has no physical point to hand back -- the invariant's lower bound ends
        up above its upper bound -- so it produces NaN momenta and poisons the
        whole integral. Drop them here instead.
        """
        kept, dropped = [], []
        for meta in self.subprocess_data:
            total = sum(
                self.get_mass(pid) for pid in clean_pids(meta["outgoing"])
            )
            if total < self.decaying_mass:
                kept.append(meta)
            else:
                dropped.append((meta["outgoing"], total))
        if dropped and self.merged_subprocess_data is not None:
            # merged_subprocesses.json indexes the *unfiltered* subprocess
            # list, so dropping entries here would silently shift every index
            # it holds. Refuse rather than mis-map.
            raise ValueError(
                "merge_subprocesses is not supported for a decay directory "
                "with kinematically closed channels"
            )
        if dropped:
            for outgoing, total in dropped:
                logger.info(
                    "skipping closed decay channel -> %s (needs %.4g GeV, "
                    "the decaying particle has %.4g GeV)",
                    outgoing, total, self.decaying_mass,
                )
        if not kept:
            raise ValueError(
                "every decay channel is kinematically closed: the decaying "
                f"particle's mass is {self.decaying_mass} GeV"
            )
        self.subprocess_data = kept

    def init_backend(self) -> None:
        ms.set_simd_mode(self.run_card["run"]["madspace_cpu_mode"])

    def init_event_dir(self) -> None:
        output_dir = self.run_card["gridpack"]["output_dir"]
        temp_dir = self.run_card["gridpack"]["temp_output_dir"]
        if output_dir:
            self.run_path = os.path.abspath(os.path.expanduser(output_dir))
            os.makedirs(self.run_path, exist_ok=True)
        else:
            self.run_path = new_run_path(self.run_card["output"]["run_name"])
        # temporary npy files of the channel generators
        self.auto_temp_path = temp_dir == "auto"
        if self.auto_temp_path:
            self.temp_path = tempfile.mkdtemp(prefix="mg7_events_")
        elif temp_dir:
            self.temp_path = os.path.abspath(os.path.expanduser(temp_dir))
            os.makedirs(self.temp_path, exist_ok=True)
        else:
            self.temp_path = self.run_path
        # Absolute on purpose. StatusFile is a C++ object that finishes its
        # write from its destructor (rename info.json.tmp -> info.json), and
        # that destructor runs whenever Python gets round to collecting the
        # process object. When the launcher runs in MG5's process, an
        # interrupted run is collected *after* the launch command has restored
        # the working directory, and a relative path would then resolve
        # somewhere else -- the rename throws a C++ filesystem_error out of a
        # destructor, which is an immediate abort.
        self.status_file = ms.StatusFile(
            os.path.abspath(os.path.join(self.run_path, "info.json")))

    def init_context(self) -> None:
        device_names = self.run_card["run"]["device"]
        self.contexts = []
        # AmpliCol libraries, shared by all channels of their process
        self.amplicol_apis = {}
        self.amplicol_positions = None
        # [path format, init path, parameters, helicity choice] of every
        # load_matrix_element, in order
        self.loaded_matrix_elements = []
        # the helicity choice of each madmatrix library (by path format), see
        # helicity_choice()
        self.helicity_choices = {}
        self.device_types = []
        self.devices = []
        self.pool_sizes = []
        for device_name in device_names:
            if ":" in device_name:
                device_type, device_index_str = device_name.split(":")
                device_index = int(device_index_str)
            else:
                device_type = device_name
                device_index = 0
            self.device_types.append(device_type)
            if device_type == "cuda":
                device = ms.cuda_device(device_index)
                pool_size = self.run_card["run"]["gpu_thread_pool_size"]
            elif device_type == "hip":
                device = ms.hip_device(device_index)
                pool_size = self.run_card["run"]["gpu_thread_pool_size"]
            else:
                device = ms.cpu_device()
                pool_size = self.run_card["run"]["cpu_thread_pool_size"]
            self.devices.append(device)
            self.pool_sizes.append(pool_size)
            self.contexts.append(ms.Context(device=device, thread_count=pool_size))

    def load_matrix_element(
        self, path_format: str, init_path: str, parameters: dict,
        helicity_choice=None, position=None
    ):
        """Load a matrix-element library into every context, recorded for the
        gridpack to load the same ones at the same indices. The init path is
        the param card, or the artifact of an AmpliCol library. A madmatrix
        library is given its helicity choice (see helicity_choice()).
        ``position`` is its place among the matrix elements (default: after the
        last one), which the compiled functions refer to it by."""
        helicity_choice = list(helicity_choice or [])
        # appended by default: [surrogate] libraries take context slots that
        # loaded_matrix_elements does not record
        index = -1 if position is None else len(self.custom_function_paths) + position
        if position is None:
            position = len(self.loaded_matrix_elements)
        for context, backend in zip(self.contexts, self.backends):
            api = context.load_matrix_element(
                path_format.format(device=backend, fptype=self.fptype),
                os.path.abspath(init_path),
                parameters,
                helicity_choice,
                index=index,
            )
        missing = position + 1 - len(self.loaded_matrix_elements)
        self.loaded_matrix_elements.extend([None] * max(missing, 0))
        self.loaded_matrix_elements[position] = [
            path_format, init_path, parameters, helicity_choice]
        return api

    def helicity_choice(self, path_format: str, param_card: str, parameters: dict):
        """The good helicities of a madmatrix library for every context,
        chosen once, from the cards, on a CPU build (see
        madgraph/mg7/helicity_choice.py): on 16 RAMBO points of the collider
        of the run card, up to its centre-of-mass energy, from just above the
        threshold of the process when the beams have PDFs, ISR or
        beamstrahlung, and in the partonic centre-of-mass and lab frames. None
        if the library cannot choose so: each instance then chooses on its
        first events."""
        if path_format not in self.helicity_choices:
            backend, fptype = self.helicity_choice_build
            spread = not self.is_decay and (
                not self.leptonic or bool(self._lepton_density_name)
                or getattr(self, "eva", False) or bool(self.upc_flux))
            choice = helicity_choice_module.choose(
                path_format.format(device=backend, fptype=fptype), param_card,
                parameters, self.e_cm, self.beam_rapidity, spread)
            if choice is not None and not any(self.helicity_choices.values()):
                logger.info(
                    "good helicities chosen from the cards on the %s build (16 points "
                    "at sqrt(s) = %g GeV%s), for every thread and device",
                    backend, self.e_cm, " and down to threshold" if spread else "")
            if choice is None:
                logger.debug("%s: the good helicities are chosen on the first "
                             "events of each instance", os.path.basename(path_format))
            else:
                logger.debug(
                    "%s: %d good helicities, chosen on the %s %s build at sqrt(s) = %g GeV%s",
                    os.path.basename(path_format), len(choice) - 1, backend, fptype,
                    self.e_cm, " and below" if spread else "")
            self.helicity_choices[path_format] = choice
        return self.helicity_choices[path_format]

    CUSTOM_FUNCTION_KINDS = ("cut", "scale", "pdf", "bias")

    def custom_function_entries(self):
        """[kind, path, parameters] of every function of [custom_functions],
        after building its library when it has a Makefile."""
        for kind in self.CUSTOM_FUNCTION_KINDS:
            path = self.run_card["custom_functions"][kind]
            if not path:
                continue
            build_dir = f"custom_{kind}"
            if path.endswith(".so") and os.path.isfile(os.path.join(build_dir, "Makefile")):
                self.build_custom_function(build_dir)
            if not os.path.isfile(path):
                raise RuntimeError(
                    f"[custom_functions] {kind} = {path!r}: file not found. "
                    "Create a .so library or a .py file with bin/init_custom_func."
                )
            yield kind, path, self.run_card.custom_parameters(kind)

    def init_custom_function_paths(self) -> None:
        """Only the paths of the custom functions, which a gridpack refers to,
        for a process that does not load them (see for_steering)."""
        self.custom_function_paths = [list(entry) for entry in self.custom_function_entries()]

    def init_custom_functions(self) -> None:
        """Load the functions of [custom_functions], building the libraries
        first. They are loaded before the matrix elements, so that they have the
        same index in every context and in a gridpack made from this run."""
        self.custom_functions = {}
        self.custom_function_paths = []
        for kind, path, parameters in self.custom_function_entries():
            apis = load_custom_function(
                ms, self.contexts, self.device_types, kind, path, parameters
            )
            if len({api.index() for api in apis}) != 1:
                raise RuntimeError(f"custom {kind} function loaded at different indices")
            self.custom_functions[kind] = apis[0]
            self.custom_function_paths.append([kind, path, parameters])
            logger.info("Using the custom %s function %s", kind, path)

    def init_surrogate(self) -> None:
        """Check the [surrogate] settings. The surrogates are loaded per
        subprocess, by MadgraphSubprocess."""
        settings = self.run_card["surrogate"]
        self.surrogate = None
        if not settings["function"]:
            return
        path = settings["function"]
        if any(is_amplicol(meta) for meta in self.subprocess_data):
            raise RuntimeError(
                "[surrogate] is not supported with [amplicol] subprocesses: "
                "set [surrogate] function = \"\" or use the madmatrix backend"
            )
        # a .so path with {subprocess} or {device} is checked when it is loaded
        if "{" not in path and not os.path.isfile(path):
            raise RuntimeError(f"[surrogate] function = {path!r}: file not found")
        if self.run_card["phasespace"]["sde_strategy"] != "denominators":
            raise RuntimeError(
                "[surrogate] needs [phasespace] sde_strategy = \"denominators\", "
                "as the surrogate does not return channel weights"
            )
        if self.run_card["run"]["dummy_matrix_element"]:
            raise RuntimeError("[surrogate] cannot be used with dummy_matrix_element")
        if self.run_card["gridpack"]["save_gridpack"]:
            raise RuntimeError("[surrogate] does not support gridpacks yet")
        if self.run_card["phasespace"]["subprocess_selection"]:
            # the selection loads the matrix elements at fixed context slots
            raise RuntimeError("[surrogate] cannot be used with subprocess_selection")
        self.surrogate = dict(settings)
        if not self.surrogate["param_card"]:
            self.surrogate["param_card"] = self.param_card_path
        logger.info(
            "Using the surrogate %s, %s with the full matrix element",
            path,
            "unweighting" if settings["mode"] == "unweight" else "reweighting",
        )

    def weighting_groups(self, subprocess_channels: list[list[int]]) -> list:
        """One ms.WeightingGroup per subprocess with weighting steps, over its
        channels, given by their indices in the event generator."""
        groups = []
        for subproc, channel_indices in zip(self.subprocesses, subprocess_channels):
            steps = subproc.weighting_steps()
            if not (channel_indices and steps):
                continue
            group = ms.WeightingGroup(channel_indices, steps)
            # [generation] sets the last unweighting, the first_pass_ ones the earlier
            first_pass = subproc.first_pass_settings()
            if first_pass is not None:
                group.first_pass_max_overweight_truncation = (
                    first_pass["first_pass_max_overweight_truncation"]
                )
                group.first_pass_freeze_max_weight_after = (
                    first_pass["first_pass_freeze_max_weight_after"]
                )
            groups.append(group)
        return groups

    @staticmethod
    def build_custom_function(build_dir: str) -> None:
        """Run make in a custom_<kind> directory, logging to compile.log."""
        log_path = os.path.join(build_dir, "compile.log")
        with open(log_path, "w") as log:
            returncode = subprocess.call(
                ["make"], cwd=build_dir, stdout=log, stderr=subprocess.STDOUT
            )
        if returncode != 0:
            raise RuntimeError(
                f"Compilation of {build_dir} failed with exit status {returncode}; "
                f"see {log_path} for details"
            )

    def custom_function(self, kind: str, particle_count: int, pid_options: list):
        """The ms.CustomFunction of [custom_functions] <kind>, or None."""
        api = self.custom_functions.get(kind)
        if api is None:
            return None
        function_type = getattr(ms.CustomFunction, kind)
        return ms.CustomFunction(api, function_type, particle_count, pid_options)

    def parse_observable(self, name: str, order_observable: str) -> dict:
        parts = name.split("-")
        sum_momenta = False
        sum_observable = False
        ordered = False
        multiparticles = self.run_card["multiparticles"]

        if len(parts) == 0:
            raise ValueError("Invalid observable name")
        elif len(parts) == 1:
            # event-level observables
            obs_name = parts[0]
            select_pids = []
        else:
            if parts[-1] == "sum":
                sum_observable = True
                obs_name = parts[-2]
                selection = parts[:-2]
            elif parts[-2] == "sum":
                sum_momenta = True
                obs_name = parts[-1]
                selection = parts[:-2]
            else:
                obs_name = parts[-1]
                selection = parts[:-1]
            select_pids = []
            order_indices = []
            for mp_name in selection:
                mp_parts = mp_name.split("_")
                if mp_parts[-1].isnumeric():
                    order_indices.append(int(mp_parts[-1]))
                    select_pids.append(multiparticles["_".join(mp_parts[:-1])])
                    ordered = True
                else:
                    order_indices.append(0)
                    select_pids.append(multiparticles[mp_name])

        return dict(
            observable=obs_name,
            select_pids=select_pids,
            sum_momenta=sum_momenta,
            sum_observable=sum_observable,
            order_observable=order_observable if ordered else None,
            order_indices=order_indices if ordered else [],
            ignore_incoming=True,
            name=name,
        )

    def apply_auto_ptj_mjj(self, cuts: dict) -> None:
        """madevent's auto_ptj_mjj, from Template/LO/SubProcesses/setcuts.f.

        A merging cut already bounds every matrix-element jet from below, so
        raising the jet pt and pair-mass cuts to xqcut removes no phase space
        that survives the merging anyway while making the integration much more
        efficient. The jet dR cuts go the other way and are dropped:
        xqcut supersedes them, and a dR cut would carve a hole out of exactly
        the region the parton shower is supposed to fill, leaving a gap in the
        jet rates at the merging scale.

        With the option off, madevent still drops the dR cuts, and only zeroes
        a pt or pair-mass cut that sits above xqcut - it never tightens.
        """
        if self.is_decay or self.run_card["scale"]["dynamical_scale_choice"] != "mlm":
            return
        xqcut = self.run_card["merging"]["xqcut"]
        if xqcut <= 0:
            return
        for key in ("jet-delta_r", "jet-lepton-delta_r"):
            if cuts.get(key, {}).get("min", 0.0) > 0.0:
                cuts[key]["min"] = 0.0
        auto = self.run_card["merging"]["auto_ptj_mjj"]
        # Both halves of madevent's rule matter, and for different reasons.
        #
        # ptj reaches the phase space only for jets that are leaf children of
        # the root: a jet inside a composite s-channel node - two jets off one
        # gluon, say - has its pt_min reset to zero in PhaseSpaceMapping, and
        # that node's invariant is then sampled from threshold upward knowing
        # nothing about the cut. mjj is what bounds those nodes, because a
        # pairwise invariant-mass minimum is carried into the propagator's own
        # e_min and so into the s_min the sampler uses.
        #
        # Leaving mjj out is what makes the highest multiplicity misbehave at a
        # tight xqcut: almost every point it proposes is vetoed, and the few
        # survivors sit against a boundary it cannot see.
        for key in ("jet-pt", "jet-pair_mass"):
            if auto:
                cuts.setdefault(key, {})["min"] = xqcut
            elif cuts.get(key, {}).get("min", 0.0) > xqcut:
                cuts[key]["min"] = 0.0

    def init_merging_cut(self) -> None:
        """The CKKW-L merging cut (ktdurham or ptlund) of the run card, as
        (measure, minimum, merging pdg ids), or None."""
        self.merging_cut = None
        ps = self.run_card["merging"]
        if self.is_decay or not self.run_card.is_ckkwl_merged():
            return
        if float(ps["ktdurham"]) > 0:
            measure, value = ms.MergingScale.Measure.kt_durham, float(ps["ktdurham"])
        else:
            measure, value = ms.MergingScale.Measure.pt_lund, float(ps["ptlund"])
        # the list the banner reports as pdgs_for_merging_cut
        pdgs = self.run_card.resolved_merging_pdgs()
        self.merging_cut = (measure, value, {abs(pdg) for pdg in pdgs})

    def init_cuts(self) -> None:
        inf = float("inf")
        order_observable = self.run_card["cuts"].get("order_by", "pt")
        cuts = {
            key: dict(values)
            for key, values in self.run_card["cuts"].items()
            if key != "order_by"
        }
        self.apply_auto_ptj_mjj(cuts)
        self.init_merging_cut()
        self.cut_data = [
            CutItem(
                observable_kwargs=self.parse_observable(key, order_observable),
                min=values.get("min", -inf),
                max=values.get("max", inf),
                mode=values.get("mode", "all"),
            )
            for key, values in cuts.items()
        ]

    # [histograms] key that means "the distribution of the event weight",
    # normalised to the unit weight sigma_abs, rather than an observable of the
    # momenta: an unweighted sample is a spike at 1 (and at -1 for its negative
    # weights) and a partially unweighted one shows its spread.
    weight_histogram_key = "weight"

    def init_histograms(self) -> None:
        order_observable = self.run_card["histograms"].get("order_by", "pt")
        self.hist_data = []
        for key, values in self.run_card["histograms"].items():
            if key == "order_by":
                continue
            from_weight = key == self.weight_histogram_key
            self.hist_data.append(HistItem(
                observable_kwargs=(
                    None if from_weight
                    else self.parse_observable(key, order_observable)),
                min=values["min"],
                max=values["max"],
                bin_count=values["bin_count"],
                name=key,
                from_weight=from_weight,
            ))

    def ensure_pdf_set(self, pdf_set: str) -> misc.LhapdfPaths:
        """Make sure the requested LHAPDF set is available, downloading it into
        the first writable PDF directory if needed, and return the (possibly
        updated) LHAPDF resolution. Nothing is downloaded when the set is
        already present. LHAPDF itself is not needed: madspace reads the grid
        files directly, so without a usable lhapdf-config (or when 'lhapdf
        install' fails) the set is fetched straight from the LHAPDF server."""
        paths = lhapdf_paths()
        if paths.find_set(pdf_set):
            return paths
        if not paths.download_path:
            logger.debug("no writable PDF directory: cannot download %s", pdf_set)
            return paths
        logger.info("PDF set %s not found; downloading into %s",
                    pdf_set, paths.download_path)
        if paths.config:
            try:
                from madgraph.interface.common_run_interface import CommonRunCmd
                os.makedirs(paths.download_path, exist_ok=True)
                CommonRunCmd.install_lhapdf_pdfset_static(
                    paths.config, paths.download_path, pdf_set)
            except Exception as err:
                logger.debug("lhapdf could not install %s: %s", pdf_set, err)
        if not os.path.isdir(os.path.join(paths.download_path, pdf_set)):
            try:
                misc.download_lhapdf_set(pdf_set, paths.download_path)
            except Exception as err:
                logger.warning("Could not download PDF set %s: %s", pdf_set, err)
                return paths
        options._LHAPDF = paths.with_data_path(paths.download_path)
        # subprocesses (systematics, MadSpin, reweight) find it here too
        os.environ["LHAPDF_DATA_PATH"] = os.pathsep.join(options._LHAPDF.data_paths)
        return options._LHAPDF

    def _no_pdf_message(self, pdf_set: str) -> str:
        """Explain a missing PDF set in terms of the settings that fix it."""
        searched = os.pathsep.join(self.lhapdf.data_paths) or \
            "(no PDF set directory could be located)"
        if self.lhapdf.config:
            found = "using lhapdf-config: %s" % self.lhapdf.config
        else:
            found = "no lhapdf-config found (not needed for the download)"
        if self.lhapdf.download_path:
            download = ("the download from %s into %s failed (see the "
                        "warning above)" % (misc.LHAPDF_SETS_URL,
                                            self.lhapdf.download_path))
        else:
            download = "no writable directory to download the set into"
        return (
            "LHAPDF set %r, requested by [beam] pdf1/pdf2 in Cards/run_card.toml, "
            "was not found.\n"
            "  searched: %s\n"
            "  %s\n"
            "  %s\n"
            "Fix this in one of the following ways:\n"
            "  * check the set name against %s/pdfsets.index and your network\n"
            "  * install LHAPDF for this MadGraph:  MG7> install lhapdf6\n"
            "  * point MadGraph at an existing one:\n"
            "        MG7> set lhapdf /path/to/lhapdf-config\n"
            "        MG7> save options\n"
            "  * or set it for this directory only, by adding\n"
            "        lhapdf = /path/to/lhapdf-config\n"
            "    to %s\n"
            "  * or set $LHAPDF_DATA_PATH to a directory containing %r."
            % (pdf_set, searched, found, download, misc.LHAPDF_SETS_URL,
               os.path.join("Cards", "me5_configuration.txt"), pdf_set))

    def init_beam(self) -> None:
        beam_args = self.run_card["beam"]
        scale_args = self.run_card["scale"]

        # built lazily by build_systematics (needs the subprocess data)
        self.systematics = None
        self.systematics_data = None
        self.systematics_context = None
        self.event_histograms = None
        self.event_histograms_context = None

        if self.is_decay:
            # No beams: the total energy is the decaying particle's mass, and
            # "leptonic" is what the mappings call "no parton luminosity".
            self.e_cm = self.decaying_mass
            self.beam_energies = (float(self.e_cm), 0.0)
            self.beam_rapidity = 0.0
            self.leptonic = True
        else:
            ebeam1 = float(beam_args["ebeam1"])
            ebeam2 = float(beam_args["ebeam2"])
            self.beam_energies = (ebeam1, ebeam2)
            # The phase space is generated in the beams' centre-of-mass frame
            # (massless beams: s = 4 E1 E2) and boosted by this rapidity into
            # the lab frame, where the events are written and the cuts applied.
            self.e_cm = 2.0 * math.sqrt(ebeam1 * ebeam2)
            self.beam_rapidity = 0.5 * math.log(ebeam1 / ebeam2)
            self.leptonic = beam_args["leptonic"]

        # EVA (beam.eva): the W, Z and photons of two lepton beams. No PDF set
        # and alpha_s from the param card, so 'leptonic' in that sense, but x
        # is sampled (MadgraphSubprocess.ps_leptonic) and the densities are
        # applied per helicity inside the DifferentialCrossSection (eva_flux).
        self.eva = (not self.is_decay) and bool(beam_args.get("eva", False))
        self._eva_flux = None
        if self.eva:
            self.leptonic = True
            logger.info(
                "EVA beams: W/Z/photons from %s (%g GeV) and %s (%g GeV), "
                "order %s, %s evolution%s", beam_args["lepton1"],
                self.beam_energies[0], beam_args["lepton2"],
                self.beam_energies[1],
                ("LLA", "LP", "NLP")[int(beam_args["eva_order"])],
                beam_args["eva_evolution"],
                "" if beam_args["eva_xcut"] else ", no x cut")

        # gamma-UPC (beam.upc_flux): one tabulated two-photon luminosity
        # replaces the PDFs, as a dressed-lepton density does, so the run is
        # 'leptonic' in the sense of "no PDF" (alpha_s from the param card).
        # ebeam1/ebeam2 are the energies of the whole ions, as in madevent;
        # the phase space is generated per nucleon (see upc_luminosity.py).
        # Built lazily, from the subprocesses' lowest partonic energy.
        self.upc_flux = "" if self.is_decay else str(beam_args.get("upc_flux", ""))
        self.upc_ions = self.run_card.upc_ions()
        self._upc_luminosity = None
        if self.upc_flux:
            e1, e2 = upc_luminosity_module.nucleon_energies(
                self.beam_energies, self.upc_ions)
            self.e_cm = 2.0 * math.sqrt(e1 * e2)
            self.beam_rapidity = 0.5 * math.log(e1 / e2)
            self.leptonic = True
            logger.info(
                "gamma-UPC %s photon-photon luminosity: sqrt(s_NN) = %g GeV "
                "(Z,N = %s, %s)", self.upc_flux, self.e_cm, *self.upc_ions)

        # Monochromatic beams of massive particles (W/Z without EVA, muons of
        # a model with a muon mass): s and the rapidity of the beams are those
        # of the massive beam momenta, as madevent's stot (genps.f, lpp = 0),
        # not 4 E1 E2, for each subprocess (beam_kinematics). The phase-space
        # mapping then puts the incoming momenta on their mass shells.
        self.massive_beams = (
            self.leptonic and not self.is_decay and not self.eva
            and not self.upc_flux
            and not beam_args.get("lepton_density", ""))
        if self.massive_beams:
            self._massive_beams()

        # A dressed-lepton density is not the same thing as beam.leptonic:
        # 'leptonic' means no parton luminosity at all (monochromatic beams),
        # while a density brings ISR and, for the collider-specific sets,
        # beamstrahlung. Both are set for such a run -- there is no hadronic
        # PDF -- but the density is what supplies the luminosity.
        # Built lazily: which components radiate is not symmetric between the
        # beams, so the density needs the beam PDGs, and those come from the
        # subprocess data, which is not loaded yet.
        self._lepton_density_name = (
            beam_args.get("lepton_density", "") if not self.is_decay else "")
        self._lepton_density = None

        dynamical_scales = {
            "transverse_energy": ms.EnergyScale.transverse_energy,
            "transverse_mass": ms.EnergyScale.transverse_mass,
            "half_transverse_mass": ms.EnergyScale.half_transverse_mass,
            "partonic_energy": ms.EnergyScale.partonic_energy,
        }
        # "mlm" is not one of the closed-form scale choices: it needs the diagram
        # topologies of each subprocess, so the EnergyScale is built later, in
        # MadgraphSubprocess.init_madspace, from an MLMClustering instance.
        # "ckkwl" is the same clustering without the alpha_s and pdf ladders.
        self.ckkwl_scale = scale_args["dynamical_scale_choice"] == "ckkwl"
        if not self.is_decay:
            # the jets of the clustering and of a merging cut have to be the
            # massless quarks of the model: no free max_jet_flavor when merging
            self.run_card.check_mlm_max_jet_flavor(
                _proc_characteristic().get("max_jet_flavor", 0))
        if scale_args["dynamical_scale_choice"] in ("mlm", "ckkwl"):
            self.mlm_clustering = True
            self.scale_kwargs = {}
            if not self.is_decay:
                # where the shower of the particles that are not light partons
                # starts: the hardest scale of the event (max of the
                # core-process scale the clustering gives them, mu_F and the
                # light partons' pt_clust), or e_cm (the cm_energy of the
                # MLMClustering) for "collider_energy"; as
                # gridpack_setup.configure_mlm_shower_start does
                cfg = self.event_generator_config
                cfg.mlm_hardest_shower_scale = (
                    beam_args["mlm_shower_start"] == "hardest_scale"
                )
                cfg.mlm_collider_energy = self.e_cm
                cfg.mlm_max_jet_flavor = int(self.run_card["cuts.max_jet_flavor"])
        elif scale_args["dynamical_scale_choice"] in dynamical_scales:
            self.mlm_clustering = False
            self.scale_kwargs = dict(
                dynamical_scale_type=dynamical_scales[
                    scale_args["dynamical_scale_choice"]
                ],
                ren_scale_fixed=scale_args["fixed_ren_scale"],
                fact_scale_fixed=scale_args["fixed_fact_scale"],
                ren_scale=scale_args["ren_scale"],
                fact_scale1=scale_args["fact_scale1"],
                fact_scale2=scale_args["fact_scale2"],
                scale_factor=float(scale_args["scale_factor"]),
            )
        else:
            raise ValueError("Unknown dynamical scale choice")
        if self.is_decay and self.custom_functions.pop("scale", None) is not None:
            logger.warning("custom scale ignored: a decay uses the decaying mass")
        if self.is_decay and self.custom_functions.pop("pdf", None) is not None:
            logger.warning("custom pdf ignored: a decay has no parton densities")
        if self.mlm_clustering and not self.is_decay:
            # The merging needs the scales of its own clustering history: a
            # custom scale or a factor on it would move the merging scale away
            # from the one the shower is matched to.
            choice = scale_args["dynamical_scale_choice"]
            if self.custom_functions.pop("scale", None) is not None:
                logger.warning(
                    "custom scale ignored under dynamical_scale_choice = %s", choice)
            if float(scale_args["scale_factor"]) != 1.:
                logger.warning(
                    "scale_factor ignored under dynamical_scale_choice = %s", choice)
            # lepton beams have no factorisation scale, fixed by default
            if scale_args["fixed_ren_scale"] or (
                    scale_args["fixed_fact_scale"] and not self.leptonic):
                logger.warning(
                    "fixed_ren_scale/fixed_fact_scale ignored under "
                    "dynamical_scale_choice = %s: the scales come from the "
                    "clustering", choice)
        if self.is_decay:
            # One scale is available for a decay -- the decaying mass -- so use
            # it, fixed, whatever the card asks for. That includes "mlm": a
            # decay has no beams to cluster into, so there is no merging to do.
            if self.mlm_clustering:
                logger.warning(
                    "dynamical_scale_choice = %s has no meaning for a decay; "
                    "using the decaying mass as a fixed scale instead",
                    scale_args["dynamical_scale_choice"]
                )
                self.mlm_clustering = False
                self.ckkwl_scale = False
            self.scale_kwargs.setdefault(
                "dynamical_scale_type", ms.EnergyScale.half_transverse_mass
            )
            self.scale_kwargs.update(
                ren_scale_fixed=True,
                fact_scale_fixed=True,
                ren_scale=self.decaying_mass,
                fact_scale1=self.decaying_mass,
                fact_scale2=self.decaying_mass,
                scale_factor=1.,
            )

        if self.is_decay or self.leptonic:
            # No parton densities, so no PDF set to read (or download): alpha_s
            # is the 2-loop running of the param card's alpha_s(m_Z), as madevent
            # does without a PDF (Source/setrun.f, lpp1 = lpp2 = 0: asmz from
            # the param card, nloop = 2). The [beam] pdf1/pdf2 of a lepton
            # collider are not used.
            self.pdf_set = None
            self.pdf_set2 = None
            self.pdf_grid = None
            self.pdf_grid2 = None
            self.lhapdf = None
            self.pdf_dir = None
            self.pdf_dir2 = None
            if self.is_decay:
                self.fixed_alphas_info = self.write_fixed_alphas_info()
            else:
                fixed = ([float(scale_args["ren_scale"])]
                         if scale_args["fixed_ren_scale"] else [])
                self.fixed_alphas_info = self.write_fixed_alphas_info(
                    scales=fixed, nodes_per_decade=50, split_thresholds=True)
            self.alphas_grid = ms.AlphaSGrid(self.fixed_alphas_info)
            for context in self.contexts:
                self.alphas_grid.initialize_globals(context)
            self.running_coupling = ms.RunningCoupling(self.alphas_grid)
            return

        pdf_set = beam_args["pdf1"]
        self.pdf_set = pdf_set
        self.pdf_set2 = beam_args["pdf2"]
        self.fixed_alphas_info = None
        self.lhapdf = self.ensure_pdf_set(pdf_set)
        self.pdf_dir = self.lhapdf.find_set(pdf_set)
        if self.pdf_dir is None:
            raise RuntimeError(self._no_pdf_message(pdf_set))
        # A second grid only when the beams differ (and have a PDF at all);
        # otherwise beam 2 shares the first one.
        self.pdf_grid2 = None
        self.pdf_dir2 = self.pdf_dir
        if self.pdf_set2 != pdf_set:
            self.pdf_dir2 = self.ensure_pdf_set(self.pdf_set2).find_set(self.pdf_set2)
            if self.pdf_dir2 is None:
                raise RuntimeError(self._no_pdf_message(self.pdf_set2))
            if "pdf" not in self.custom_functions:
                self.pdf_grid2 = ms.PdfGrid(os.path.join(
                    self.pdf_dir2, self.pdf_set2, f"{self.pdf_set2}_0000.dat"))
                logger.info("PDF sets: %s (beam 1), %s (beam 2); alpha_s from %s",
                            pdf_set, self.pdf_set2, pdf_set)
        self.alphas_grid = ms.AlphaSGrid(os.path.join(self.pdf_dir, pdf_set, f"{pdf_set}.info"))
        if "pdf" in self.custom_functions:
            # alpha_s still comes from the PDF set of the run card
            self.pdf_grid = ms.CustomPdf(self.custom_functions["pdf"])
        else:
            self.pdf_grid = ms.PdfGrid(
                os.path.join(self.pdf_dir, pdf_set, f"{pdf_set}_0000.dat")
            )
        # The grid only covers a band in Q. Asking for a density above its
        # highest Q reads past the end of the interpolation and comes back as a
        # NaN, so the scale is capped there. A dynamical scale rarely gets near
        # it, but the madevent MLM scheme, which multiplies four clustering
        # scales together under a fourth root, can. A custom PDF brings no grid
        # to read the range from, so it is left uncapped.
        grids = [grid for grid in (self.pdf_grid, self.pdf_grid2)
                 if isinstance(grid, ms.PdfGrid)]
        self.max_scale = min(max(grid.q) for grid in grids) if grids else 0.0
        # the bottom of the same range, where the densities freeze
        self.min_pdf_scale = max(min(grid.q) for grid in grids) if grids else 0.0
        for context in self.contexts:
            if not isinstance(self.pdf_grid, ms.CustomPdf):
                self.pdf_grid.initialize_globals(context)
            if self.pdf_grid2 is not None:
                # the prefix ms.Integrand reads the second beam's grid from
                # (Integrand::pdf2_prefix)
                self.pdf_grid2.initialize_globals(context, "beam2")
            self.alphas_grid.initialize_globals(context)
        self.running_coupling = ms.RunningCoupling(self.alphas_grid)

    # ------------------------------------------------------------------
    # scale / PDF systematics
    # ------------------------------------------------------------------
    def systematics_enabled(self) -> bool:
        """The native scale/PDF weights are requested ([systematics] enable, or
        the legacy [generation] systematics alias)."""
        try:
            enabled = bool(self.run_card["systematics"]["enable"])
        except Exception:
            enabled = False
        if not enabled:
            try:
                enabled = bool(self.run_card["generation"]["systematics"])
            except Exception:
                enabled = False
        if enabled and "pdf" in getattr(self, "custom_functions", {}):
            # the variations re-evaluate the PDF set, which a custom PDF replaces
            if not getattr(self, "_warned_custom_pdf_systematics", False):
                logger.warning("systematics are disabled with a custom pdf")
                self._warned_custom_pdf_systematics = True
            return False
        return enabled

    @staticmethod
    def pdf_set_info(info_path: str) -> dict:
        """Read SetIndex, NumMembers, ErrorType and SetDesc from an LHAPDF
        .info file (missing keys get neutral defaults)."""
        info = {"SetIndex": 0, "NumMembers": 1, "ErrorType": "", "SetDesc": ""}
        try:
            with open(info_path) as f:
                for line in f:
                    key, sep, value = line.partition(":")
                    key = key.strip()
                    if not sep or key not in info:
                        continue
                    value = value.strip().strip('"').strip("'")
                    if key in ("SetIndex", "NumMembers"):
                        info[key] = int(value)
                    else:
                        info[key] = value
        except OSError as err:
            logger.warning("could not read %s: %s", info_path, err)
        return info

    def resolve_pdf_set_name(self, entry: str) -> tuple[str, int | None]:
        """Turn a [systematics] pdf entry ("<set>", "<lhaid>", "<set>@<member>",
        "<lhaid>@<member>") into (set name, member or None) using the LHAPDF
        pdfsets.index when an id is given."""
        member = None
        if "@" in entry:
            entry, member_str = entry.split("@", 1)
            member = int(member_str)
        entry = entry.strip()
        if not entry.isdigit():
            return entry, member
        lhaid = int(entry)
        index_path = os.path.join(self.pdf_dir or "", "pdfsets.index")
        sets = []
        try:
            with open(index_path) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        sets.append((int(parts[0]), parts[1]))
        except OSError:
            raise ValueError(
                "cannot resolve LHAPDF id %s: no %s" % (lhaid, index_path))
        for set_id, name in sets:
            if set_id == lhaid:
                return name, member
        # an id inside a set's member range
        sets.sort()
        for (set_id, name), (next_id, _) in zip(sets, sets[1:] + [(None, None)]):
            if set_id < lhaid and (next_id is None or lhaid < next_id):
                return name, lhaid - set_id if member is None else member
        raise ValueError("cannot resolve LHAPDF id %s" % lhaid)

    def resolve_pdf_variations(self) -> list:
        """Expand the [systematics] pdf entries into ms.PdfMemberSpec objects
        (downloading the sets when needed). The nominal member itself is never
        listed: the calculator adds it as the central weight of its group."""
        entries = self.run_card["systematics"]["pdf"]
        if isinstance(entries, str):
            entries = [entries]
        specs = []
        seen = set()
        for raw in entries:
            entry = str(raw).strip()
            if not entry or entry.lower() in ("none", "no", "false"):
                continue
            if entry.lower() == "central":
                continue
            if entry.lower() == "errorset":
                set_name, member = self.pdf_set, None
            else:
                set_name, member = self.resolve_pdf_set_name(entry)
            variation_lhapdf = self.ensure_pdf_set(set_name)
            variation_dir = variation_lhapdf.find_set(set_name)
            if variation_dir is None:
                logger.warning("PDF set %s not available; its variation is skipped", set_name)
                continue
            info_path = os.path.join(variation_dir, set_name, f"{set_name}.info")
            if not os.path.exists(info_path):
                logger.warning("PDF set %s not available; its variation is skipped", set_name)
                continue
            info = self.pdf_set_info(info_path)
            is_nominal = set_name == self.pdf_set
            if member is not None:
                members = [member]
            else:
                members = list(range(info["NumMembers"]))
                if is_nominal:
                    members = members[1:]
                    if not members:
                        logger.warning(
                            "PDF set %s has a single member: no PDF uncertainty can be "
                            "computed from it. Use a set with error members in "
                            "[systematics] pdf (e.g. a PDF4LHC or NNPDF error set).",
                            set_name)
            for m in members:
                if is_nominal and m == 0:
                    continue
                if (set_name, m) in seen:
                    continue
                seen.add((set_name, m))
                grid_file = os.path.join(variation_dir, set_name, f"{set_name}_{m:04d}.dat")
                if not os.path.exists(grid_file):
                    logger.warning("PDF member file %s not found; skipped", grid_file)
                    continue
                specs.append(ms.PdfMemberSpec(
                    set_name=set_name, set_lhaid=info["SetIndex"], member=m,
                    grid_file=grid_file, info_file=info_path,
                    error_type=info["ErrorType"], description=info["SetDesc"],
                ))
        return specs

    def build_systematics_args(self) -> list:
        """One ms.SubprocessSystArgs per (unmerged) subprocess: the alpha_s power
        of |M|^2 and the beam parton ids of every flavor index, indexed like the
        LHECompleter (subprocess_index / flavor_index of the combined events)."""
        args = []
        for meta in self.subprocess_data:
            beam_pdgs = [
                [int(flavor["options"][0][0]), int(flavor["options"][0][1])]
                for flavor in event_flavors(meta, self)
            ]
            args.append(ms.SubprocessSystArgs(
                qcd_power=int(meta.get("qcd_power", -1)), beam_pdgs=beam_pdgs))
        return args

    def build_systematics(self):
        """Create the ms.SystematicsCalculator from the [systematics] section, or
        None when disabled. Also keeps the JSON description needed by gridpacks."""
        if not self.systematics_enabled():
            self.systematics = None
            return None
        syst = self.run_card["systematics"]
        config = ms.SystematicsConfig()
        config.mur = [float(v) for v in syst["mur"]]
        config.muf = [float(v) for v in syst["muf"]]
        # the emission scale of the MLM alpha_s vertices, which only an MLM
        # sample with per-vertex alpha_s has
        if (self.mlm_clustering and not self.is_decay
                and self.run_card["scale"]["dynamical_scale_choice"] != "ckkwl"
                and self.run_card["beam"]["alphas_reweighting"] != "none"):
            config.alps = [float(v) for v in syst["alps"]]
        else:
            config.alps = [1.0]
        # the pdf reweighting ladder of an MLM sample, varied as madevent's
        # systematics vary it; a varied scale is kept inside the PDF grid,
        # where LHAPDF freezes it for madevent
        config.pdf_ladder = mlm_pdf_ladder(
            self.run_card, self.mlm_clustering, self.is_decay, self.leptonic)
        if config.pdf_ladder:
            config.ladder_min_scale = float(self.min_pdf_scale)
            config.ladder_max_scale = float(self.max_scale)
        config.together = bool(syst["together"])
        config.dyn_scales = self.resolve_dynamical_scales()
        # alternative dynamical scales get the same factor as the nominal one
        config.scale_factor = float(self.run_card["scale.scale_factor"])
        config.write_inputs = bool(syst["write_inputs"])
        config.has_pdf = not self.leptonic
        # Without parton luminosity -- a decay, or leptonic beams -- there is no
        # nominal PDF *set* to describe and no PDF variation to compute, so
        # has_pdf gates the nominal-set metadata and the member list below.
        # The alpha_s grid is a separate matter: the mu_R variations always need
        # one, so its .info file has to be recorded whatever has_pdf says. It
        # is the PDF set's with beam densities, else the param-card grid that
        # init_beam() wrote (a decay, leptonic beams).
        if self.pdf_dir is not None:
            info_path = os.path.join(self.pdf_dir, self.pdf_set, f"{self.pdf_set}.info")
        else:
            info_path = self.fixed_alphas_info
        if config.has_pdf:
            info = self.pdf_set_info(info_path)
            config.nominal_set_name = self.pdf_set
            config.nominal_lhaid = info["SetIndex"]
            config.nominal_error_type = info["ErrorType"]
            config.nominal_description = info["SetDesc"]
            if self.pdf_grid2 is None:
                config.pdf_members = self.resolve_pdf_variations()
            else:
                logger.warning(
                    "systematics: the beams use different PDF sets (%s, %s), so "
                    "no PDF variation is computed; the scale variations use both "
                    "sets", self.pdf_set, self.pdf_set2)
                config.pdf_members = []
        else:
            config.pdf_members = []
        args = self.build_systematics_args()
        # the PDFs, alpha_s and (for mixed-order subprocesses) the matrix
        # elements are evaluated with the batched madspace functions on this
        # CPU context
        self.systematics_context = ms.Context(device=ms.cpu_device(), thread_count=1)
        matrix_elements, flavor_remap, me_backend = self.build_systematics_matrix_elements(
            args, self.systematics_context)
        self.systematics = ms.SystematicsCalculator(
            config, args, self.pdf_grid, self.alphas_grid,
            self.systematics_context, matrix_elements, flavor_remap,
            nominal_pdf2=self.pdf_grid2 if config.has_pdf else None)
        for warning in self.systematics.warnings:
            logger.warning("systematics: %s", warning)
        self.systematics_data = {
            "config": json.loads(config.to_json()),
            "subproc_args": [json.loads(a.to_json()) for a in args],
            "nominal_grid_file": os.path.join(
                self.pdf_dir, self.pdf_set, f"{self.pdf_set}_0000.dat")
                if config.has_pdf else None,
            "nominal_grid_file2": os.path.join(
                self.pdf_dir2, self.pdf_set2, f"{self.pdf_set2}_0000.dat")
                if config.has_pdf and self.pdf_grid2 is not None else None,
            "nominal_info_file": info_path,
            # matrix elements re-evaluated for the mixed-order subprocesses
            "me_paths": [meta["me_path"] for meta in self.subprocess_data],
            # and their helicity choices, see helicity_choice()
            "helicity_choices": [self.helicity_choices.get(meta["me_path"]) or []
                                 for meta in self.subprocess_data],
            "me_backend": me_backend,
            "flavor_remap": flavor_remap,
            "me_frame": self.me_frame,
            "incoming_count": self.incoming_count,
        }
        return self.systematics

    _DYN_SCALE_CODES = {
        "transverse_energy": 1, "transverse_mass": 2,
        "half_transverse_mass": 3, "partonic_energy": 4,
    }

    def resolve_dynamical_scales(self) -> list:
        """[systematics] dynamical_scale entries (names or systematics.py codes
        1-4) as codes, without the choice the events were generated with."""
        try:
            entries = self.run_card["systematics"]["dynamical_scale"]
        except Exception:
            return []
        if isinstance(entries, str):
            entries = [entries]
        generated = None
        # a custom scale replaces dynamical_scale_choice, so no variation is redundant
        custom_scale = "scale" in getattr(self, "custom_functions", {})
        if not (self.run_card["scale.fixed_ren_scale"] and self.run_card["scale.fixed_fact_scale"] or custom_scale):
            generated = self._DYN_SCALE_CODES.get(self.run_card["scale.dynamical_scale_choice"])
        codes = []
        for raw in entries:
            entry = str(raw).strip().lower()
            if not entry:
                continue
            if entry.isdigit():
                code = int(entry)
            elif entry in self._DYN_SCALE_CODES:
                code = self._DYN_SCALE_CODES[entry]
            else:
                raise ValueError("unknown dynamical scale choice %r in [systematics] "
                                 "dynamical_scale" % raw)
            if code not in (1, 2, 3, 4):
                raise ValueError("dynamical scale code %s must be 1-4" % code)
            if code == generated or code in codes:
                continue
            codes.append(code)
        return codes

    def build_systematics_matrix_elements(self, args, context):
        """For the subprocesses whose |M|^2 mixes several powers of alpha_s
        (qcd_power = -1), load the matrix element into the systematics CPU
        context so that the renormalisation scale variations can re-evaluate it
        at the varied alpha_s. Returns ([MatrixElement or None per subprocess],
        flavor remap, backend name); empty when nothing is needed or no CPU
        library exists."""
        need = [i for i, a in enumerate(args) if a.qcd_power < 0]
        empty = ([], [], None)
        if not need or self.run_card["run"]["dummy_matrix_element"]:
            return empty
        cpu_backends = [b for b in self.backends if not b.startswith(("cuda", "hip"))]
        if not cpu_backends:
            logger.warning("systematics: no CPU matrix-element library available, the "
                           "renormalisation scale variations of the mixed-order "
                           "subprocesses cannot be computed")
            return empty
        backend = cpu_backends[0]
        matrix_elements = []
        flavor_remap = []
        for i, meta in enumerate(self.subprocess_data):
            flavor_remap.append([int(f["index"]) for f in event_flavors(meta, self)])
            if i not in need:
                matrix_elements.append(None)
                continue
            api = context.load_matrix_element(
                meta["me_path"].format(device=backend, fptype=self.fptype),
                self.param_card_path,
                me_parameters(self.run_card),
                self.helicity_choices.get(meta["me_path"]) or [])
            matrix_elements.append(ms.MatrixElement(
                api,
                [ms.MatrixElement.momenta_in, ms.MatrixElement.alpha_s_in,
                 ms.MatrixElement.flavor_in],
                [ms.MatrixElement.matrix_element_out],
                False,
                self.me_frame,
                self.incoming_count,
            ))
        logger.info("systematics: re-evaluating the matrix element of %d mixed-order "
                    "subprocess(es) for the renormalisation scale variations", len(need))
        return matrix_elements, flavor_remap, backend

    def build_event_histograms(self):
        """ms.EventHistograms for the [histograms] observables, filled with the
        written events and all their variation weights (info.json
        "event_histograms"); None without histograms."""
        if not self.hist_data \
                or not self.run_card['histograms.postprocessing_histograms']:
            self.event_histograms = None
            return None
        context = ms.Context(device=ms.cpu_device(), thread_count=1)
        specs = [
            ms.EventHistogramSpec(
                name=item.name, min=item.min, max=item.max,
                bin_count=item.bin_count, from_weight=item.from_weight)
            for item in self.hist_data
        ]
        from_momenta = [item for item in self.hist_data if not item.from_weight]
        observables = []
        for meta in self.subprocess_data:
            if not from_momenta:
                # nothing to evaluate on the momenta (only the weight is
                # histogrammed): no observable runtime to build
                observables.append(None)
                continue
            all_pids = clean_pids(meta["incoming"]) + clean_pids(meta["outgoing"])
            values = ms.ObservableValues([
                build_observable(
                    observable_pids(meta, item.observable_kwargs),
                    len(meta["incoming"]), item.observable_kwargs
                )
                for item in from_momenta
            ])
            observables.append(ms.SubprocessObservables(values, len(all_pids)))
        # the weight histograms are drawn in units of the unit weight sigma_abs
        # (the cross section of a sample without negative weights)
        self.event_histograms_context = context
        self.event_histograms = ms.EventHistograms(
            context, specs, observables,
            reference_weight=self._mean_event_weight())
        return self.event_histograms

    def _mean_event_weight(self) -> float:
        """The unit weight of the unweighted events, sigma_abs, used as the
        unit of the weight histograms: the cross section of a positive sample,
        and for one with negative weights (an interference) what puts them at
        +-1 rather than dividing by a signed, possibly small, total. 0 (the raw
        weight) when it is not available."""
        try:
            return float(self.event_generator.status().mean_abs)
        except Exception as error:
            logger.debug("no cross section for the weight histograms: %s", error)
            return 0.

    def log_systematics_summary(self) -> None:
        """Print the scale/PDF uncertainties on the total cross section (the
        per-variation cross sections are in events.weights.json / info.json)."""
        if self.systematics is None or self.systematics.weight_count == 0:
            return
        summary = json.loads(self.systematics.summary())
        # the percentages come from systematics_summary, which get_result()
        # reads too: the box and the scan row must not disagree, so neither
        # computes them itself
        xsec = systematics_summary.nominal_cross_section(summary)
        if xsec is None:
            return
        def format_variation(up, down):
            # right-justify the signed numbers (not the sign alone) so the %
            # values line up across rows, with extra spacing between the two
            return f"{'+%.3g' % up:>6}%   {'-%.3g' % down:>6}%"

        scale_count = sum(1 for v in self.systematics.variations
                          if v.is_scale or v.is_emission)
        member_count = len(self.systematics.members)
        rows = [("Variations per event:",
                 f"{self.systematics.weight_count} ({scale_count} scale, {member_count} PDF members)")]
        for pdf in summary.get("pdf", []):
            rows.append(("PDF set:", f"{pdf['pdf_set']}, {pdf['error_type']}"))
        rows.append(("Original cross-section:", f"{xsec} pb"))
        scale = systematics_summary.scale_percentages(summary)
        if scale is not None:
            rows.append(("Scale variation:", format_variation(*scale)))
        emission = systematics_summary.emission_percentages(summary)
        if emission is not None:
            rows.append(("Emission scale variation:", format_variation(*emission)))
        for _entry, up, down in systematics_summary.pdf_percentages(summary):
            rows.append(("PDF variation:", format_variation(up, down)))
        if self.event_generator_config.verbosity == ms.Verbosity.pretty:
            box = ms.PrettyBox("Systematics", len(rows), [24, 0])
            box.set_column(0, [label for label, _ in rows])
            box.set_column(1, [value for _, value in rows])
            box.print_first()
        else:
            for label, value in rows:
                logger.info("systematics, %s %s", label, value)

    # the scale below which the param-card alpha_s is frozen (write_fixed_alphas_info)
    ALPHAS_FREEZE_SCALE = 1.0

    # the quark masses at which the 2-loop running changes its number of
    # flavours (Alphas_Runner and Source/alfas_functions.f)
    ALPHAS_THRESHOLDS = (1.42, 4.7)

    def write_fixed_alphas_info(self, scales=None, nodes_per_decade=4,
                                split_thresholds=False) -> str:
        """Write a minimal LHAPDF ``.info`` with the alpha_s of a run without
        parton densities: a decay, or leptonic beams.

        There is no PDF set to take alpha_s from -- and demanding one (possibly
        downloading it) just to evaluate a coupling would be absurd. Like
        madevent without a PDF (Source/setrun.f and alfas_functions.f,
        ``nloop = 2``) it is the 2-loop running from the alpha_s(m_Z) of the
        param card -- not alpha_s(m_Z) itself, which overshoots
        alpha_s(125 GeV) by 4.7% (and h > g g, which goes like alpha_s^2, by
        9.7%).

        The grid carries the running from 1 GeV to 100 TeV with
        ``nodes_per_decade`` nodes per decade, plus a node exactly at each of
        ``scales`` (default: the decaying mass, the one scale of a decay), so
        the interpolation returns alpha_s there untouched. A collision with a
        dynamical scale reads the grid between its nodes, hence the denser
        grid init_beam() asks for, which also has ``split_thresholds``: the
        c and b thresholds get a doubled node, which AlphaSGrid (as LHAPDF)
        reads as the boundary between two subgrids, so that the cubic
        interpolation does not smooth the kink of the running there. With 50
        nodes per decade the grid is then within 1e-5 of the running above
        2 GeV and 4e-6 above 10 GeV (2e-4 between 1 and 1.2 GeV); with 20 and
        no split, 6e-4 at the b threshold. Below ALPHAS_FREEZE_SCALE (or wherever the
        running stops being defined, closer to the Landau pole) alpha_s is
        frozen at its last value: a light decaying particle (the muon, ...)
        has no QCD to speak of, and its widths must not fail on a coupling
        they do not use.
        """
        # SMINPUTS entry 3 is alpha_s(m_Z), the same value the Fortran
        # parameter setup feeds to G.
        alpha_s_mz = float(self.param_card.get_value("sminputs", 3))
        runner = Alphas_Runner(alpha_s_mz, 2, cmass=1.42, bmass=4.7)
        decay = scales is None
        if decay:
            scales = [float(self.decaying_mass)]
        scales = sorted(set(float(q) for q in scales if q > 0))
        path = os.path.join(self.run_path, "fixed_alphas.info")
        # AlphaSGrid interpolates in log(q^2) across the grid, so give it a
        # comfortable number of nodes rather than the bare minimum of three.
        nodes = [10 ** (i / float(nodes_per_decade))
                 for i in range(0, 5 * nodes_per_decade + 1)]
        exact = sorted(set(scales + (list(self.ALPHAS_THRESHOLDS)
                                     if split_thresholds else [])))
        q_values = sorted(
            [q for q in nodes if all(abs(q / s - 1) > 1e-9 for s in exact)]
            + exact
        )

        def running(q):
            try:
                value = runner(q)
            except (ArithmeticError, ValueError):
                return None
            return value if math.isfinite(value) and value > 0 else None

        # from the top down, freezing at the first scale where the running is
        # not used (below ALPHAS_FREEZE_SCALE) or not defined
        values = {}
        frozen = None
        for q in reversed(q_values):
            value = None
            if frozen is None and q >= self.ALPHAS_FREEZE_SCALE:
                value = running(q)
            if value is None:
                if frozen is None:
                    if not values:
                        raise ValueError(
                            f"alpha_s({q:g} GeV) cannot be computed from "
                            f"alpha_s(m_Z) = {alpha_s_mz:g}"
                        )
                    frozen = min(values)
                value = values[frozen]
            values[q] = value
        if split_thresholds:
            # a subgrid needs two intervals at least: its first and last
            # derivatives are one-sided
            for threshold in self.ALPHAS_THRESHOLDS:
                if threshold not in values:
                    continue
                index = q_values.index(threshold)
                edges = [i for i, (q1, q2) in
                         enumerate(zip(q_values, q_values[1:])) if q1 == q2]
                below = index - max([e + 1 for e in edges if e < index] + [0])
                above = min([e for e in edges if e > index]
                            + [len(q_values) - 1]) - index
                if below >= 2 and above >= 2:
                    q_values.insert(index, threshold)
        alpha_s_values = [values[q] for q in q_values]
        if decay and frozen is not None and scales[0] < frozen:
            logger.info(
                "decay mode: alpha_s frozen below %g GeV at alpha_s(%g GeV) = "
                "%.6g (decaying mass %g GeV)", frozen, frozen, values[frozen],
                scales[0],
            )
        with open(path, "w") as f:
            f.write("SetDesc: 2-loop running alpha_s from the param card "
                    "(no parton densities)\n")
            f.write(
                "AlphaS_Qs: [%s]\n" % ", ".join(f"{q:.12g}" for q in q_values)
            )
            f.write(
                "AlphaS_Vals: [%s]\n"
                % ", ".join(f"{a:.12g}" for a in alpha_s_values)
            )
        if decay:
            logger.info(
                "decay mode: alpha_s(mu = %g GeV) = %.6g (2-loop running from "
                "alpha_s(m_Z) = %g, as madevent)",
                scales[0], values[scales[0]], alpha_s_mz,
            )
        else:
            logger.info(
                "no PDF: alpha_s is the 2-loop running of alpha_s(m_Z) = %g "
                "from the param card, as madevent (the [beam] pdf sets are "
                "not used)", alpha_s_mz,
            )
        return path

    def init_generator_config(self) -> None:
        run_args = self.run_card["run"]
        gen_args = self.run_card["generation"]
        vegas_args = self.run_card["vegas"]
        cfg = ms.GeneratorConfig()
        cfg.target_count = gen_args["events"]
        cfg.vegas_damping = vegas_args["damping"]
        cfg.adaptive_discrete = vegas_args["adaptive_discrete"]
        cfg.max_overweight_truncation = gen_args["max_overweight_truncation"]
        cfg.freeze_max_weight_after = gen_args["freeze_max_weight_after"]
        cfg.start_batch_size = vegas_args["start_batch_size"]
        cfg.max_batch_size = vegas_args["max_batch_size"]
        cfg.survey_min_iters = gen_args["survey_min_iters"]
        cfg.survey_max_iters = gen_args["survey_max_iters"]
        cfg.survey_target_precision = gen_args["survey_target_precision"]
        cfg.optimization_patience = vegas_args["optimization_patience"]
        cfg.optimization_threshold = vegas_args["optimization_threshold"]
        cfg.cpu_batch_size = gen_args["cpu_batch_size"]
        cfg.gpu_batch_size = gen_args["gpu_batch_size"]
        cfg.verbosity = resolve_verbosity(run_args["verbosity"])
        cfg.combine_thread_count = run_args["combine_thread_pool_size"]
        cfg.cut_efficiency_threshold = gen_args["cut_efficiency_threshold"]
        cfg.max_cut_repetitions = gen_args["max_cut_repetitions"]
        self.event_generator_config = cfg
        self.event_generator = None

    def me_layout(self) -> tuple[list[list], list[int], dict[str, int]]:
        """The matrix elements in the order they are loaded into a context
        (after the custom functions) as [path, init path, parameters], the
        position of the first one of every subprocess (merge group) in it, and
        the position of every AmpliCol library by its path. The compiled
        functions refer to a matrix element by its position, so a run that
        integrates only some of the subprocesses still loads them at their
        position in the full list, which is also the order data.json of a
        gridpack lists them in. An AmpliCol library is loaded once, for the
        first subprocess that needs it, followed by its full-colour ratio."""
        if self.merged_subprocess_data is None:
            groups = [[i] for i in range(len(self.subprocess_data))]
        else:
            groups = [meta["subprocesses"] for meta in self.merged_subprocess_data]
        full_colour = self.run_card["amplicol"]["color_accuracy"] != "lc"
        entries = []
        offsets = []
        amplicol_positions = {}
        for group in groups:
            offsets.append(len(entries))
            for i in group:
                meta = self.subprocess_data[i]
                if not is_amplicol(meta):
                    entries.append([meta["me_path"], self.param_card_path,
                                    me_parameters(self.run_card)])
                    continue
                parameters = amplicol_parameters(meta, self)
                libraries = [(meta["me_path"], meta["artifact"])]
                if full_colour:
                    libraries.append((meta["ratio_path"], meta["ratio_artifact"]))
                for path, artifact in libraries:
                    if path not in amplicol_positions:
                        amplicol_positions[path] = len(entries)
                        entries.append([path, artifact, parameters])
        return entries, offsets, amplicol_positions

    def init_subprocesses(self) -> None:
        self.backends = self.compile_matrix_elements()
        metas = (
            self.subprocess_data if self.merged_subprocess_data is None
            else self.merged_subprocess_data
        )
        selection = self.run_card["phasespace"]["subprocess_selection"]
        if any(subproc_id >= len(metas) for subproc_id in selection):
            raise ValueError(
                f"subprocess_selection {list(selection)} names a subprocess beyond "
                f"the {len(metas)} of this process"
            )
        self.selected_subprocess_ids = sorted(selection) or list(range(len(metas)))
        # positions only matter for a selection
        self.amplicol_positions = None
        me_offsets = None
        if selection:
            _, me_offsets, self.amplicol_positions = self.me_layout()
        self.subprocesses = []
        for subproc_id in self.selected_subprocess_ids:
            meta = metas[subproc_id]
            unmerged = None if self.merged_subprocess_data is None else self.subprocess_data
            first = self.subprocess_data[
                meta["subprocesses"][0] if unmerged is not None else subproc_id]
            # an AmpliCol subprocess is never merged with another one
            subproc_class = AmplicolSubprocess if is_amplicol(first) else MadgraphSubprocess
            # an AmpliCol subprocess finds its libraries by path, see amplicol_positions
            kwargs = ({} if me_offsets is None or is_amplicol(first)
                      else {"me_index": me_offsets[subproc_id]})
            self.subprocesses.append(
                subproc_class(self, meta, subproc_id, unmerged, **kwargs))

    def compile_matrix_elements(self) -> list[str]:
        """Build the matrix-element library of every subprocess, and return the
        build backend of each requested device (in the same order).

        A 'cpu' device builds the backend named by the 'cpu_mode' entry; the
        cuda/hip devices ignore cpu_mode and build their own backend. A
        cpu_mode of 'auto' is resolved to the actual SIMD backend chosen on
        this machine.

        SubProcesses/makefile is a dispatcher over the P* directories, so a
        single 'make -j N' there builds all the subprocesses at once with one
        shared pool of N jobs: no subprocess is built with N jobs while the
        others wait, and none is limited to N/#subprocesses jobs either.
        """
        device_names = self.run_card["run"]["device"]
        if not isinstance(device_names, list):
            device_names = [device_names]
        cpu_mode = self.run_card["run"]["cpu_mode"]
        backends = [backend_of(name, cpu_mode) for name in device_names]
        # FPTYPE is part of the library names ({fptype} in me_path)
        fptype = self.fptype = fptype_of(self.run_card["run"]["precision"])
        self.compile_amplicol()
        madmatrix_data = [
            meta for meta in self.subprocess_data if not is_amplicol(meta)
        ]
        self.helicity_choice_build = None
        self.precision_check_builds = None
        if not madmatrix_data:
            return backends

        first_proc_path = madmatrix_data[0]["path"]
        subproc_path = os.path.dirname(first_proc_path)

        # Resolve cpu_mode='auto' once (the build rules pick the best SIMD
        # backend available here), so all subprocesses agree on the library names.
        auto_backend = None
        if "auto" in backends:
            auto_backend = resolve_auto_backend(first_proc_path)
            logger.info("cpu_mode 'auto' resolved as '%s'", auto_backend)
        resolved = [
            auto_backend if backend == "auto" else backend
            for backend in backends
        ]

        nb_core = self.run_card["run"]["cpu_thread_pool_size"]
        if not nb_core or nb_core < 0:
            nb_core = os.cpu_count() or 1

        log_path = os.path.join(self.run_path, "compile_subprocesses.log")
        # --hel_recycling: the build of a recycled subprocess is for the good
        # helicities and vanishing amplitudes at the parameters of this run
        # (a CPU build: a cuda/hip one ignores them, see below; so does dd)
        if fptype != "dd" and any(not b.startswith(("cuda", "hip")) for b in resolved):
            self.update_hel_recycling(madmatrix_data, nb_core)
        # --hel_recycling is a CPU build: on a cuda/hip device the same output
        # compiles the plain matrix element (see backend/gpu/SigmaKin.cc)
        recycled = [
            os.path.basename(meta["path"]) for meta in madmatrix_data
            if os.path.isfile(os.path.join(meta["path"], "HelRecycling.inc"))
        ]
        gpu_backends = [b for b in resolved if b.startswith(("cuda", "hip"))]
        if recycled and gpu_backends:
            logger.info(
                "helicity recycling is CPU only: the %s build of %s uses the "
                "plain matrix element", "/".join(gpu_backends), ", ".join(recycled)
            )
        # On a CPU the recycled build itself falls back to the plain matrix
        # element when its tables are too big for the SIMD width (see
        # hrUseRecycling in backend/{cpu,simd}/SigmaKin.cc, which prints so when
        # it runs). The limit and the row-by-row color sum are the hidden
        # run-card entries hel_recycling_max_mb / hel_recycling_row_color_sum
        # (else HRMAXMB / HRNOBLAS from the environment), passed to make.
        hr_args = self.hel_recycling_make_args()
        hr_flags = ":".join(arg.split("=", 1)[1] for arg in hr_args)
        # the good helicities are chosen on a CPU build (helicity_choice()):
        # the CPU one of the run, else one in scalar double precision
        cpu_backends = [b for b in resolved if not b.startswith(("cuda", "hip"))]
        self.helicity_choice_build = (
            (cpu_backends[0], fptype) if cpu_backends else ("scalar", "d"))
        builds = [(backend, fptype) for backend in resolved]
        if not cpu_backends and not self.run_card["run"]["dummy_matrix_element"]:
            builds.append(self.helicity_choice_build)
        # (not 'backend, fptype': a GPU-only run's last build is the scalar
        # all64 one of the helicity choice, and the precision check below
        # needs the run's fptype)
        for build_backend, build_fptype in builds:
            # by library: the flavours of a split subprocess share one; a library
            # built with other recycling settings is rebuilt too: its SigmaKin.o
            # records them in build.<backend>_<fptype>/.hrflags (madmatrix.mk)
            missing = list({
                meta["me_path"]: meta for meta in madmatrix_data
                if not os.path.isfile(
                    meta["me_path"].format(device=build_backend, fptype=build_fptype)
                )
                or self.hel_recycling_flags_changed(
                    meta["path"], build_backend, build_fptype, hr_flags)
            }.values())
            if not missing:
                continue
            logger.info(
                f"Start compilation of SubProcesses for device '{build_backend}' "
                f"({len(missing)} subprocess(es), {nb_core} parallel job(s)), "
                f"see log detail in {log_path}"
            )
            start_time = time.time()
            make_args = [f"BACKEND={build_backend}", f"FPTYPE={build_fptype}",
                         "USEBUILDDIR=1"]
            make_args += self.extra_make_args + hr_args
            if (len(missing) >= PCH_MIN_SUBPROCESSES
                    and not any(arg.startswith("PCH=") for arg in make_args)):
                make_args.append("PCH=1")
            self.make_subprocesses(subproc_path, make_args, nb_core, log_path)
            logger.info(
                f"Compilation of SubProcesses done in {time.time() - start_time:.1f} s"
            )
        self.compile_precision_check(
            madmatrix_data, subproc_path, cpu_backends, fptype, builds,
            hr_args, hr_flags, nb_core, log_path)
        return resolved

    def precision_check_enabled(self, fptype: str) -> bool:
        """Whether this run checks the precision of its matrix elements on a
        fraction of its events (see precision_check.py). A card without the
        entry checks nothing. dd is more precise than its all64 reference,
        so it checks nothing either."""
        return (
            fptype not in ("d", "dd")
            and float(self.run_card["run"].get("precision_check", 0)) > 0
            and not self.run_card["run"]["dummy_matrix_element"]
            and self.gridpack_run_mode == "regular"
            and not self.gridpack_data_only
        )

    def compile_precision_check(
        self, madmatrix_data, subproc_path, cpu_backends, fptype, builds,
        hr_args, hr_flags, nb_core, log_path
    ) -> None:
        """Build the two CPU libraries the precision check compares: one in
        the precision of the run and one in all64 (FPTYPE=d), on the CPU
        backend of the run, else on the scalar one. A failure only disables
        the check."""
        if not self.precision_check_enabled(fptype):
            return
        backend = cpu_backends[0] if cpu_backends else "scalar"
        checks = [(backend, fptype), (backend, "d")]
        try:
            for build_backend, build_fptype in checks:
                if (build_backend, build_fptype) in builds:
                    continue
                # by library, as above
                missing = list({
                    meta["me_path"]: meta for meta in madmatrix_data
                    if not os.path.isfile(meta["me_path"].format(
                        device=build_backend, fptype=build_fptype))
                    or self.hel_recycling_flags_changed(
                        meta["path"], build_backend, build_fptype, hr_flags)
                }.values())
                if not missing:
                    continue
                logger.info(
                    "precision check (%s of the events): compilation of SubProcesses "
                    "for '%s' with FPTYPE=%s, see log detail in %s",
                    self.run_card["run"]["precision_check"], build_backend,
                    build_fptype, log_path)
                start_time = time.time()
                make_args = [f"BACKEND={build_backend}", f"FPTYPE={build_fptype}",
                             "USEBUILDDIR=1"] + self.extra_make_args + hr_args
                if (len(missing) >= PCH_MIN_SUBPROCESSES
                        and not any(arg.startswith("PCH=") for arg in make_args)):
                    make_args.append("PCH=1")
                self.make_subprocesses(subproc_path, make_args, nb_core, log_path)
                logger.info(
                    f"Compilation for the precision check done in "
                    f"{time.time() - start_time:.1f} s"
                )
        except RuntimeError as error:
            logger.warning("no precision check for this run: %s", error)
            return
        self.precision_check_builds = tuple(checks)

    def compile_amplicol(self) -> None:
        """Build the libraries of the [amplicol] processes that are missing."""
        paths = sorted({
            meta["path"] for meta in self.subprocess_data
            if is_amplicol(meta) and not (
                os.path.isfile(meta["me_path"]) and os.path.isfile(meta["ratio_path"])
            )
        })
        log_path = os.path.join(self.run_path, "compile_amplicol.log")
        for check in sorted({
            os.path.join(os.path.dirname(os.path.normpath(path)), "check-pyamplicol")
            for path in paths
        }):
            # older outputs have no check script
            if os.path.isfile(check):
                self.check_pyamplicol(check)
        # as for the madmatrix libraries (the sub-makes share the jobs)
        nb_core = self.run_card["run"]["cpu_thread_pool_size"]
        if not nb_core or nb_core < 0:
            nb_core = os.cpu_count() or 1
        for path in paths:
            logger.info(f"Compiling the AmpliCol matrix elements in {path}, see {log_path}")
            self.make_subprocesses(path, [], nb_core, log_path)

    # what an --hel_recycling subprocess keeps of its generation, to be
    # rewritten for other parameters (madmatrix/hel_recycling_filter.py)
    HR_RECIPE = "HelRecyclingRecipe.json"

    def update_hel_recycling(self, madmatrix_data: list, nb_core: int) -> None:
        """--hel_recycling: the recycled build of a subprocess is for the good
        helicities and the vanishing amplitudes of the parameters it was made
        at. Measure them again at this run's param_card (the one the launch
        question settled, and each point of a scan), and have a subprocess
        whose filter changed rebuilt for the new one, under that filter's own
        library name: a library this process has loaded already (an earlier
        point of the scan) would otherwise be the one it gets again. A run at
        the parameters the build is for measures nothing; one whose filter
        comes out the same rewrites and rebuilds nothing."""
        pdirs = sorted({
            meta["path"] for meta in madmatrix_data
            if os.path.isfile(os.path.join(meta["path"], self.HR_RECIPE))
        })
        if not pdirs:
            return
        from madmatrix import hel_recycling_filter
        me_paths = hel_recycling_filter.update(
            ".", [self.param_card_path], pdirs, nb_core=nb_core,
            subprocesses_json=os.path.join("SubProcesses", "subprocesses.json"),
            log=logger)
        for meta in self.subprocess_data:
            if meta.get("path") in me_paths:
                meta["me_path"] = me_paths[meta["path"]]

    def hel_recycling_make_args(self) -> list[str]:
        """HRMAXMB=... and HRNOBLAS=... for make (madmatrix.mk), from the hidden
        run-card entries, else from the environment; empty values are the
        build's defaults."""
        run = self.run_card["run"]
        max_mb = run.get("hel_recycling_max_mb", -1)
        max_mb = str(max_mb) if max_mb is not None and max_mb >= 0 \
            else os.environ.get("HRMAXMB", "")
        no_blas = "1" if run.get("hel_recycling_row_color_sum", False) \
            else os.environ.get("HRNOBLAS", "")
        return [f"HRMAXMB={max_mb}", f"HRNOBLAS={no_blas}"]

    @staticmethod
    def hel_recycling_flags_changed(
        proc_path: str, backend: str, fptype: str, hr_flags: str
    ) -> bool:
        """Whether a --hel_recycling subprocess was built for this backend and
        FPTYPE with other recycling settings than hr_flags (see .hrflags in
        madmatrix.mk)."""
        if backend.startswith(("cuda", "hip")) or fptype == "dd":
            return False
        if not os.path.isfile(os.path.join(proc_path, "HelRecycling.inc")):
            return False
        marker = os.path.join(proc_path, f"build.{backend}_{fptype}", ".hrflags")
        try:
            with open(marker) as fsock:
                return fsock.read().strip() != hr_flags
        except OSError:
            return False

    @staticmethod
    def check_pyamplicol(script: str) -> None:
        """Run SubProcesses/check-pyamplicol, which fails if the installed
        pyamplicol is not the one the output was made with."""
        result = subprocess.run([script], capture_output=True, text=True)
        if result.returncode != 0:
            message = (result.stderr.strip() or result.stdout.strip()
                       or f"{script} failed with exit status {result.returncode}")
            raise RuntimeError(message)

    @staticmethod
    def make_subprocesses(
        subproc_path: str, args: list[str], nb_core: int, log_path: str
    ) -> None:
        """Run 'make -j nb_core' in SubProcesses/, appending the full build
        output to log_path (one run per device, so the file is appended to)."""
        command = ["make", f"-j{nb_core}"] + args
        with open(log_path, "a") as log:
            log.write(f"\n$ cd {subproc_path} && {' '.join(command)}\n")
            log.flush()
            returncode = subprocess.call(
                command, cwd=subproc_path, stdout=log, stderr=subprocess.STDOUT
            )
        if returncode != 0:
            raise RuntimeError(
                f"Compilation of the SubProcesses failed with exit status "
                f"{returncode}; see {log_path} for details"
            )

    def build_event_generator(self, phasespaces: list[PhaseSpace]) -> ms.EventGenerator:
        # the full names given to the channels below, over all subprocesses
        # (a PhaseSpace only checks the names within its subprocess)
        check_unique_channel_names(
            (
                f"{subproc.subproc_id}.{channel.name}"
                for subproc, phasespace in zip(self.subprocesses, phasespaces)
                for channel in phasespace.channels
            ),
            "of the process",
        )
        channel_generators = []
        subprocess_channels = [[] for _ in self.subprocesses]
        for position, (subproc, phasespace) in enumerate(zip(self.subprocesses, phasespaces)):
            # the global index, not the position in a selection: the names have
            # to stay unique when the gridpacks of several selections are merged
            i = subproc.subproc_id
            for integrand, channel in zip(
                subproc.build_integrands(phasespace), phasespace.channels
            ):
                if channel.event_generator is None:
                    channel.event_generator = ms.ChannelEventGenerator(
                        contexts=self.contexts,
                        integrand=integrand,
                        event_file=os.path.join(self.temp_path, f"events.{i}.{channel.name}.npy"),
                        weight_file=os.path.join(self.temp_path, f"weights.{i}.{channel.name}.npy"),
                        config=self.event_generator_config,
                        subprocess_index=i,
                        name=f"{i}.{channel.name}",
                        histograms=subproc.histograms
                    )
                subprocess_channels[position].append(len(channel_generators))
                channel_generators.append(channel.event_generator)

        groups = self.weighting_groups(subprocess_channels)
        # the groups of the last generator built, the one a gridpack stores
        self.weighting_groups_json = ms.weighting_groups_to_json(groups)
        event_generator = ms.EventGenerator(
            contexts=self.contexts,
            channels=channel_generators,
            status_file=self.status_file,
            config=self.event_generator_config,
            seed=self.run_seed,
            groups=groups,
        )
        unused_globals = (
            set(self.contexts[0].global_names()) - event_generator.used_globals()
        )
        for context in self.contexts:
            for global_name in unused_globals:
                context.delete_global(global_name)
        return event_generator

    def survey_phasespaces(
        self, phasespaces: list[PhaseSpace | None], survey_pass: int = 0
    ) -> ms.EventGenerator | None:
        ps_filtered = [ps for ps in phasespaces if ps is not None]
        if len(ps_filtered) == 0:
            return None
        event_generator = self.build_event_generator(ps_filtered)
        # the sampling alone, for the madnis.enable = "auto" estimate
        survey_start = time.perf_counter()
        event_generator.survey(survey_pass)
        self.survey_seconds = time.perf_counter() - survey_start
        return event_generator

    def survey(self) -> None:
        # survey_pass distinguishes the survey() calls below: "both" mode can
        # re-survey a channel carried over unchanged from the multichannel pass
        # into the final (simplified) pass, and both passes schedule jobs on the
        # same underlying ChannelEventGenerator. The explicit pass index keeps each
        # pass's job seeds independent of the other passes' job counts, rather than
        # depending on call history.
        phasespace_mode = self.run_card["phasespace"]["mode"]
        if self.is_decay and phasespace_mode != "multichannel":
            # The flat mapping is built from a synthetic two-incoming diagram,
            # which a decay has no counterpart for -- and 'both'/'auto' end up
            # simplifying towards it. Decays have few channels, so the
            # multichannel phase space is the right one regardless.
            logger.info(
                "decay mode: using the multichannel phase space instead of "
                "'%s'", phasespace_mode
            )
            phasespace_mode = "multichannel"
        if phasespace_mode in ["multichannel", "both", "auto"]:
            self.phasespaces = [
                subproc.build_multichannel_phasespace()
                for subproc in self.subprocesses
            ]
            self.event_generator = self.survey_phasespaces(self.phasespaces, 0)
        elif phasespace_mode == "flat":
            self.phasespaces = [
                subproc.build_flat_phasespace()
                for subproc in self.subprocesses
            ]
            self.event_generator = self.survey_phasespaces(self.phasespaces, 0)
        else:
            raise ValueError("Unknown phasespace mode")

        channel_status = self.event_generator.channel_status()
        # inputs of the madnis.enable = "auto" cost estimate (SurveyEstimate)
        survey_samples = sum(status.count for status in channel_status)
        sample_seconds = self.survey_seconds / survey_samples if survey_samples else 0.
        # MadNIS trains on the first device (see train_madnis)
        train_threads = (
            0 if self.device_types[0] in ("cuda", "hip")
            else self.event_generator.cpu_thread_count()
        )
        total_abs = sum(status.mean_abs for status in channel_status)
        n_events = self.run_card["generation"]["events"]
        chan_offset = 0
        madnis_enabled = False
        for subproc, ps in zip(self.subprocesses, self.phasespaces):
            mean = 0.
            variance = 0.
            count_opt = 0
            # sum over channels of mean_abs * (1 + rel_std_dev^2): what the
            # unweighting efficiency of VEGAS alone goes with
            second_moment = 0.
            chan_slice = slice(chan_offset, chan_offset + len(ps.channels))
            for status in channel_status[chan_slice]:
                mean += status.mean_abs
                variance += status.error_abs**2
                count_opt += status.count_opt
                second_moment += status.mean_abs * (1. + status.rel_std_dev**2)
            # A subprocess whose matrix element is identically zero (an FCNC
            # channel with every Wilson coefficient at zero, say) integrates to
            # exactly zero, so there is no relative spread to speak of. Report 0
            # rather than dividing by it: that asks for the smallest networks and
            # leaves MadNIS off, which is what an empty subprocess wants.
            rsd = (variance * count_opt)**0.5 / mean if mean else 0.
            if phasespace_mode == "flat":
                train_channels = len(ps.channels)
            else:
                # "auto" folds the small channels into a flat one once
                # MadNIS is on, as "both" does
                kept = (
                    subproc.kept_channels(
                        ps, [status.mean_abs for status in channel_status[chan_slice]]
                    )
                    if phasespace_mode != "multichannel" else None
                )
                train_channels = len(ps.channels) if kept is None else len(kept) + 1
            survey = SurveyEstimate(
                weight_spread=second_moment / mean if mean else 0.,
                sample_seconds=sample_seconds,
                events=n_events * mean / total_abs if total_abs else 0.,
                train_channels=train_channels,
                train_threads=train_threads,
            )
            subproc.set_madnis_auto_settings(
                rsd,
                min(
                    (channel.phasespace_mapping.random_dim() for channel in ps.channels),
                    default=0,
                ),
                survey,
            )
            chan_offset += len(ps.channels)
            if subproc.madnis_settings["enable"]:
                madnis_enabled = True
        self.log_madnis_auto_decision()
        if not (
            phasespace_mode == "both" or (phasespace_mode == "auto" and madnis_enabled)
        ):
            return

        phasespaces_multi = self.phasespaces
        cross_sections = []
        index = 0
        for phasespace in phasespaces_multi:
            channel_count = len(phasespace.channels)
            # rank the channels by the integral of |w|: a channel whose signed
            # integral cancels (an interference) can still carry most of the
            # variance, and folding it into the flat channel would blow it up
            cross_sections.append([
                status.mean_abs
                for status in channel_status[index:index + channel_count]
            ])
            index += channel_count

        self.phasespaces = [
            subproc.simplify_phasespace(ps_multi, cross_secs)
            for subproc, ps_multi, cross_secs in zip(
                self.subprocesses, phasespaces_multi, cross_sections
            )
        ]
        if any(
            ps_multi is not ps_both
            for ps_multi, ps_both in zip(phasespaces_multi, self.phasespaces)
        ):
            # distinct survey_pass: a channel carried over unchanged from the
            # multichannel pass (pass 0) into this resurvey must not share its
            # seed stream with that earlier pass.
            self.event_generator = self.survey_phasespaces(self.phasespaces, 1)

    def log_madnis_auto_decision(self) -> None:
        """One line on what madnis.enable = "auto" chose, and why."""
        estimates = [
            (subproc, subproc.madnis_estimate)
            for subproc in self.subprocesses
            if getattr(subproc, "madnis_estimate", None) is not None
        ]
        if not estimates:
            return
        trained = [
            (training, saved) for subproc, (training, saved) in estimates
            if subproc.madnis_settings["enable"]
        ]
        skipped = [
            (training, saved) for subproc, (training, saved) in estimates
            if not subproc.madnis_settings["enable"]
        ]
        if trained:
            logger.info(
                "MadNIS (auto): training %d of %d subprocesses, ~%.3g s "
                "estimated, to save ~%.3g s of event generation",
                len(trained), len(estimates),
                sum(t for t, _ in trained), sum(s for _, s in trained),
            )
        if skipped:
            logger.info(
                "MadNIS (auto): not training %d subprocess(es): ~%.3g s of "
                "training would save ~%.3g s of event generation "
                "(set [madnis] enable = true to train anyway)",
                len(skipped), sum(t for t, _ in skipped), sum(s for _, s in skipped),
            )

    def train_madnis(self) -> None:
        madnis_args = self.run_card["madnis"]
        if not any(subproc.madnis_settings["enable"] for subproc in self.subprocesses):
            return

        gen_args = self.run_card["generation"]
        run_args = self.run_card["run"]

        verbosity = resolve_verbosity(run_args["verbosity"])
        madnis_phasespaces = []
        trained_phasespaces = []
        training_args = []
        self.event_generator = None
        for subproc, phasespace in zip(self.subprocesses, self.phasespaces):
            if not subproc.madnis_supported:
                # no flow for a one-dimensional phase space: keep its VEGAS
                # channels, and their event generators, from the survey
                madnis_phasespaces.append(phasespace)
                continue
            for channel in phasespace.channels:
                channel.event_generator = None

            config = ms.MadnisConfig()
            config.learning_rate = subproc.madnis_settings["lr"]
            config.batches = subproc.madnis_settings["train_batches"]
            config.log_interval = madnis_args["log_interval"]
            config.integration_history_length = madnis_args["integration_history_length"]
            config.channel_dropping_interval = madnis_args["channel_dropping_interval"]
            config.channel_dropping_threshold = madnis_args["channel_dropping_threshold"]
            config.cpu_generator_batch_size = gen_args["cpu_batch_size"]
            config.gpu_generator_batch_size = gen_args["gpu_batch_size"]
            config.gpu_generator_batch_granularity = madnis_args["gpu_generator_batch_granularity"]
            config.generator_target_size_factor = madnis_args["generator_target_size_factor"]
            config.batch_size_offset = madnis_args["batch_size_offset"]
            config.batch_size_per_channel = subproc.madnis_settings["batch_size_per_channel"]
            config.uniform_channel_ratio = madnis_args["uniform_channel_ratio"]
            config.lr_schedule = madnis_args["lr_scheduler"]
            config.adam_beta1 = madnis_args["adam_beta1"]
            config.adam_beta2 = madnis_args["adam_beta2"]
            config.adam_eps = madnis_args["adam_eps"]
            config.adam_weight_decay = madnis_args["adam_weight_decay"]
            config.grad_clip_threshold = madnis_args["grad_clip_threshold"]
            config.buffer_capacity = madnis_args["buffer_capacity"]
            config.minimum_buffer_size = madnis_args["minimum_buffer_size"]
            config.buffered_steps_fraction = subproc.madnis_settings["buffered_steps_fraction"]
            config.buffer_skip_batches = madnis_args["buffer_skip_batches"]
            config.buffer_unweighting_quantile = madnis_args["buffer_unweighting_quantile"]
            config.fixed_cwnet_fraction = subproc.madnis_settings["fixed_cwnet_fraction"]
            config.softclip_threshold = madnis_args["softclip_threshold"]
            config.compressed_channel_weight_count = madnis_args["compressed_channel_weight_count"]
            phasespace = subproc.build_madnis(phasespace)
            madnis_phasespaces.append(phasespace)
            trained_phasespaces.append(phasespace)
            # the channel dropping keeps the last channel of every resonance
            channel_resonances = []
            if madnis_args["resonance_guard"]:
                resonance_ids = {}
                channel_resonances = [
                    [resonance_ids.setdefault(key, len(resonance_ids))
                     for key in channel.resonances]
                    for channel in phasespace.channels
                ]
            training_args.append(
                ms.TrainingArgs(
                    config=config,
                    integrands=subproc.build_integrands(
                        phasespace,
                        madnis_training=True,
                        drop_cuts_and_rescale=madnis_args["drop_zero_integrands"]
                    ),
                    cwnet=phasespace.cwnet,
                    channel_resonances=channel_resonances,
                )
            )

        gen_context = self.contexts[0]
        opt_context = ms.Context(
            device=self.devices[0], thread_count=self.pool_sizes[0]
        )
        opt_context.copy_globals_from(gen_context)

        madnis_training = ms.MultiMadnisTraining(
            generator_context=gen_context,
            optimizer_context=opt_context,
            training_args=training_args,
            verbosity=verbosity,
            status_file=self.status_file,
            # Reuses the run's resolved seed (also used by build_event_generator()).
            # Only the single-channel CPU sample-generation path is currently seeded
            # -- buffered training and GPU multi-channel batches are still
            # non-deterministic.
            seed=self.run_seed,
        )
        madnis_training.train()
        for phasespace, active_channels in zip(
            trained_phasespaces, madnis_training.active_channels()
        ):
            phasespace.channels = [
                phasespace.channels[index] for index in active_channels
            ]
        del madnis_training
        del opt_context
        self.phasespaces = madnis_phasespaces
        for context in self.contexts[1:]:
            context.copy_globals_from(self.contexts[0])
        self.event_generator = self.build_event_generator(madnis_phasespaces)
        self.madnis_trained = True

    @property
    def gridpack_run_mode(self) -> str:
        """How this run ends: a gridpack run may skip the events (see the
        [gridpack] run_mode run card option); any other run is a regular one."""
        if not self.run_card["gridpack"]["save_gridpack"]:
            return "regular"
        return self.run_card["gridpack"]["run_mode"]

    def finish_without_events(self) -> None:
        """The end of a gridpack run that writes no events: only what the
        gridpack needs is prepared, then it is stored."""
        if self.gridpack_run_mode == "minimal":
            # a trained MadNIS needs nothing more, a VEGAS grid has to converge
            if not self.madnis_trained:
                self.event_generator.optimize()
        else:
            self.event_generator.fix_max_weights()
        self.build_systematics()
        self.save_gridpack()

    def generate_events(self, output_format=None) -> None:
        """Generate the events and write them in output_format, by default the
        run_card's. run_single() passes "lhe_npy" when MadtRex reweights an
        "lhe" run: the LHE file is then made from the reweighted npy events
        (see lhe_via_binary())."""
        if self.gridpack_run_mode != "regular":
            self.finish_without_events()
            return
        pretty = self.event_generator_config.verbosity == ms.Verbosity.pretty
        with GenerationControl(self.event_generator, self.run_path, pretty) as control:
            control.armed = True
            self.event_generator.generate()
            control.armed = False
            self.write_events(output_format)
        precision_check.run(self)

    def write_events(self, output_format) -> None:
        """Combine the generated events into the output_format file, then write
        the histograms and plots and store the gridpack."""
        density = self.lepton_density
        has_beamstrahlung = density is not None and density.has_beamstrahlung
        if output_format is None:
            output_format = self.run_card["output"]["output_format"]
            if has_beamstrahlung and output_format != "lhe":
                # The beamstrahlung split is sampled onto the written LHE
                # events (see below); the npy formats and their later
                # conversion have nowhere to keep it, and a shower without it
                # treats beamstrahlung as ISR off a full-energy beam.
                logger.warning(
                    "the %s density folds beamstrahlung into the luminosity: "
                    "writing the events as lhe rather than %s, so that each "
                    "event carries its <beamstrahlung> fractions",
                    self._lepton_density_name, output_format)
                output_format = "lhe"
        elif has_beamstrahlung and output_format != "lhe":
            logger.warning(
                "events written as %s carry no <beamstrahlung> fractions; "
                "they cannot be showered with the beamstrahlung Pythia8 main",
                output_format)
        systematics = self.build_systematics()
        histograms = self.build_event_histograms()
        if output_format == "compact_npy":
            self.lhe_completer = None
            self.events_path = os.path.join(self.run_path, "events.npy")
            self.event_generator.combine_to_compact_npy(
                self.events_path, systematics, histograms
            )
            self.write_lhe_header(systematics)
            self.save_lhe_completer()
        elif output_format == "lhe_npy":
            self.lhe_completer = self.build_lhe_completer()
            self.events_path = os.path.join(self.run_path, "events.npy")
            self.event_generator.combine_to_lhe_npy(
                self.events_path, self.lhe_completer,
                systematics, histograms
            )
            self.write_lhe_header(systematics)
        elif output_format == "lhe":
            self.lhe_completer = self.build_lhe_completer()
            # Ship the LHE compressed. These files are large and very
            # compressible, madevent has always stored its events gzipped, and
            # every consumer here already accepts either form (see
            # _find_event_file). A GPU gzips while the events are written;
            # otherwise misc.gzip replaces events.lhe with events.lhe.gz using
            # pigz, which beats in-process gzip at any file size. Beamstrahlung
            # annotation rewrites the file, so write it plain.
            gzip_device = None if has_beamstrahlung else self.lhe_gzip_device()
            lhe_path = os.path.join(
                self.run_path, "events.lhe.gz" if gzip_device else "events.lhe"
            )
            self.event_generator.combine_to_lhe(
                lhe_path, self.lhe_completer,
                self.build_lhe_meta(), systematics, histograms, gzip_device,
                self.run_card["output"]["lhe_gzip_algorithm"]
            )
            # A dressed-lepton density folds beamstrahlung into the PDF, so
            # the initial-state momenta carry x = x_BS * x_ISR and a shower
            # cannot separate the two on its own. Sampling the split here --
            # once per written event, after unweighting -- is enough: it does
            # not enter the weight.
            if has_beamstrahlung:
                count = density.annotate_lhe(
                    lhe_path,
                    seed=self.run_seed,
                    fact_scale=self.fixed_fact_scale)
                logger.info(
                    "wrote <beamstrahlung> into %d events; they need the "
                    "dedicated Pythia8 main to be showered correctly", count)
            if gzip_device is None:
                misc.gzip(lhe_path, forceexternal=True)
            self.events_path = _find_event_file(self.run_path)
        else:
            raise ValueError("Unknown output format")
        self.write_hwu(histograms)
        self.make_plots(histograms)
        if systematics is not None:
            self.write_systematics_sidecar()
            self.log_systematics_summary()
        self.save_gridpack()

    def lhe_gzip_device(self):
        """The device that gzips the LHE output, None to gzip it on the CPU."""
        if self.run_card["output"]["lhe_compression"] != "auto":
            return None
        return next((device for device in self.devices if device.supports_gzip()), None)

    def save_lhe_completer(self) -> None:
        """Keep the LHE completer next to compact_npy events, so npy_to_lhe
        can complete them into an LHE file later (a shower or MadSpin requested
        after the run). Never fatal to the run."""
        try:
            self.build_lhe_completer().save(
                os.path.join(self.run_path, npy_to_lhe.COMPLETER_FILE))
        except Exception as err:
            logger.warning("could not save the LHE completer; these events "
                           "cannot be converted to LHE later: %s", err)

    hwu_file_name = "MADatLO.HwU"
    plot_dir_name = "plots"

    def make_plots(self, histograms) -> None:
        """Draw the event-sample histograms into Events/<run>/plots, with the
        scale and PDF bands info.json carries, and say where they landed.

        This does not go through the HwU file: the bands are already computed
        per bin by madspace, so drawing them directly is both fewer steps and
        more than histograms.py can do without the LHAPDF python module.
        """
        if histograms is None or not self.run_card['histograms.make_plots']:
            return
        out_dir = os.path.join(self.run_path, self.plot_dir_name)
        try:
            data = json.loads(histograms.to_json(self.systematics))
            written = plots.render(data, out_dir)
        except plots.BackendMissing as error:
            logger.info("matplotlib is not available (%s): no plots. The "
                        "distributions are in %s",
                        error, os.path.join(self.run_path, "info.json"))
            return
        except Exception as error:
            logger.warning("could not draw the histograms: %s", error)
            return
        if not written:
            return
        logger.info("%d plot(s) stored in %s", len(written), out_dir)

    def write_hwu(self, histograms) -> None:
        """Write the event-sample histograms next to the events in the HwU
        format (MADatLO.HwU), the one an aMC@NLO run writes as MADatNLO.HwU
        and madgraph/various/histograms.py reads: an mg7 distribution can then
        be overlaid on an NLO one without converting anything in between. The
        numbers are the ones info.json carries, bands included, so this is off
        by default -- it is a second copy in another format, for the runs that
        are going to be plotted."""
        if histograms is None or not self.run_card['histograms.write_hwu']:
            return
        try:
            data = json.loads(histograms.to_json(self.systematics))
            summary = (json.loads(self.systematics.summary())
                       if self.systematics is not None else None)
            text = hwu_output.to_hwu(data, summary)
        except Exception as error:
            logger.warning("could not write the HwU histograms: %s", error)
            return
        if not text:
            return
        with open(os.path.join(self.run_path, self.hwu_file_name), "w") as f:
            f.write(text)

    def write_systematics_sidecar(self) -> None:
        """Describe the variation weights next to the event file
        (events.weights.json): ids, scale factors, PDF set/member and the
        <initrwgt> text, so npy consumers get the same metadata as the LHE
        header, plus the per-variation cross sections."""
        if self.systematics is None:
            return
        data = json.loads(self.systematics.summary())
        data["initrwgt"] = self.systematics.initrwgt()
        data["columns"] = ["rwgt_%d" % i for i in self.systematics.weight_ids]
        with open(os.path.join(self.run_path, "events.weights.json"), "w") as f:
            json.dump(data, f, indent=1)

    @staticmethod
    def _histogram_mean(hist_min, hist_max, bin_values):
        """Cross-section-weighted mean of a histogrammed observable over its
        range. ``bin_values`` carries the underflow and overflow bins first and
        last, as both madspace histogram kinds do; they have no position and
        are left out."""
        values = list(bin_values)[1:-1]
        total = sum(values)
        if not values or total == 0:
            return None
        width = (hist_max - hist_min) / len(values)
        return sum(v * (hist_min + (i + 0.5) * width)
                   for i, v in enumerate(values)) / total

    def _histogram_means(self) -> dict:
        """name -> mean of every [histograms] entry, from the post-processing
        histograms (the final event sample) when they were filled, otherwise
        from the weighted integration histograms."""
        if self.event_histograms is not None:
            data = json.loads(self.event_histograms.to_json(self.systematics))
            hists = [(h["name"], h["min"], h["max"], h["bin_values"])
                     for h in data]
        else:
            hists = [(h.name, h.min, h.max, h.bin_values)
                     for h in self.event_generator.histograms()]
        means = {}
        for name, hist_min, hist_max, values in hists:
            mean = self._histogram_mean(hist_min, hist_max, values)
            if mean is not None:
                means[name] = mean
        return means

    def get_result(self) -> dict:
        """Return the run result: cross-section (pb) with MC error, the number
        of (unweighted) events, and the mean of every observable declared in the
        [histograms] section. Used to build the scan summary."""
        status = self.event_generator.status()
        result = {'cross(pb)': status.mean, 'error(pb)': status.error,
                  'nb_event': status.count_unweighted}
        try:
            if self.systematics is not None and self.systematics.weight_count:
                summary = json.loads(self.systematics.summary())
                scale = systematics_summary.scale_percentages(summary)
                if scale is not None:
                    result['scale_up(%)'], result['scale_down(%)'] = scale
                pdf = systematics_summary.pdf_percentages(summary)
                if pdf:
                    # one column pair; the nominal set's entry comes first
                    _entry, up, down = pdf[0]
                    result['pdf_up(%)'], result['pdf_down(%)'] = up, down
        except Exception as err:
            logger.warning("could not extract the systematics summary: %s", err)
        try:
            for name, mean in self._histogram_means().items():
                result['<%s>' % name] = mean
        except Exception as err:
            logger.warning("could not extract observable means: %s", err)
        return result

    @property
    def lepton_density(self):
        """The dressed-lepton density, or None.

        Which components carry beamstrahlung differs between the electron and
        the positron, so the beam PDGs decide which parameters go with which
        beam; taking them from the process rather than assuming an order is
        what keeps an e+ e- process from being handed the e- e+ tables.
        """
        if not self._lepton_density_name:
            return None
        if self._lepton_density is None:
            source_dir = os.path.abspath("Source")
            beam_pdgs, _energies = self._beam_info()
            self._lepton_density = lepton_density_module.LeptonDensity(
                self._lepton_density_name,
                source_dir,
                str(_MG_ROOT),
                ms,
                self.contexts[0],
                self.e_cm,
                beam_pdgs=tuple(beam_pdgs),
                cache_dir=os.path.join(source_dir, "PDF", "lep_densities",
                                       self._lepton_density_name),
            )
            logger.info(
                "using the %s dressed-lepton density for beams %s%s",
                self._lepton_density_name, tuple(beam_pdgs),
                " (with beamstrahlung)"
                if self._lepton_density.has_beamstrahlung else "")
            if self._lepton_density.has_beamstrahlung:
                error = py8_bstrahl.beamstrahlung_setup_error(
                    self._lepton_density_name,
                    self.beam_energies[0], self.beam_energies[1],
                    self.run_card["scale"]["dynamical_scale_choice"] == "mlm")
                if error:
                    raise ValueError(error)
        return self._lepton_density

    def _massive_beams(self) -> None:
        """e_cm and beam_rapidity of the process for monochromatic beams of
        massive incoming particles, see init_beam. With different incoming
        masses in different subprocesses (madevent: one stot per P directory)
        each subprocess has its own, see beam_kinematics, and the process
        keeps s = 4 E1 E2 for what is not per subprocess (logs, helicity
        choice)."""
        masses = {tuple(abs(self.get_mass(pid))
                        for pid in clean_pids(meta["incoming"]))
                  for meta in self.subprocess_data}
        vector_beams = [meta for meta in self.subprocess_data
                        if any(abs(pid) in (23, 24)
                               for pid in clean_pids(meta["incoming"]))]
        if vector_beams:
            # a legitimate setup, but rarely the one meant
            logger.warning(
                "%s > %s runs with monochromatic W/Z beams of %g and %g GeV: "
                "for W/Z from lepton beams (madevent's pdlabel = eva) set "
                "beam.eva = true", vector_beams[0]["incoming"],
                vector_beams[0]["outgoing"], *self.beam_energies)
        for pair in masses:
            # raises for beam energies below the masses
            self.beam_kinematics(pair)
        if len(masses) == 1:
            pair = masses.pop()
            if any(pair):
                self.e_cm, self.beam_rapidity = self.beam_kinematics(pair)
                logger.info("massive beams (%g, %g GeV): sqrt(s) = %.10g GeV",
                            *pair, self.e_cm)
        elif any(any(pair) for pair in masses):
            logger.info("massive beams: sqrt(s) %s GeV for the incoming "
                        "masses %s of the subprocesses",
                        ", ".join("%.10g" % self.beam_kinematics(pair)[0]
                                  for pair in sorted(masses)),
                        ", ".join("(%g, %g)" % pair for pair in sorted(masses)))

    def beam_kinematics(self, incoming_masses) -> tuple[float, float]:
        """(e_cm, beam_rapidity) of a subprocess with these incoming masses.

        Those of the process, except for monochromatic beams of massive
        particles: s = m1^2 + m2^2 + 2 (E1 E2 + p1 p2) and the rapidity of the
        massive beam momenta, as madevent's stot (genps.f, lpp = 0)."""
        if not self.massive_beams or len(incoming_masses) != 2:
            return self.e_cm, self.beam_rapidity
        m1, m2 = (abs(float(m)) for m in incoming_masses)
        e1, e2 = self.beam_energies
        if m1 == 0. and m2 == 0.:
            return 2.0 * math.sqrt(e1 * e2), 0.5 * math.log(e1 / e2)
        if e1 < m1 or e2 < m2:
            raise ValueError(
                "beam energies %g, %g GeV below the masses %g, %g GeV of the "
                "incoming particles" % (e1, e2, m1, m2))
        p1 = math.sqrt(e1 * e1 - m1 * m1)
        p2 = math.sqrt(e2 * e2 - m2 * m2)
        e_tot, p_tot = e1 + e2, p1 - p2
        e_cm = math.sqrt(m1 * m1 + m2 * m2 + 2. * (e1 * e2 + p1 * p2))
        return e_cm, 0.5 * math.log((e_tot + p_tot) / (e_tot - p_tot))

    def eva_flux(self, api=None):
        """The ms.EvaFlux of an EVA run (beam.eva), None otherwise. Its
        electroweak inputs are those of the matrix element: M_W, M_Z and e^2,
        read from the loaded library ``api`` (umami_get_parameter) when it has
        them, else from the param card; e^2 as madevent's gal(1)^2 (4 pi /
        aEWM1, or the G_mu value without aEWM1)."""
        if not self.eva:
            return None
        if self._eva_flux is None:
            beam = self.run_card["beam"]
            mw, mz, e2 = self._eva_ew_inputs(api)
            self._eva_flux = ms.EvaFlux(
                [int(beam["lepton1"]), int(beam["lepton2"])],
                [float(e) for e in self.beam_energies],
                mw, mz, e2,
                # madevent's setrun.f: fLpol = 0.5 - polbeam / 200
                [0.5 - float(beam["polarization%d" % i]) / 200. for i in (1, 2)],
                int(beam["eva_order"]),
                beam["eva_evolution"] == "pt",
                bool(beam["eva_xcut"]),
            )
            logger.info("EVA couplings from M_W = %.6g GeV, M_Z = %.6g GeV, "
                        "1/alpha = %.6g", mw, mz, 4 * math.pi / e2)
        return self._eva_flux

    def _eva_ew_inputs(self, api):
        """(M_W, M_Z, e^2) of the model, see eva_flux."""
        def from_api(*names):
            if api is None or not api.supports_get_parameter():
                return None
            for name in names:
                try:
                    return float(api.get_parameter(name)[0])
                except RuntimeError as error:
                    # a model without this parameter name: try the next one;
                    # any other error of the library is a real one
                    if "unknown or non-settable parameter" not in str(error):
                        raise
            return None

        def from_card(block, pid):
            try:
                return float(self.param_card.get_value(block, pid))
            except KeyError:
                # no such block or entry in the param card
                return None

        mw = from_api("mdl_MW", "MW") or from_card("mass", 24)
        mz = from_api("mdl_MZ", "MZ") or from_card("mass", 23)
        if not mw or not mz:
            raise RuntimeError("EVA needs M_W and M_Z, found neither in the "
                               "matrix-element library nor in the param card")
        aewm1 = from_api("mdl_aEWM1", "aEWM1") or from_card("sminputs", 1)
        gf = from_api("mdl_Gf", "Gf")
        if aewm1:
            e2 = 4 * math.pi / aewm1
        elif gf:
            # madevent's gal(1) in the G_mu scheme
            e2 = 4 * math.sqrt(2.) * mw ** 2 * (1 - mw ** 2 / mz ** 2) * gf
        else:
            ee = from_api("mdl_ee", "ee")
            if not ee:
                raise RuntimeError("EVA needs alpha_EW: found neither aEWM1, "
                                   "Gf nor ee")
            e2 = ee ** 2
        return mw, mz, e2

    def upc_luminosity(self):
        """The gamma-UPC luminosity (upc_luminosity.UPCLuminosity) of the run,
        or None without beam.upc_flux: one table, down to the lowest
        s_hat / s_NN any subprocess reaches, since each costs minutes for ions.

        gamma-UPC beams only give photons (madevent gives any other parton no
        flux), so a subprocess with another incoming parton is refused."""
        if not self.upc_flux:
            return None
        if self._upc_luminosity is None:
            for subproc in self.subprocesses:
                others = subproc.non_photon_incoming()
                if others:
                    raise ValueError(
                        "beam.upc_flux = %s: subprocess %s > %s has incoming %s, "
                        "but gamma-UPC beams only give photons; generate the "
                        "photon-photon processes alone (e.g. a a > ...)"
                        % (self.upc_flux, subproc.meta["incoming"],
                           subproc.meta["outgoing"], others))
            tau_min = min(subproc.upc_tau_min() for subproc in self.subprocesses)
            gamma_dir = os.path.abspath(os.path.join("Source", "PDF", "gammaUPC"))
            if not os.path.isdir(gamma_dir):
                raise RuntimeError(
                    "beam.upc_flux needs the gamma-UPC sources in %s, which an "
                    "output ships for photon-photon processes only" % gamma_dir)
            mg5_options = options.load_mg5_options(with_cluster=True)
            self._upc_luminosity = upc_luminosity_module.UPCLuminosity(
                ms, self.contexts, gamma_dir, self.upc_flux, self.upc_ions,
                self.beam_energies, upc_luminosity_module.table_xmin(tau_min),
                mg5_options.get("fortran_compiler"))
        return self._upc_luminosity

    @property
    def fixed_fact_scale(self):
        """The factorisation scale as a number, or None if it is dynamical.

        The beamstrahlung split has to be sampled at the scale the density
        was evaluated at, which is `fact_scale1` -- the same one Integrand
        hands to the luminosity. With a dynamical scale annotate_lhe reads it
        back per event from SCALUP, which mg7 writes as mu_F.
        """
        if not self.run_card["scale.fixed_fact_scale"]:
            return None
        return float(self.run_card["scale.fact_scale1"])

    def _beam_info(self):
        """Return (beam_pdg_ids, beam_energies) for the LHE <init> block.

        `incoming` holds the *partonic* initial state (e.g. gluons), not the
        beam particle, so hadronic beams are protons (2212); leptonic beams are
        the incoming leptons themselves."""
        if self.is_decay:
            # No beams. LHE has no way to say that, so report the decaying
            # particle at rest as a single "beam"; the second slot is empty.
            data = self.subprocess_data[0]
            pdg = clean_pids(data["incoming"])[0]
            return [pdg, 0], [float(self.e_cm), 0.0]
        if self.upc_flux:
            # the protons or ions emitting the photons, at their full energy
            return ([upc_luminosity_module.lhe_beam_id(ion) for ion in self.upc_ions],
                    list(self.beam_energies))
        if not self.leptonic:
            # hadronic collider: proton beams (p-pbar is not distinguished)
            return [2212, 2212], list(self.beam_energies)
        if getattr(self, "eva", False):
            # the leptons radiating the vector bosons
            beam = self.run_card["beam"]
            return ([int(beam["lepton1"]), int(beam["lepton2"])],
                    list(self.beam_energies))
        data = self.subprocess_data[0]
        incoming = data["incoming"]
        flavor0 = event_flavors(data, self)[0]["options"][0]
        init_pdgs = flavor0[:len(incoming)]
        merged = data.get(
            "merged_incoming",
            [abs(code) in (81, 82, 83) for code in incoming])
        beam_pdgs = [pdg if is_merged else code
                     for code, pdg, is_merged in zip(
                         incoming, init_pdgs, merged)]
        return beam_pdgs, list(self.beam_energies)

    def _lhapdf_id(self, beam=1):
        """Central LHAPDF id of the PDF set of `beam` (read from its .info
        SetIndex), or -1 for a leptonic beam (no PDF)."""
        if self.leptonic or not self.pdf_dir:
            return -1
        pdf_set = self.pdf_set if beam == 1 else self.pdf_set2
        pdf_dir = self.pdf_dir if beam == 1 else self.pdf_dir2
        info = os.path.join(pdf_dir, pdf_set, "%s.info" % pdf_set)
        try:
            for line in open(info):
                if line.strip().startswith("SetIndex:"):
                    return int(line.split(":", 1)[1].strip())
        except Exception as err:
            logger.warning("could not read LHAPDF id from %s: %s", info, err)
        return -1

    def build_lhe_meta(self, systematics=None):
        """Build the LHE header/<init> metadata: the param_card (<slha>) and the
        run_card.toml (<MG7RunCard>) headers plus the beam/PDF/cross-section info
        needed by downstream tools (systematics, MadSpin, ...).

        `combine_to_lhe` injects the <initrwgt> header itself, so callers that
        go through it should leave `systematics` unset; pass it only when
        building meta for a writer that bypasses that injection (e.g.
        write_lhe_header)."""
        beam_pdgs, energies = self._beam_info()
        pdf_group = -1 if self.leptonic else 0
        status = self.event_generator.status()
        xsec, err = status.mean, status.error
        weight_mode, max_weight = lhe_weight_info(status)
        with open(self.param_card_path) as f:
            param_text = f.read()
        with open(os.path.join("Cards", "run_card.toml")) as f:
            run_text = f.read()
        headers = []
        # generation commands (model + process): read by MadSpin/reweight/...
        proc_card = os.path.join("Cards", "proc_card_mg5.dat")
        if os.path.exists(proc_card):
            with open(proc_card) as f:
                headers.append(ms.LHEHeader(name="MG5ProcCard", content=f.read()))
        headers.append(ms.LHEHeader(name="slha", content=param_text))
        headers.append(ms.LHEHeader(name="MG7RunCard", content=run_text))
        # The resolved seed (even when the run_card requested a random one via
        # seed = -1), so the run can be reproduced from the LHE file alone.
        headers.append(ms.LHEHeader(name="MG7Seed", content=str(self.run_seed)))
        if systematics is not None and systematics.weight_ids:
            headers.append(ms.LHEHeader(
                name="initrwgt", content=systematics.initrwgt(), escape_content=False
            ))
        return ms.LHEMeta(
            beam1_pdg_id=beam_pdgs[0], beam2_pdg_id=beam_pdgs[1],
            beam1_energy=energies[0], beam2_energy=energies[1],
            beam1_pdf_authors=pdf_group, beam2_pdf_authors=pdf_group,
            beam1_pdf_id=self._lhapdf_id(1), beam2_pdf_id=self._lhapdf_id(2),
            weight_mode=weight_mode,
            # positional: the pybind arg name for max_weight is non-kwarg-safe
            processes=[ms.LHEProcess(xsec, err, max_weight, 1)],
            headers=headers,
        )

    def write_lhe_header(self, systematics) -> None:
        """Write header.lhe next to events.npy: the <header>/<init> blocks
        (run card, param card, beam/PDF, cross section) that the npy formats
        otherwise drop, with no events."""
        header_path = os.path.join(self.run_path, "header.lhe")
        writer = ms.LHEFileWriter(header_path, self.build_lhe_meta(systematics))
        del writer  # closes the file (writes the closing tag)

    def build_lhe_completer(self):
        # always over every subprocess, also when only some are integrated
        selected = (
            {} if self.merged_subprocess_data is not None
            else {subproc.subproc_id: subproc for subproc in self.subprocesses}
        )
        all_mcdata = [
            None if is_amplicol(meta)
            else selected[index].build_multi_channel_data() if index in selected
            else build_multi_channel_data(meta, self)
            for index, meta in enumerate(self.subprocess_data)
        ]
        subproc_args = [
            amplicol_subproc_args(meta, self) if mcdata is None else ms.SubprocArgs(
                topologies = [topo[0] for topo in mcdata.topologies],
                permutations = mcdata.permutations,
                diagram_indices = mcdata.diagram_indices,
                diagram_color_indices = mcdata.diagram_color_indices,
                diagram_propagator_pdgs = mcdata.diagram_propagator_pdgs,
                color_flows = meta["color_flows"],
                pdg_color_types = {
                    int(key): value
                    for key, value in meta["pdg_color_types"].items()
                },
                helicities = lhe_helicities(meta, self.run_card),
                pdg_ids = [flavor["options"] for flavor in meta["flavors"]],
            )
            for mcdata, meta in zip(all_mcdata, self.subprocess_data)
        ]
        return ms.LHECompleter(
            subproc_args=subproc_args,
            bw_cutoff=self.run_card['cuts.bw_cutoff']
        )

    @staticmethod
    def gridpack_custom_paths(custom_function_paths: list) -> list:
        """[kind, path, parameters] of the custom functions as the gridpack
        refers to them: by a path relative to the gridpack."""
        paths = []
        for kind, path, parameters in custom_function_paths:
            rel_path = os.path.normpath(path)
            if os.path.isabs(rel_path) or rel_path.startswith(".."):
                rel_path = os.path.join("custom_functions", kind, os.path.basename(path))
            paths.append([kind, rel_path, parameters])
        return paths

    def save_gridpack(self) -> None:
        if not self.run_card["gridpack"]["save_gridpack"]:
            return
        gridpack_path = os.path.join(self.run_path, "gridpack")
        os.mkdir(gridpack_path)
        self.write_gridpack_data(gridpack_path)
        if self.gridpack_data_only:
            return
        self.write_gridpack_shell(
            gridpack_path, self.run_card, self.backends, self.custom_function_paths,
            self.subprocess_data, self.gridpack_run_mode)
        self.add_gridpack_madspin(gridpack_path)
        self.compress_gridpack(gridpack_path, self.run_card)

    def add_gridpack_madspin(self, gridpack_path: str) -> None:
        """Prepare MadSpin in the gridpack when [gridpack] include_madspin
        asks for it (see gridpack_madspin): from the events of this run when
        it wrote LHE events, else from a sample the gridpack generates."""
        if not gridpack_madspin.madspin_wanted(self.run_card, self.madspin_switch):
            return
        events = None
        if self.gridpack_run_mode == "regular":
            events = getattr(self, "events_path", None)
        gridpack_madspin.add_madspin(
            gridpack_path, self.run_seed, events, str(_INSTALL_DIR),
            self.run_card["run"]["cpu_thread_pool_size"])

    def write_gridpack_data(self, gridpack_path: str) -> None:
        """The data/ of a gridpack: what the integration of the selected
        subprocesses produced (the trained state and the channels) and the
        description of the process. The gridpacks of runs over different
        subprocess selections can be merged from these alone, see
        merge_gridpacks.py."""
        data_path = os.path.join(gridpack_path, "data")
        os.mkdir(data_path)
        self.contexts[0].save_globals(os.path.join(data_path, "globals.tar"))

        include_estimates = self.gridpack_run_mode == "fix_max_weight"
        # one json object per channel, joined by hand so that the channel
        # json is not parsed and dumped again
        channel_entries = [
            f"{json.dumps(channel.status().name)}:{channel.to_json(include_estimates)}"
            for channel in self.event_generator.channels()
        ]
        with open(os.path.join(data_path, "channels.json"), "w") as f:
            f.write("{" + ",".join(channel_entries) + "}")
        with open(os.path.join(data_path, "groups.json"), "w") as f:
            f.write(self.weighting_groups_json)

        # every matrix element in loading order, and the positions of the ones
        # this run loaded; a selection of subprocesses leaves the others to
        # the runs that integrate them, so they are listed as they would load
        matrix_elements = list(self.loaded_matrix_elements)
        if self.run_card["phasespace"]["subprocess_selection"]:
            layout = self.me_layout()[0]
            matrix_elements += [None] * (len(layout) - len(matrix_elements))
            matrix_elements = [
                entry if entry is not None else full
                for full, entry in zip(layout, matrix_elements)
            ]
        matrix_element_indices = [
            i for i, entry in enumerate(self.loaded_matrix_elements) if entry is not None]

        data = {
            "matrix_elements": matrix_elements,
            "matrix_element_indices": matrix_element_indices,
            # loaded before the matrix elements, as in the run
            "custom_functions": self.gridpack_custom_paths(self.custom_function_paths),
            "me_parameters": me_parameters(self.run_card),
            "source_hash": ms.SOURCE_HASH,
            # where the MLM shower of the non-jet particles starts (set in init_beam)
            "mlm_shower_start": {
                "hardest_scale": self.event_generator_config.mlm_hardest_shower_scale,
                "collider_energy": self.event_generator_config.mlm_collider_energy,
                "max_jet_flavor": self.event_generator_config.mlm_max_jet_flavor,
            },
        }
        with open(os.path.join(data_path, "data.json"), "w") as f:
            json.dump(data, f)

        if self.lhe_completer is None:
            self.lhe_completer = self.build_lhe_completer()
        self.lhe_completer.save(os.path.join(data_path, "lhe.json"))
        self.save_gridpack_lhe_meta(os.path.join(data_path, "lhe_meta.json"))
        if self.systematics_data is not None:
            systematics_data = dict(self.systematics_data)
            # A decay takes alpha_s from a constant grid written into the run
            # directory rather than from an LHAPDF set, so the gridpack cannot
            # look that file up: ship it and point at the shipped copy.
            if self.fixed_alphas_info and \
                    systematics_data["nominal_info_file"] == self.fixed_alphas_info:
                name = os.path.basename(self.fixed_alphas_info)
                shutil.copy(self.fixed_alphas_info, os.path.join(data_path, name))
                systematics_data["nominal_info_file"] = os.path.join("data", name)
            with open(os.path.join(data_path, "systematics.json"), "w") as f:
                json.dump(systematics_data, f)

    @staticmethod
    def write_gridpack_shell(
        gridpack_path: str, run_card, backends: list, custom_function_paths: list,
        subprocess_data: list, gridpack_run_mode: str,
    ) -> None:
        """Everything of a gridpack but data/: the libraries or sources, the
        python packages, the cards and the executables. ``backends`` are the
        resolved backends of the devices in the run card, which the gridpack
        will run on."""
        os.mkdir(os.path.join(gridpack_path, "Events"))
        lib_path = os.path.join(gridpack_path, "lib")
        if run_card["gridpack"]["include_source"]:
            os.mkdir(lib_path)
            shutil.copytree("src", os.path.join(gridpack_path, "src"))
            shutil.copytree("SubProcesses", os.path.join(gridpack_path, "SubProcesses"))
            shutil.copytree("backend", os.path.join(gridpack_path, "backend"))
        else:
            shutil.copytree("lib", lib_path)
        # the gridpack refers to its own copies, by paths relative to it
        gridpack_custom_paths = MadgraphProcess.gridpack_custom_paths(custom_function_paths)
        for (_, path, _), (_, rel_path, _) in zip(
                custom_function_paths, gridpack_custom_paths):
            target = os.path.join(gridpack_path, rel_path)
            if not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copy(path, target)

        if run_card["gridpack"]["include_madspace_source"]:
            shutil.copytree(
                _MADSPACE_DIR,
                os.path.join(gridpack_path, "madspace"),
                ignore=shutil.ignore_patterns("build", "install"),
            )

        if run_card["gridpack"]["include_madspace"]:
            shutil.copytree(
                _INSTALL_DIR / "madspace",
                os.path.join(gridpack_path, "madspace", "install", "madspace"),
                ignore=shutil.ignore_patterns("include"),
            )

        # MadtRex (event reweighting) is optional and installed separately on
        # top of madspace (madtrex/install.py), so a missing install is
        # skipped rather than an error.
        if run_card["gridpack"]["include_madtrex_source"]:
            shutil.copytree(
                _MADTREX_DIR,
                os.path.join(gridpack_path, "madtrex"),
                ignore=shutil.ignore_patterns("build", "install", "__pycache__"),
            )

        # madspace/madtrex sources build with their pyproject.toml, which takes
        # the version from the MadGraph VERSION file one level above them
        if (run_card["gridpack"]["include_madspace_source"]
                or run_card["gridpack"]["include_madtrex_source"]):
            shutil.copy(_MG_ROOT / "VERSION", os.path.join(gridpack_path, "VERSION"))

        include_madtrex = (
            run_card["gridpack"]["include_madtrex"]
            and (_MADTREX_INSTALL_DIR / "madtrex").is_dir()
        )
        if include_madtrex:
            # only the runtime pieces: madtrex itself, the bundled Rex fork
            # (pyrex, plus librex/libtearex in lib/), not the build tools
            # install.py also put there
            for name in ("madtrex", "pyrex", "lib"):
                if (_MADTREX_INSTALL_DIR / name).is_dir():
                    shutil.copytree(
                        _MADTREX_INSTALL_DIR / name,
                        os.path.join(gridpack_path, "madtrex", "install", name),
                        ignore=shutil.ignore_patterns("__pycache__"),
                    )
        elif run_card["gridpack"]["include_madtrex"]:
            logger.info(
                "madtrex is not installed (python madtrex/install.py), so it is "
                "not included in the gridpack%s",
                "; bin/reweight builds it from the included sources on first use"
                if run_card["gridpack"]["include_madtrex_source"] else "")
        # bin/reweight (below) with an installed madtrex, or with its sources,
        # which bin/reweight builds when the gridpack has no (usable) install
        with_reweight = include_madtrex or run_card["gridpack"]["include_madtrex_source"]
        if with_reweight:
            # the standalone reweighting driver finds the matrix elements
            # through subprocesses.json, which the gridpack otherwise only has
            # with include_source
            gridpack_subprocesses_json = os.path.join(
                gridpack_path, "SubProcesses", "subprocesses.json")
            if not os.path.exists(gridpack_subprocesses_json):
                os.makedirs(os.path.dirname(gridpack_subprocesses_json), exist_ok=True)
                shutil.copy(os.path.join("SubProcesses", "subprocesses.json"),
                            gridpack_subprocesses_json)

        # the AmpliCol artifacts are read at run time; the ratio library finds
        # them next to its own, otherwise empty, reweight directory
        for artifact_dir in sorted({
            os.path.dirname(meta["artifact"])
            for meta in subprocess_data if is_amplicol(meta)
        }):
            for name in amplicol_generation.ARTIFACTS:
                if not os.path.isdir(os.path.join(artifact_dir, name)):
                    continue  # lc_all_flows is missing in outputs made before it
                shutil.copytree(
                    os.path.join(artifact_dir, name),
                    os.path.join(gridpack_path, artifact_dir, name),
                )
            os.makedirs(os.path.join(gridpack_path, artifact_dir, "reweight"))
            # the tables of the flavour switch, read at launch
            for switch in glob.glob(
                os.path.join(artifact_dir, "reweight", "flavor_switch_*.json")
            ):
                shutil.copy(switch, os.path.join(gridpack_path, artifact_dir, "reweight"))

        cards_path = os.path.join(gridpack_path, "Cards")
        os.mkdir(cards_path)
        shutil.copy(os.path.join("Cards", "param_card.dat"), cards_path)
        # Full run card with a header noting it is read-only in gridpack context.
        import io as _io
        _buf = _io.StringIO()
        run_card.write(_buf)
        _header = (
            "# This is the run card used to generate this gridpack.\n"
            "# Modifying this file will have no effect on gridpack execution.\n"
            "# To change event-generation settings, edit grid_run_card.toml.\n\n"
        )
        with open(os.path.join(cards_path, "run_card.toml"), 'w') as _f:
            _f.write(_header + _buf.getvalue())
        # Minimal card containing only the settings used by generate_events.
        # The gridpack ships the libraries that were actually built, and their
        # names carry the resolved backend, so the card it runs from has to name
        # that backend as well: a cpu_mode of 'auto' would send the gridpack
        # looking for a ..._auto.so that was never built. The full run_card.toml
        # written just above keeps 'auto', since that is what was asked for.
        device_names = run_card["run"]["device"]
        if not isinstance(device_names, list):
            device_names = [device_names]
        resolved_cpu_mode = None
        for name, backend in zip(device_names, backends):
            if name.split(":")[0] == "cpu":
                resolved_cpu_mode = backend
                break
        previous_cpu_mode = run_card["run"]["cpu_mode"]
        if resolved_cpu_mode is not None:
            run_card["run"]["cpu_mode"] = resolved_cpu_mode
        # A gridpack is run to feed a shower or detector chain, which reads
        # LHE, so it writes LHE by default whatever format this run used
        # (bin/generate_events --output_format still selects an npy output).
        previous_output_format = run_card["output"]["output_format"]
        run_card["output"]["output_format"] = "lhe"
        # the directories of this run mean nothing on the machine running the gridpack
        previous_dirs = (run_card["gridpack"]["temp_output_dir"],
                         run_card["gridpack"]["output_dir"])
        run_card["gridpack"]["temp_output_dir"] = ""
        run_card["gridpack"]["output_dir"] = ""
        try:
            run_card.write_gridpack_card(
                os.path.join(cards_path, "grid_run_card.toml"))
        finally:
            run_card["run"]["cpu_mode"] = previous_cpu_mode
            run_card["output"]["output_format"] = previous_output_format
            (run_card["gridpack"]["temp_output_dir"],
             run_card["gridpack"]["output_dir"]) = previous_dirs

        bin_path = os.path.join(gridpack_path, "bin")
        os.mkdir(bin_path)
        gen_events_file = os.path.join(bin_path, "generate_events")
        template_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                    "iolibs", "template_files", "mg7")
        shutil.copy(os.path.join(template_dir, "gridpack.py"), gen_events_file)
        shutil.copy(os.path.join(template_dir, "custom_function_loader.py"), bin_path)
        os.chmod(gen_events_file, 0o755)
        shutil.copy(os.path.join(template_dir, "gridpack_setup.py"), bin_path)
        if with_reweight:
            # MadtRex reweighting of the gridpack's events, with the modules
            # parsing its reweight cards
            reweight_file = os.path.join(bin_path, "reweight")
            shutil.copy(os.path.join(template_dir, "madtrex_driver.py"), reweight_file)
            os.chmod(reweight_file, 0o755)
            for name in ("param_reweight_card.py", "pdf_reweight_card.py",
                         "generic_reweight_card.py"):
                shutil.copy(os.path.join(template_dir, name),
                            os.path.join(bin_path, name))
        # streaming needs the fixed maximum weights of this mode
        if gridpack_run_mode == "fix_max_weight":
            shutil.copy(os.path.join(template_dir, "event_stream.py"), bin_path)

    @staticmethod
    def compress_gridpack(gridpack_path: str, run_card) -> None:
        """Replace the gridpack directory by <gridpack_path>.tar.gz when the
        run card asks for it."""
        parent, name = os.path.split(gridpack_path)
        if run_card["gridpack"]["compress"]:
            archive_path = gridpack_path + ".tar.gz"
            use_pigz = run_card["output"]["use_pigz"]
            pigz = (shutil.which("pigz") if use_pigz is not False else None)
            if pigz:
                # multi-threaded gzip
                with open(archive_path, "wb") as f:
                    tar = subprocess.Popen(
                        ["tar", "-cf", "-", "-C", parent, name],
                        stdout=subprocess.PIPE,
                    )
                    gz_command = [pigz, "-c"]
                    cpu_threads = run_card["run"]["cpu_thread_pool_size"]
                    if cpu_threads > 0:
                        gz_command += ["-p", str(cpu_threads)]
                    gz = subprocess.run(gz_command, stdin=tar.stdout, stdout=f)
                    tar.stdout.close()
                    if tar.wait() != 0 or gz.returncode != 0:
                        raise RuntimeError("compressing the gridpack failed")
            else:
                shutil.make_archive(gridpack_path, "gztar", parent, name)
            shutil.rmtree(gridpack_path)

    def save_gridpack_lhe_meta(self, path) -> None:
        """The run-independent part of the LHE header (cards, beams, PDF), for
        the gridpack to write complete LHE headers: it adds the cross section
        and seed of its own run, which is why those two are left out here."""
        meta = self.build_lhe_meta()
        data = {key: getattr(meta, key) for key in (
            "beam1_pdg_id", "beam2_pdg_id", "beam1_energy", "beam2_energy",
            "beam1_pdf_authors", "beam2_pdf_authors", "beam1_pdf_id",
            "beam2_pdf_id", "weight_mode")}
        data["headers"] = [
            {"name": h.name, "content": h.content,
             "escape_content": h.escape_content}
            for h in meta.headers if h.name != "MG7Seed"]
        with open(path, "w") as f:
            json.dump(data, f)

    def get_mass(self, pid: int) -> float:
        return self.param_card.get_value("mass", pid)

    def get_width(self, pid: int) -> float:
        return self.param_card.get_value("width", pid)


def _single_flavor_metas(meta: dict) -> list[dict]:
    """The subprocess ``meta`` as one subprocess per flavour (see
    MadgraphProcess.split_decay_flavors).

    Each copy keeps the flavour (its matrix-element index and its assignments)
    and, in every channel, the diagrams that flavour is active in, renumbered
    to its only flavour, 0. A channel left without diagrams is dropped, and a
    flavour left without channels (no diagram at all) has no subprocess. A
    subprocess of one flavour is returned as it is.
    """
    flavors = meta["flavors"]
    if len(flavors) == 1:
        return [meta]
    singles = []
    for position, flavor in enumerate(flavors):
        channels = []
        for channel in meta["channels"]:
            diagrams = [
                dict(diagram, active_flavors=[0])
                for diagram in channel["diagrams"]
                if position in diagram["active_flavors"]
            ]
            if diagrams:
                channels.append(dict(channel, diagrams=diagrams))
        if channels:
            singles.append(dict(meta, flavors=[flavor], channels=channels))
    return singles
