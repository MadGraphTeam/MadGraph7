################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The `mlm` tutorial -- MLM merging with the Pythia8 shower.

Generates W production (p p > e+ ve) with up to two extra jets, showers it
with Pythia8 and opens the differential jet rate (DJR) plots that MG7 makes
after an MLM shower.
"""

from __future__ import absolute_import

import glob
import os
import sys

import madgraph.interface.extended_cmd as extended_cmd
import madgraph.interface.tutorials as tutorials
from madgraph.interface.tutorials.session import (Step, Tutorial,
                                                  counts_line, output_name,
                                                  pythia8_available, run_line,
                                                  run_order)

P = 'MG7>'
RUN = 'MY_MLM_RUN'
DOCS = 'https://docs.madgraph.org/latest'
PYTHIA_DOCS = 'https://pythia.org/latest-manual/JetMatching.html'
DJR_PLOT = 'central_qCut_djr_plots.pdf'


def _process_dir(interface):
    """The directory the last `output` made, or None."""

    done = getattr(interface, '_done_export', None)
    return done[0] if done else None


def _shown(path):
    """`path` as the reader types it at the prompt: relative when it is below
    the current directory."""

    try:
        relative = os.path.relpath(path)
    except Exception:
        return path
    return path if relative.startswith('..') else relative


def _latest_run(interface):
    """The newest Events/<run> directory of the output, or None: by run
    number, as the gridpack tutorial orders them (not by modification time,
    which a later write into an older run changes)."""

    try:
        events = os.path.join(_process_dir(interface), 'Events')
        runs = [os.path.join(events, name) for name in os.listdir(events)]
        runs = [d for d in runs if os.path.isdir(d)]
        return max(runs, key=run_order) if runs else None
    except Exception:
        return None


def _found_plot_dir(interface):
    """The newest <tag>_PY8_plots directory holding the DJR plot, or None."""

    try:
        found = glob.glob(os.path.join(_process_dir(interface), 'HTML', '*',
                                       '*_PY8_plots', DJR_PLOT))
    except Exception:
        return None
    if not found:
        return None
    return os.path.dirname(max(found, key=os.path.getmtime))


def _shower_ran(interface):
    """Whether the last run's shower finished: it leaves the DJR data (or the
    showered events) even when no plot could be drawn from them."""

    run = _latest_run(interface)
    if not run:
        return False
    return any(glob.glob(os.path.join(run, pattern)) for pattern in
               ('*_djrs.dat*', '*_pythia8_events.hepmc*'))


def _not_drawn(interface):
    """What to say when the shower finished but left no DJR plot: drawing
    it needs matplotlib or gnuplot, and neither worked."""

    run = _latest_run(interface)
    data = sorted(glob.glob(os.path.join(run, '*_djrs.dat*')))
    text = ("**The shower finished, but MG7 could not draw the DJR plots.**\n"
            "Drawing them needs matplotlib or gnuplot, and the run log says "
            "which one\nfailed.")
    if data:
        text += " The DJR data are in\n\n  %s\n" % _shown(data[-1])
    else:
        text += "\n"
    return text + ("\nInstall matplotlib (`pip install matplotlib`) and "
                   "launch again with the same\nanswers to get the plots. "
                   "Or read on with `skip`: the next step explains\nwhat "
                   "the plots show.\n")


def _plot_dir(interface):
    """Where the DJR plots are, as typed at the prompt.

    Before they exist, where the next run puts them: run_01 for a new output,
    one run further after a shower that failed.
    """

    found = _found_plot_dir(interface)
    if found:
        return _shown(found)
    try:
        events = os.path.join(_process_dir(interface), 'Events')
        count = len([d for d in os.listdir(events)
                     if os.path.isdir(os.path.join(events, d))])
        run = 'run_%02d' % (count + 1)
    except Exception:
        run = 'run_01'
    return os.path.join(output_name(interface, RUN), 'HTML', run,
                        'tag_1_PY8_plots')


def _open_plot(interface=None):
    opener = 'open' if sys.platform == 'darwin' else 'xdg-open'
    return 'shell %s %s' % (opener, os.path.join(_plot_dir(interface),
                                                 DJR_PLOT))


def _launch(interface=None):
    return 'launch %s' % output_name(interface, RUN)


def _pythia8_note(interface):
    if pythia8_available(interface):
        return ''
    return ("\n**Pythia8 is not installed yet.** Install it before you go on.\n"
            "It takes a few minutes.\n\n%s install pythia8\n" % P)


NO_PYTHIA8 = ("**Pythia8 is not installed**, so this run cannot shower, and "
              "the jet samples would double count. Press Ctrl-C to stop "
              "the launch, type `install pythia8`, then launch again.")


def _launch_question():
    """Whether the question asked right now is one of launch's: the switch
    question (it has the shower switch) or the card question (a run card).
    Not, for instance, the LHAPDF question of `install pythia8`."""

    return _question_switch('shower') is not None or \
        getattr(extended_cmd.active_question, 'run_card', None) is not None


def _launch_gate(interface, line):
    """The run this lesson starts is the merged, showered one: at launch's
    questions, Enter, done or 0 wait while Pythia8 is missing (the shower
    switch is then unavailable), while the shower is off, and for an xqcut
    that does not merge. Any other question closes as usual."""

    if not _launch_question():
        return None
    if not pythia8_available(interface):
        return NO_PYTHIA8
    if _shower_off():
        return ("Not yet: the shower is off, so there would be no merging "
                "and no DJR plots. Type `shower=Pythia8`, then press Enter.")
    try:
        if float(_card_value('merging.xqcut')) <= 0:
            return "Not yet: " + _xqcut_note()
    except (TypeError, ValueError):
        pass
    return None


def _launch_hint(interface=None):
    if pythia8_available(interface):
        return LAUNCH_HINT
    return LAUNCH_HINT.split('`shower=Pythia8` is already')[0] + NO_PYTHIA8 + '\n'


def _before_launch(interface):
    """The last words before `launch`: install Pythia8 first if it is
    missing."""

    if pythia8_available(interface):
        return ("Launch. The card question explains the MLM settings of the "
                "run card.\n")
    return ("**Pythia8 is not installed yet.** Install it first. It takes a "
            "few minutes.\n\n%s install pythia8\n\nThen launch. The card "
            "question explains the MLM settings of the run card.\n" % P)


def _pythia8data_mismatch(interface):
    """The PYTHIA8DATA of the environment, when it is not the data of the
    Pythia8 that MG7 runs. main164 then stops on a version mismatch."""

    data = os.environ.get('PYTHIA8DATA')
    if not data or not pythia8_available(interface):
        return None
    try:
        root = os.path.realpath(interface.options['pythia8_path'])
        if os.path.realpath(data).startswith(root + os.sep):
            return None
    except Exception:
        return None
    return data


def _pythia8data_note(interface):
    data = _pythia8data_mismatch(interface)
    if not data:
        return ''
    return ("\n**PYTHIA8DATA is set** to a different Pythia8.\n\n  %s\n\n"
            "The shower stops if its version does not match. Leave MG7, run\n"
            "`unset PYTHIA8DATA` in your shell, and start again.\n" % data)


def _version_mismatch(interface):
    """Whether the last shower stopped on a Pythia8 data version mismatch."""

    run = _latest_run(interface)
    logs = glob.glob(os.path.join(run, 'PY8_parallelization', '*',
                                  'PY8_log.txt')) if run else []
    for log in logs:
        try:
            with open(log) as handle:
                if 'unmatched version numbers' in handle.read():
                    return True
        except Exception:
            continue
    return False


def _launch_step_number():
    """The `skip` number of the step that waits for `launch`."""

    titles = [step.title for step in tutorial.steps]
    return titles.index('the MLM settings') + 1


def _shower_started(run):
    """Whether the shower was started on `run` at all: it leaves its
    directory, its logs or its crash report."""

    return bool(run) and any(glob.glob(os.path.join(run, pattern)) for pattern in
                             ('PY8_parallelization', '*pythia8*', '*PY8*',
                              'Pythia8_shower_crash.log'))


def _shower_failed(interface):
    """What to say when the run left no DJR plot."""

    run = _latest_run(interface)
    if run and not _shower_started(run):
        return ("**The shower did not run**: it was off at the card question, "
                "so there is no\nmerging and there are no DJR plots. Launch "
                "again, with `shower=Pythia8`\nat the card question.\n\n"
                "%s %s\n" % (P, _launch(interface)))
    crash = os.path.join(run, 'Pythia8_shower_crash.log') if run else None
    text = "**The shower did not finish**, so there are no DJR plots.\n"
    if crash and os.path.exists(crash):
        text += "The error is in\n\n  %s\n" % _shown(crash)
    if _version_mismatch(interface):
        return text + """
Pythia8 found data files of another version. PYTHIA8DATA points to them.
Leave MG7, run `unset PYTHIA8DATA` in your shell, and start MG7 again.
Then `tutorial mlm` and `skip %d` bring you back to the launch.
""" % _launch_step_number()
    return text + ("\nThe Pythia8 logs are in the run's PY8_parallelization "
                   "directory.\nFix the problem and launch again with the "
                   "same answers. Once the plot exists, open it.\n")


def _plots_found(interface):
    if not _found_plot_dir(interface) and not pythia8_available(interface):
        return ("**Pythia8 is not installed**, so the run stopped at parton "
                "level: no shower,\nno matching, no DJR plots. Install it "
                "with `install pythia8`, launch again\nwith the same answers, "
                "then open the plot.\n")
    if not _found_plot_dir(interface):
        if _shower_ran(interface):
            return _not_drawn(interface)
        return _shower_failed(interface)
    return """The Pythia8 summary at the end of the run shows two more numbers.

  Matched cross-section                  the cross section of the merged
                                         sample
  Nb of events after matching/merging    the events the matching kept

The matching drops the events whose jets do not match the partons. The
showered events are in `tag_1_pythia8_events.hepmc.gz`, next to the parton
level events.

After an MLM shower, MG7 also plots the **differential jet rates** (DJRs).
They are the standard check of a merged sample. The plots are in

  %s

`index.html` there lists every plot. Each one also comes as an HwU file and
as a Python script, if you want to restyle it. Open the main plot.
""" % _plot_dir(interface)


def _parton_result(interface):
    found = run_line(interface)
    return ('The parton-level cross section is %s.\nIt adds up the three '
            'jet samples.\n\n' % found) if found else ''


LAUNCH_HINT = """
The run card already holds the MLM settings.

  dynamical_scale_choice = "mlm"   the scales follow the clustering of each
                                   event, as MLM needs
  xqcut = 30.0                     the smallest kt of the matrix-element
                                   jets, in GeV
  auto_ptj_mjj = true              ties the jet cuts to xqcut

`xqcut` is in the `[merging]` section. It sets where the matrix element takes
over from the shower. Jets above it come from the matrix element.

The matching itself happens in Pythia8. It uses its own scale, `qCut`. MG7
sets it to the larger of `xqcut` + 20 GeV and 1.5 times `xqcut`, so 50 GeV
here, unless you choose another value in the Pythia8 card.

MG7 finds the scales of each event by clustering it back to a core process.
It can do this in two ways:

  set mlm mg7         the default: the scales of FxFx (the NLO merging),
                      the same for every matrix element, [amplicol] too
  set mlm madevent    as MadEvent does, to compare with a MadEvent sample

`shower=Pythia8` is already selected above. Lower the number of events, then
press Enter.

  set events 10000    fewer events than the default, for a quick run
"""


def _question_switch(name):
    """The value of switch `name` of the question asked right now, upper
    case, or None when that question has no such switch."""

    try:
        return str(extended_cmd.active_question.switch[name]).upper()
    except Exception:
        return None


def _card_value(name):
    """Parameter `name` (section.key) of the run card being edited right
    now, or None when the question asked has no such card."""

    run_card = getattr(extended_cmd.active_question, 'run_card', None)
    try:
        return run_card[name]
    except Exception:
        return None


def _shower_off():
    """Whether the question asked right now has the shower switch, off. Not
    when Pythia8 is not available: there is nothing to switch on, and the
    gate says what to do instead."""

    value = _question_switch('shower')
    return value is not None and not value.startswith('NOT AVAIL') and \
        value in ('OFF', 'NONE', '')


def _xqcut_note():
    """What to say about the xqcut of the card being edited, or None."""

    try:
        xqcut = float(_card_value('merging.xqcut'))
    except (TypeError, ValueError):
        return None
    if xqcut <= 0:
        return ("`xqcut` is 0, which turns the MLM merging off: the jet "
                "samples would then count the same jets twice. Type `set "
                "xqcut 30`.")
    if xqcut < 10:
        return ("`xqcut` = %g GeV is very low: the matrix element then makes "
                "soft jets the shower describes better, and the samples with "
                "jets get slow. 20 to 30 GeV is usual for W + jets." % xqcut)
    return None


def _launch_progress(interface, line):
    words = (line or '').replace('=', ' ').lower().split()
    if words[:2] == ['shower', 'pythia8']:
        return ("The shower is on. Set the number of events too, then "
                "press Enter.")
    if words[:2] in (['set', 'xqcut'], ['set', 'merging.xqcut']):
        return _xqcut_note() or "`xqcut` is set."
    if words[:2] == ['set', 'events']:
        if _shower_off():
            return "Now the shower: type `shower=Pythia8`, then press Enter."
        return "Now press Enter to start the run."
    return None


RELAUNCH_HINT = """
A new run of the same merged sample. Keep `shower=Pythia8` on. To try other
merging scales, change them here, for example:

  set xqcut 40                  `qCut` follows it
  set JetMatching:qCut 60       `qCut` itself, at least 1.5 times `xqcut`
  set mlm madevent              the scales as MadEvent finds them
                                (`set mlm mg7` goes back)

Then press Enter. The new run makes its own DJR plots.
"""


def _relaunch_aside(interface, line):
    """After a new launch, at the lessons on the DJR plots: where the plots of
    that run are."""

    if (line or '').split()[:1] != ['launch']:
        return None
    return ("That was a new run.\n\n%s%s%s" % (
        _parton_result(interface), _plots_found(interface),
        '' if not _found_plot_dir(interface)
        else '\n%s %s\n' % (P, _open_plot(interface))))


# the jet samples of the lesson, from the one without a jet up
SAMPLES = ('p p > e+ ve', 'p p > e+ ve j', 'p p > e+ ve j j')

RESTART = """
Start the list again:

%(p)s generate %(s0)s
%(p)s add process %(s1)s
%(p)s add process %(s2)s""" % {'p': P, 's0': SAMPLES[0], 's1': SAMPLES[1],
                              's2': SAMPLES[2]}


def _process_definitions(interface):
    """[(final-state legs, 'p p > e+ ve j')] of the processes generated so
    far, in order."""

    definitions = list(getattr(interface, '_curr_proc_defs', None) or [])
    typed = _typed_processes(interface)
    found = []
    for i, definition in enumerate(definitions):
        try:
            legs = [leg for leg in definition.get('legs') if leg.get('state')]
            if len(typed) == len(definitions):
                name = typed[i]
            else:
                name = definition.nice_string(prefix=False).split('@')[0].strip()
        except Exception:
            continue
        found.append((len(legs), name))
    return found


def _typed_processes(interface):
    """The processes as the reader typed them, from the last `generate` on:
    `p p > e+ ve j`, where MG5 would spell out every multiparticle."""

    typed = []
    for line in getattr(interface, 'history', None) or []:
        words = str(line).split('#', 1)[0].split()
        if words[:1] == ['generate']:
            typed = [' '.join(words[1:])]
        elif words[:2] == ['add', 'process']:
            typed.append(' '.join(words[2:]))
    return [name.split('@')[0].strip() for name in typed]


def _jet_samples(interface, line=None, expected=None):
    """Gate on `add process`: one process per jet multiplicity, from the one
    without a jet up, and `expected` of them for the step it guards. Two lines
    with the same multiplicity are one jet sample twice, not a merged
    sample."""

    found = _process_definitions(interface)
    if len(found) < 2:
        return None
    counts = [count for count, _ in found]
    listed = '\n'.join('  %s' % name for _, name in found)
    if len(set(counts)) != len(counts) or \
            max(counts) - min(counts) != len(counts) - 1:
        return ("""
The list of processes is now

%s

Each line of a merged sample needs its own number of jets, from none up.
Here two lines have the same number. `generate` starts the list over, which
is how a line gets lost. The tutorial stays here.
%s""" % (listed, RESTART))
    if expected and len(found) < expected and len(found) < len(SAMPLES):
        return ("""
The list of processes is now

%s

Add the next jet sample too:

%s add process %s""" % (listed, P, SAMPLES[len(found)]))
    return None


def _generate_aside(interface, line):
    """`generate` where the lesson asks for `add process`."""

    if (line or '').split()[:1] != ['generate']:
        return None
    found = _process_definitions(interface)
    if len(found) == 1 and found[0][0] == 2:
        return ("`generate` started the list over: it holds `%s` again, the "
                "sample without a jet. Add the jet samples from the one with "
                "one jet.\n\n%s add process %s" % (found[0][1], P, SAMPLES[1]))
    return ("`generate` starts the list of processes over: the sample without "
            "a jet is gone, and the list holds only `%s`. The tutorial stays "
            "here.\n%s" % (found[-1][1] if found else (line or '')[9:], RESTART))


tutorial = Tutorial(
    name='mlm',
    title='MLM merging and DJR plots',
    description='merge W + 0, 1 and 2 jets with MLM, shower with Pythia8 '
                'and check the DJR plots',
    aliases=('merging',),
    section='advanced',
    ai_generated=False,
    order='sequence',
    see_also=('lo', 'gridpack', 'decays'),
    steps=[

Step('tutorial', lambda interface: """
This tutorial covers **MLM merging**: generating a process with several
jet multiplicities and removing the double counting between them. It
assumes you have run a process before. If not, start with `tutorial lo`.

The matrix element describes hard, well separated jets well. The parton
shower describes soft and collinear emissions well. A merged sample takes
each jet from where it is described best. It combines processes with
different numbers of jets, and the shower adds the rest.

Both can produce the same jet, so a merged sample has to remove the double
counting. MLM does this in the shower. An event is kept only if its jets
match the partons of the matrix element.

We merge W production with up to two extra jets. The W decays to a
positron and a neutrino, written `e+ ve`. Each jet multiplicity is a
process of its own. Start with the one without a jet.
%(pythia8)s%(pythia8data)s
%(p)s generate p p > e+ ve
""" % {'p': P, 'pythia8': _pythia8_note(interface),
       'pythia8data': _pythia8data_note(interface)},
     title='welcome',
     hint="If Pythia8 is already installed, go straight to `generate`.",
     solution='generate p p > e+ ve'),

Step('install_pythia8', lambda interface: """
%(status)s
Now the first jet sample, the one without a jet.

%(p)s generate p p > e+ ve
""" % {'p': P, 'status': 'Pythia8 is installed. MG7 uses it for the shower '
       'and the MLM matching.\n' if pythia8_available(interface) else
       '**Pythia8 is still not available.** Check the end of the install '
       'output.\n'},
     title='install Pythia8',
     entry='install pythia8',
     solution='generate p p > e+ ve'),

Step('generate', lambda interface: """
%(counts)sNow add the same process with one more jet.

%(p)s add process p p > e+ ve j
""" % {'p': P, 'counts': counts_line(interface)},
     title='the sample without a jet',
     aside=_generate_aside,
     solution='add process p p > e+ ve j'),

Step('add_process', lambda interface: """
%(counts)sAnd the one with two jets.

%(p)s add process p p > e+ ve j j
""" % {'p': P, 'counts': counts_line(interface)},
     title='the sample with one jet',
     gate=lambda interface, line=None: _jet_samples(interface, line, 2),
     aside=_generate_aside,
     solution='add process p p > e+ ve j j'),

Step('add_process', lambda interface: """
%(counts)sThe three lines you typed are the three **jet samples**. Sample 0
is e+ ve alone, sample 1 has one jet and sample 2 two jets. Each sample has
several subprocesses, which is why the count is higher.

The extra processes only add jets to the first one. MG7 recognises this and
sets up an MLM sample on its own. Write the output.

%(p)s output %(run)s
""" % {'p': P, 'run': RUN, 'counts': counts_line(interface)},
     title='the sample with two jets',
     gate=lambda interface, line=None: _jet_samples(interface, line, 3),
     aside=_generate_aside,
     solution='output %s' % RUN),

Step('output', lambda interface: """
The **shower is required** to remove the double counting. Sample 1 already
holds e+ ve with one jet, and showering sample 0 makes such events too. The
MLM matching, done during the shower, keeps an event only if its jets match
its partons, so each jet is counted once. For an MLM sample, MG7 therefore
turns the Pythia8 shower on by default.

%(before)s
%(p)s %(launch)s
""" % {'p': P, 'launch': _launch(interface),
       'before': _before_launch(interface)},
     title='the MLM settings',
     question_hint=_launch_hint,
     question_progress=_launch_progress,
     question_gate=_launch_gate,
     hint="At the card question, `set events 10000`, then Enter. The "
          "shower is already `Pythia8`.",
     solution=_launch),

Step('launch', lambda interface: """
%(result)s%(found)s%(open)s""" % {
       'result': _parton_result(interface), 'found': _plots_found(interface),
       # after `skip N` this step shows again, with the right path
       'open': '' if not _found_plot_dir(interface) and
               (_version_mismatch(interface) or _shower_ran(interface))
               else '\n%s %s\n' % (P, _open_plot(interface))},
     title='the shower and the merging',
     question_hint=RELAUNCH_HINT,
     question_progress=_launch_progress,
     question_gate=_launch_gate,
     aside=_relaunch_aside,
     hint="`shell open PATH` opens a file, or `shell xdg-open PATH` on Linux.",
     solution=_open_plot),

Step('shell', lambda interface: """
`d01` is the kt scale where a showered event goes from zero to one jet,
`d12` from one to two, and so on. The plots show their log10, as the MLM
matching clusters the event: without the leptons, before hadronization. In
`d01`, jet sample 0 stops at log10(qCut), about 1.7 here: below it the
shower makes the jet. Jet samples 1 and 2 take over above it, where the
matrix element makes the jet. `d12` shows the same hand-over between jet
samples 1 and 2. The **sum** should be smooth across log10(qCut). A step or
a dip means the merging is not under control. Then change the merging
scales and run again.

  set xqcut 40                  at the card question. `qCut` follows it.
  set JetMatching:qCut 60       sets `qCut` in the Pythia8 card directly.
                                Keep it at least 1.5 times `xqcut`.

The highest jet sample is inclusive. Here, jet sample 2 also contains events
with a third jet, from the shower. For more jets, add the next process,
`add process p p > e+ ve j j j`.

The scales of each event come from clustering it back, in one of two modes.
The default, `set mlm mg7`, takes FxFx's scales and works the same for every
matrix element, [amplicol] included. `set mlm madevent` takes the scales as
MadEvent does, to compare with a MadEvent sample. Both hand over smoothly at
qCut. They differ in the choice of scales, so the jet rates of a sample
change a little from one mode to the other.

In short:

  * Add one process per jet multiplicity. MG7 then sets up MLM on its own.
  * `xqcut` in the run card and `qCut` in the Pythia8 card set the merging
    scales.
  * `set mlm mg7` (the default) or `set mlm madevent` chooses how the scales
    are found.
  * `shower=Pythia8`, on by default for MLM, showers and matches the
    events. The DJR plots are in `HTML/<run>/<tag>_PY8_plots`.

The documentation has every option.

  the [merging] section of the run card
  %(docs)s/run_card.html#merging

  the Pythia8 jet matching settings
  %(pythia)s

%(see_also)s

Leave with `tutorial stop`.
""" % {'docs': DOCS, 'pythia': PYTHIA_DOCS,
       'see_also': tutorials.where_next()},
     title='reading the DJR plots',
     question_hint=RELAUNCH_HINT,
     question_progress=_launch_progress,
     question_gate=_launch_gate,
     aside=_relaunch_aside),

    ],
)
