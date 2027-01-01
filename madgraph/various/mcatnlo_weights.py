#!/usr/bin/env python3
"""
Weights of the MC@NLO events whose phase-space point is above the upper bound.

The event generation (MINT step 2) accepts a point with probability
min(|f|/bound, 1). The part of |f| above the bound is lost, and since its net
sign differs from that of the other events, the sum of the event weights is not
the integrated cross section. An event above the bound therefore gets the weight
|f|/bound relative to the others.

Every job writes its events with equal weights, and event_weights.dat next to
events.lhe with one line per event:

    stream  max(1, |f|/bound)  |weight| of events.lhe

The streams (1: virtual, 2: the rest, 3: Born) have their own bounds. Within a
channel and a stream (all split jobs together) the weights are divided by the
mean of |f|/bound, so that their absolute sum does not change.

event_weights.dat is all that is needed: the weights can be written again, or
set back to equal weights, any number of times.

See dev/notes/mcatnlo_event_weights.md.
"""

from __future__ import annotations

import math
import mmap
import os
import re
from array import array

WEIGHT_FILE = 'event_weights.dat'
# <event>, then NUP, IDPRUP and XWGTUP (written with e14.8)
_WEIGHT = re.compile(rb'\s*\d+\s+-?\d+\s+(\S+)')
_SPLIT_JOB = re.compile(r'^(G[FB][^_]*)_\d+$')
_BOUND_FACTOR = re.compile(r'Upper bound( of the virtual)? raised by a factor\s+(\S+)')


class EventWeightError(Exception):
    """The weights of the events cannot be determined."""


class Report(object):
    """What the weights above the upper bound mean for a sample.

    applied       the events have their true weights (otherwise equal weights)
    nevents       number of events
    above         fraction of the events above the bound
    lost          share of the absolute weight that is above the bound
    largest       largest |f|/bound
    heaviest      largest share of one event in the absolute sum (true weights)
    efficiency    effective number of events with the true weights, relative to
                  that with equal weights
    bias, error   relative difference of the sum of the equal weights and that
                  of the true ones, and its statistical error
    """

    def __init__(self, **opts):
        self.__dict__.update(opts)

    def summary(self):
        """one or two lines for the summary of the run"""
        if not self.above:
            return 'Events above the upper bound: none'
        text = 'Events above the upper bound: %.2g%% (up to %.3g times the bound), ' \
            % (100 * self.above, self.largest)
        if self.applied:
            return text + 'with their true weight\n' \
                '      Effective number of events: %.3g%% of the events' % (100 * self.efficiency)
        return text + 'with the weight of the others\n' \
            '      Estimated bias of the sum of the event weights: %s' % self.bias_text()

    def bias_text(self):
        if not math.isfinite(self.bias):
            return 'unknown'
        return '%+.2g%% +- %.1g%%' % (100 * self.bias, 100 * self.error)


def channel(path):
    """The integration channel of an event file: the split jobs share it."""
    directory, gdir = os.path.split(os.path.dirname(os.path.abspath(path)))
    match = _SPLIT_JOB.match(gdir)
    return directory, match.group(1) if match else gdir


def bound_factor(path):
    """The largest factor by which max_overweight_truncation raises the bounds of
    a channel, from the log file of its step 1"""
    with open(path, errors='replace') as stream:
        return max([float(match.group(2)) for match in
                    _BOUND_FACTOR.finditer(stream.read())], default=1.)


def read_weight_file(path):
    streams, ratios, weights = array('b'), array('d'), array('d')
    try:
        with open(path) as stream:
            for line in stream:
                vn, ratio, weight = line.split()
                streams.append(int(vn))
                ratios.append(float(ratio))
                weights.append(float(weight))
    except (OSError, ValueError, OverflowError) as error:
        raise EventWeightError('Cannot read %s: %s' % (path, error))
    if not all(1. <= ratio < math.inf for ratio in ratios):
        raise EventWeightError('Invalid weight in %s' % path)
    return streams, ratios, weights


def format_weight(value):
    """The e14.8 of Fortran, which always takes 14 characters"""
    mantissa, exponent = ('%.7E' % abs(value)).split('E')
    exponent = int(exponent) + 1 if value else 0
    if abs(exponent) > 99:
        raise EventWeightError('Event weight out of range: %s' % value)
    return ('%s.%sE%+03d' % ('-' if value < 0 else '0', mantissa.replace('.', ''),
                             exponent)).encode()


def _event_weights(content, path):
    """position and sign of the weights in the content of an event file"""
    offsets, signs = array('q'), array('b')
    position = max(content.find(b'</init>'), 0)
    while True:
        position = content.find(b'<event', position)
        if position < 0:
            return offsets, signs
        position = content.find(b'\n', position) + 1
        match = _WEIGHT.match(content, position)
        if not match or match.end(1) - match.start(1) != 14:
            raise EventWeightError('Unexpected event format in %s' % path)
        offsets.append(match.start(1))
        signs.append(-1 if match.group(1).startswith(b'-') else 1)
        position = match.end()


class _EventFile(object):
    def __init__(self, path):
        self.path = path
        self.channel = channel(path)
        self.streams, self.ratios, self.weights = read_weight_file(
            os.path.join(os.path.dirname(path), WEIGHT_FILE))
        try:
            with open(path, 'rb') as stream, \
                 mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as content:
                self.offsets, self.signs = _event_weights(content, path)
        except (OSError, ValueError) as error:
            raise EventWeightError('Cannot read %s: %s' % (path, error))
        if len(self.offsets) != len(self.ratios):
            raise EventWeightError('%s has %i events, and %s %i' % (
                path, len(self.offsets), WEIGHT_FILE, len(self.ratios)))

    def true_weights(self, means):
        """absolute weights including the part above the bound"""
        return (weight * ratio / means[self.channel, vn]
                for vn, ratio, weight in zip(self.streams, self.ratios, self.weights))

    def write(self, weights):
        """replace the weights in the file, which keeps its size"""
        with open(self.path, 'r+b') as stream, \
             mmap.mmap(stream.fileno(), 0) as content:
            for offset, sign, weight in zip(self.offsets, self.signs, weights):
                content[offset:offset + 14] = format_weight(sign * weight)


def set_event_weights(paths, equal_weights=False):
    """Put the final weights in the event files 'paths' (events.lhe of every
    job of the run) and return a Report.

    The events above the bound get their true weights, unless equal_weights is
    set. The Report then gives the bias of the sum of the event weights.
    """
    files = [_EventFile(path) for path in paths]

    totals = {}
    for file in files:
        for vn, ratio in zip(file.streams, file.ratios):
            entry = totals.setdefault((file.channel, vn), [0, 0.])
            entry[0] += 1
            entry[1] += ratio
    means = dict((key, total / number) for key, (number, total) in totals.items())

    nevents = above = 0
    largest = 1.
    total = lost = heaviest = squares = equal_squares = 0.
    equal_sum = true_sum = variance = 0.
    for file in files:
        for sign, ratio, equal, true in zip(file.signs, file.ratios, file.weights,
                                            file.true_weights(means)):
            nevents += 1
            above += ratio > 1.
            largest = max(largest, ratio)
            total += true
            lost += true * (1. - 1. / ratio)
            heaviest = max(heaviest, true)
            squares += true**2
            equal_squares += equal**2
            equal_sum += sign * equal
            true_sum += sign * true
            variance += (equal - true)**2
    if not total:
        raise EventWeightError('The events have no weight')

    lost /= total
    report = Report(
        applied=bool(above) and not equal_weights, nevents=nevents, above=above / nevents,
        lost=lost, largest=largest, heaviest=heaviest / total,
        efficiency=equal_squares / squares,
        bias=(equal_sum - true_sum) / abs(true_sum) if true_sum else math.inf,
        error=math.sqrt(variance) / abs(true_sum) if true_sum else math.inf)
    for file in files:
        file.write(file.true_weights(means) if report.applied else file.weights)
    return report
