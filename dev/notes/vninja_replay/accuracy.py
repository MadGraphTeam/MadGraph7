#!/usr/bin/env python3
"""Accuracy of the virtual for each library, from the files of `replay --out`.

accuracy.py [--no-hard] [--threshold 1e-3] <name>=<file> ...

Estimate: the difference of the two loop directions as the C++ virtual computes it (Virtual::computeAccuracy), the worst of
the squared orders.  recorded: the largest relative difference from the estimates of the run (Ninja's).  Error: the mean of the two directions against the answer in quadruple precision, for the
finite part and the poles, relative to the quadruple-precision finite part.
  unstable   share of the events whose estimate is above the threshold: they go to the rescue
  missed     events whose error is above the threshold while the estimate is not
  err/est    the median of error/estimate: above 1 the estimate is too optimistic
  >3, >10    share of the events with an error above 1e-13 that is more than 3 and 10 times the estimate
"""
import math
import sys


def read(name, hard_too):
    events = {}
    for line in open(name):
        x = line.split()
        event, hard, ref = int(x[0]), int(x[2]), int(x[3])
        if hard == 2 and not hard_too:
            continue
        acc, v = float(x[5]), [float(y) for y in x[6:15]]
        scale, err = abs(v[2]), float('nan')
        if ref and scale > 0:
            err = max(abs((v[3 * k] + v[3 * k + 1]) / 2 - v[3 * k + 2]) for k in range(3)) / scale
        recorded = float(x[4])
        old = events.get(event)
        if old:
            acc, err = max(acc, old[0]), max(err, old[1])
        events[event] = (acc if acc == acc else 1., err, recorded)
    return events


def quantile(x, q):
    x = sorted(x)
    return x[min(len(x) - 1, int(q * len(x)))] if x else float('nan')


def main():
    args, hard_too, cut = sys.argv[1:], True, 1e-3
    if '--no-hard' in args:
        args.remove('--no-hard')
        hard_too = False
    if '--threshold' in args:
        i = args.index('--threshold')
        cut = float(args[i + 1])
        del args[i:i + 2]
    print('%-22s %7s | %8s %8s %8s %9s | %8s %8s %8s %8s | %6s %7s %6s %6s %8s' % (
        'library', 'events', 'est. 50%', '99%', '99.9%', 'unstable', 'err. 50%', '99%', '99.9%', 'max*', 'missed', 'err/est', '>3', '>10', 'recorded'))
    for arg in args:
        name, path = arg.split('=', 1)
        ev = read(path, hard_too)
        acc = [a for a, _, _ in ev.values()]
        known = [(a, e) for a, e, _ in ev.values() if e == e]
        err = [e for _, e in known]
        kept = [e for a, e in known if a <= cut]  # what the run would use without a rescue
        ratio = [e / a for a, e in known if a > 0]
        print('%-22s %7d | %8.1e %8.1e %8.1e %8.3f%% | %8.1e %8.1e %8.1e %8.1e | %6d %7.2f %5.1f%% %5.1f%% %8.1e' % (
            name, len(ev), quantile(acc, .5), quantile(acc, .99), quantile(acc, .999),
            100. * sum(a > cut for a in acc) / len(acc), quantile(err, .5), quantile(err, .99), quantile(err, .999),
            max(kept) if kept else math.nan, sum(e > cut for e in kept), quantile(ratio, .5), *(
                100. * sum(e > 1e-13 and e > f * a for a, e in known) / max(1, len(known)) for f in (3, 10)),
            max(abs(a - r) / r if r > 0 else abs(a) for a, _, r in ev.values())))
    print('(*) among the events that pass the stability test')


if __name__ == '__main__':
    main()
