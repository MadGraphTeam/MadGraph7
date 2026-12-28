#!/usr/bin/env python3
"""The table of the outputs of time.sh: table.py <directory of a process>

Time per integral: for each library the median of its rounds (each the median of the repetitions of one process), the
spread of the rounds, and the speed-up over plain Ninja and over the installed NinjaRS bridge (pages of 8).  Masters: the share of the
time in the master integrals from the timed copies (*.share), which run a little slower than the plain ones.
"""
import collections
import glob
import os
import re
import sys

for directory in sys.argv[1:]:
    times, share, extra, counts = collections.defaultdict(list), {}, {}, {}
    head = ''
    for path in sorted(glob.glob(os.path.join(directory, '*.*'))):
        name, kind = os.path.basename(path).rsplit('.', 1)
        text = open(path, errors='replace').read()
        found = re.search(r'^TIME \S+ us/integral median (\S+) min (\S+), ms/event median (\S+)', text, re.M)
        if not found:
            print('no time in', path)
            continue
        head = head or re.search(r'^\d+ events, .*$', text, re.M).group(0)
        masters = re.search(r'^MASTERS (\S+) of the time', text, re.M)
        if kind == 'share':
            if masters:
                share[re.sub('_tm$|_timers$', '', name)] = float(masters.group(1))
            continue
        times[name].append(float(found.group(1)))
        if masters:
            share[name] = float(masters.group(1))
        filled = re.search(r'\((\S+)% of \d+\), fallbacks to scalar: (\d+) \(lanes diverged\) \+ (\d+)', text)
        if filled:
            extra[name] = 'lanes %s%% filled, %s lanes diverged' % (filled.group(1), filled.group(2))
    print('\n%s: %s' % (directory, head))
    median = {n: sorted(t)[len(t) // 2] for n, t in times.items()}
    ninja, ours = median.get('ninja'), median.get('ninjars_installed_page8')
    print('%-30s %9s %8s %8s %9s %8s  %s' % ('library', 'us/int.', 'spread', '/ Ninja', '/ NinjaRS', 'masters', ''))
    for name, t in sorted(median.items(), key=lambda x: -x[1]):
        spread = (max(times[name]) - min(times[name])) / t
        print('%-30s %9.3f %7.1f%% %8.2f %9.2f %8s  %s' % (
            name, t, 100 * spread, ninja / t if ninja else 0, ours / t if ours else 0,
            '%.1f%%' % (100 * share[name]) if name in share else '', extra.get(name, '')))
