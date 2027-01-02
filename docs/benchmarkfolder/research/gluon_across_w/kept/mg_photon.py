"""bin/madgraph of $MGW with loop_onia.soft_photon_poles replaced in memory.
  PHOTON=rule   the repository's own rule (default)
  PHOTON=keep   no photon pole assumed: the photon loops are always kept (returns False)
  PHOTON=leave  always left out (returns True)
Logs (GXLOG, JSON lines) what the rule itself says, and the pairs of external legs that
exchange a soft photon, found here independently (from the loop propagators next to
the photon): the photon at both ends must meet an external leg."""
import json, os, runpy, sys
ROOT = os.environ['MGW']
sys.path.insert(0, ROOT)
import madgraph.loop.loop_onia as lo
RULE = lo.soft_photon_poles
SELECT = lo.select_gluon_across_boson


def pairs(process, loops, structs):
    """{(i, j): number of loops} of external legs at the two ends of a photon."""
    out, oneend, noend = {}, {}, 0
    for diag in loops:
        tag = diag['tag']
        n = len(tag)
        for k in range(n):          # tag[k] = (leg entering vertex k, structures, vertex)
            if abs(tag[k][0].get('id')) != 22:
                continue
            ends = []
            for v in (tag[(k - 1) % n], tag[k]):
                st = [structs.get_struct(i) for i in v[1]]
                ends.append(st[0]['external_legs'][0].get('number') if len(st) == 1 and st[0].is_external() else 0)
            if all(ends):
                key = '%d-%d' % tuple(sorted(ends))
                out[key] = out.get(key, 0) + 1
            elif any(ends):
                key = str(max(ends))
                oneend[key] = oneend.get(key, 0) + 1
            else:
                noend += 1
    return out, oneend, noend


def rule(process, loops, structs):
    r = RULE(process, loops, structs)
    p, one, none = pairs(process, loops, structs)
    legs = [(l.get('number'), l.get('id'), l.get('state'), (l.get('onium') or {}).get('name') if l.get('onium') else None,
             (l.get('onium') or {}).get('L') if l.get('onium') else None) for l in process.get('legs')]
    rec = dict(process=process.nice_string().replace('Process: ', ''), rule_says_poles=r, photon_loops=len(loops), legs=legs,
               pairs=p, one_end=one, no_end=none)
    mode = os.environ.get('PHOTON', 'rule')
    rec['used'] = mode
    if os.environ.get('GXLOG'):
        open(os.environ['GXLOG'], 'a').write(json.dumps(rec) + '\n')
    print('PHOTONRULE', json.dumps(rec), flush=True)
    return {'rule': r, 'patch': r, 'keep': False, 'leave': True, 'none': r}[mode]


def select(process, candidates, reference, structs):
    kept, left = SELECT(process, candidates, reference, structs)
    print('SELECT kept %d (%s), left out %d (%s)' % (len(kept), lo.gluon_across_boson_names(process, kept), len(left),
                                                    lo.gluon_across_boson_names(process, left)), flush=True)
    if os.environ.get('PHOTON') == 'none':     # as before the change: none of the loops across
        kept, left = [], kept + left
    return kept, left


if os.environ.get('PHOTON') == 'patch':      # the function of patch/b/madgraph/loop/loop_onia.py
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'patch/b/madgraph/loop/loop_onia.py')).read()
    src = src[src.index('def soft_photon_poles('):src.index('def select_gluon_across_boson(')]
    exec(src, lo.__dict__)
    RULE = lo.soft_photon_poles
lo.soft_photon_poles = rule
lo.select_gluon_across_boson = select
if __name__ == '__main__':
    path = os.path.join(ROOT, 'bin', 'madgraph')
    sys.argv = [path] + sys.argv[1:]
    runpy.run_path(path, run_name='__main__')
