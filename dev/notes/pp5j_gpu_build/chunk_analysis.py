import re, sys
src = open(sys.argv[1]).read().splitlines()
call = re.compile(r'^\s*(\w+)<[^>]*>\((.*)\);')
wf_def = {}   # slot -> (line idx, deps)
amps = []     # list of deps sets
order = []
cur = {}
for i, l in enumerate(src):
    m = call.match(l)
    if not m: continue
    name, args = m.groups()
    slots = [int(x) for x in re.findall(r'aloha_obj\[(\d+)\]', args)]
    if not slots: continue
    if name.endswith('_0'):
        amps.append(set(cur[x] for x in slots))
    else:
        out = slots[-1]; deps = set(cur[x] for x in slots[:-1])
        d = len(wf_def); wf_def[d] = deps; cur[out] = d
def closure(s):
    need = set(); stack = list(s)
    while stack:
        x = stack.pop()
        if x in need: continue
        need.add(x); stack.extend(wf_def.get(x, ()))
    return need
nwf = len(wf_def); na = len(amps)
print(f"wf calls {nwf}, amp calls {na}")
for K in (1, 2, 4, 8, 16, 32):
    size = -(-na // K); tot = 0; mx = 0
    for k in range(K):
        need = set()
        for a in amps[k*size:(k+1)*size]: need |= closure(a)
        tot += len(need); mx = max(mx, len(need))
    print(f"K={K:3d} amps/chunk={size:5d}  wf calls total {tot:6d} ({tot/nwf:.2f}x)  max wf/chunk {mx}")
