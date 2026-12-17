#!/usr/bin/env python3
"""Check that measuring the Delta probability leaves every MINT integral unchanged."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def identity(clean, test):
    def load(path):
        return json.loads((path/'manifest.json').read_text())
    left,right = load(clean),load(test)
    for field in ('input','card','points','iterations'):
        if left[field] != right[field]:
            raise ValueError('different '+field)
    if len(left['records']) != 8 or len(right['records']) != 8:
        raise ValueError('need all eight channels')
    proof = []
    for a,b in zip(left['records'],right['records']):
        for field in ('channel','seed','grid','training','n'):
            if a[field] != b[field]:
                raise ValueError('unpaired '+field)
        record = {k:a[k] for k in ('channel','n','seed')}
        def read(base):
            with gzip.open(base/a['file'],'rb') as f:
                lines=f.readlines()
            if len(lines)!=66*left['iterations']:
                raise ValueError('incomplete MINT trace')
            return b''.join(lines[::66])
        values = read(clean)
        if values != read(test):
            raise ValueError('different absolute or signed estimate')
        record['iteration_headers'] = hashlib.sha256(values).hexdigest()
        for fn in ('mint_grids','res.dat'):
            rel=Path('copy/SubProcesses')/a['channel']/fn
            files=[(base/rel).read_bytes() for base in [clean,test]]
            if fn == 'res.dat':
                if any(len(f.split())!=7 for f in files):
                    raise ValueError('unknown res.dat format')
                # Last field is CPU time.
                files=[b' '.join(f.split()[:-1]) for f in files]
            if files[0]!=files[1]:
                raise ValueError(f'{rel} changed')
            record[fn]=hashlib.sha256(files[0]).hexdigest()
        proof.append(record)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('clean','test','out'):
        parser.add_argument(item,type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(identity(args.clean,args.test),indent=2)+'\n')
