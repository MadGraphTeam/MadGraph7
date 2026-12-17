#!/usr/bin/env python3
"""Read the signed DY recoil when Pythia first crosses a chosen ISR scale.

The callback never vetoes an emission or draws a random number. Check the
entire final spectrum and every continuation audit row against the nominal
production file. Only the changed subset needs storage. Switching off all
evolution below the threshold is an extreme, paired infrared control.
"""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid_replay as grid
from grid_replay import DRIVER_SRC, DRIVER, FJ, hf, require
from compare_dy import Sample


GATE = """
  double boundaryPt = -1, boundaryY = 0;
  int boundaryCalls = 0, atIsr = 0, atFsr = 0;
"""
HOOK = """
  bool canVetoPT() override { return true; }
  double scaleVetoPT() override { return std::stod(std::getenv("DY_BOUNDARY")); }
  bool doVetoPT(int position, const Event& event) override {
    // Ignore the separate FSR pass in resonance decays.
    if (position == 5) return false;
    sync();
    ++rec_.boundaryCalls;
    rec_.atIsr = rec_.nIsr;
    rec_.atFsr = rec_.nFsr;
    Vec4 p;
    int units = 0;
    for (int j = 0; j < partonSystemsPtr->sizeOut(0); ++j) {
      const auto& f = event[partonSystemsPtr->getOut(0, j)];
      if (f.idAbs() == 11 || f.idAbs() == 23) {
        p += f.p();
        units += f.idAbs() == 23 ? 2 : 1;
      }
    }
    if (units != 2 || !(p.m2Calc() > 0.))
      throw std::runtime_error("unexpected DY hard system at threshold");
    rec_.boundaryPt = p.pT();
    rec_.boundaryY = p.rap();
    return false;
  }
"""
GUARD = """
    if ((rec_.boundaryCalls > 0) != (t < scaleVetoPT()))
      throw std::runtime_error("emission on wrong side of threshold");
"""
SINK = r"""
          if (!showered || c.index != k || c.boundaryCalls != 1 || r.st)
            throw std::runtime_error("incomplete shower or absent threshold at " + std::to_string(k)
                                       + " with " + std::to_string(c.boundaryCalls) + " crossings");
          if (c.atIsr == c.nIsr && c.atFsr == c.nFsr) {
            if (std::abs(c.boundaryPt - r.o.llPt) > 1e-6 ||
                std::abs(c.boundaryY - r.o.llY) > 1e-6)
              throw std::runtime_error("recoil changed without a branching");
          } else {
            capture << k << "," << cls << "," << fmt(c.boundaryPt) << ","
                    << fmt(c.boundaryY) << "," << c.nIsr-c.atIsr << ","
                    << c.nFsr-c.atFsr << "\n";
          }
"""


def instrument(source):
    patches = (
        ('struct CeilingEvent {', 'struct CeilingEvent {' + GATE),
        ('  bool canVetoISREmission()', HOOK + '  bool canVetoISREmission()'),
        ('    lastTry_ = now;', '    lastTry_ = now;\n    rec_.boundaryCalls = 0;'),
        ('  void accept(int kind, double t, int global) {',
         '  void accept(int kind, double t, int global) {' + GUARD),
        ('  std::ofstream ceilCsv;', '''  std::ofstream ceilCsv;
  std::ofstream capture(out + ".cuts.csv");
  capture << "ievt,cls,pt,y,nisr,nfsr\\n";'''),
        ('          const CeilingEvent& c = hk->record();',
         '          const CeilingEvent& c = hk->record();' + SINK))
    for a, b in patches:
        if source.count(a) != 1:
            raise ValueError(f'unexpected shower driver at {a}')
        source = source.replace(a, b)
    return source


def build(dest, common=False):
    require(DRIVER_SRC, DRIVER)
    py = Path(os.environ['PYTHIA8'])
    dest.mkdir(parents=True, exist_ok=False)
    src = dest/'boundary.cc'
    code = DRIVER_SRC.read_text()
    extra = []
    if common:
        base = dest.parents[1]/'external/bin'
        code = grid.instrument(code)
        if code != (base/'grid.cc').read_text():
            raise ValueError('unknown common-grid driver')
        extra = [base/'grid.o', base/'interface.o','-lgfortran','-lquadmath']
    src.write_text(instrument(code))
    driver = dest/'shower_boundary'
    subprocess.run(['g++', '-std=c++17', '-O2', '-I'+str(FJ), '-I'+str(py/'include'),
                    '-I'+str(HERE), src, FJ/'fjcore.cc', *extra, '-L'+str(py/'lib'), '-Wl,-rpath,'+str(py/'lib'),
                    '-lpythia8', '-ldl', '-o', driver], check=True)
    hashes = {p.name: hf.sha(p) for p in (src, driver, FJ/'fjcore.cc', DRIVER_SRC, py/'lib/libpythia8.so')}
    (dest/'build.json').write_text(json.dumps(hashes, indent=2)+'\n')


def check_audit(legacy, current, size):
    """An earlier archive omits only the final count of optional FSR vetoes."""
    with legacy.open('rb') as a, current.open('rb') as b:
        old, new = a.readline(), b.readline()
        if old == new:
            require(current, hf.sha(legacy))
            return 'identical'
        if new != old.rstrip(b'\n') + b',n_veto\n':
            raise ValueError('unexpected continuation schema')
        for i in range(size):
            x, y = a.readline(), b.readline()
            if not x or y != x.rstrip(b'\n') + b',0\n':
                raise ValueError(f'changed shower audit at row {i}')
        if a.read(1) or b.read(1):
            raise ValueError('extra shower audit rows')
        return 'identical archived fields and zero additional vetoes'


def replay(work, folder, tag, scale, common=False):
    event, old, meta, mode, floor, params, _ = hf.inputs(work, tag)
    if common:
        old = grid.checked(work,tag)
    n = int(meta['summary']['events_ok'].split()[0])
    dest = folder/f'{scale:g}'
    dest.mkdir(exist_ok=True, parents=True)
    driver = folder/'bin/shower_boundary'
    build_info = json.loads((driver.parent/'build.json').read_text())
    require(driver, build_info[driver.name])
    require(Path(os.environ['PYTHIA8'])/'lib/libpythia8.so', build_info['libpythia8.so'])
    target = dest/tag
    if target.with_suffix('.json').exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        temp = Path(scratch)
        lhe = temp/'events.lhe'
        out = temp/'boundary'
        with gzip.open(event, 'rb') as binary, lhe.open('wb') as plain:
            shutil.copyfileobj(binary, plain)
        with target.with_suffix('.log').open('w') as log:
            subprocess.run([driver,'--lhe',lhe,'--out',out]+params,
                           env=dict(os.environ, DY_BOUNDARY=str(scale),
                                    MG_NN23_GRID=str(work/'runs'/tag/grid.TAB)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        record = dict(events=n, scale=scale, floor=floor, mode=mode, tag=tag,
                      build=build_info, sha256=hf.sha(event))
        for name, suffix in [('obs', '.csv'), ('shower', '.ceiling.csv')]:
            record[name] = hf.sha(old.with_suffix(suffix))
            if name == 'obs':
                require(out.with_suffix(suffix),record[name])
            else:
                record['audit'] = check_audit(old.with_suffix(suffix),out.with_suffix(suffix),n)
        path = target.with_suffix('.cuts.csv')
        shutil.move(out.with_suffix('.cuts.csv'), path)
        record['cuts'] = hf.sha(path)
        target.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
        print(tag, scale, n, 'identical', flush=True)


def summary(work, folder, tag, scale, common=False):
    target = folder/f'{scale:g}'/tag
    meta = json.loads(target.with_suffix('.json').read_text())
    label = tag.removeprefix('dy_')+('_mggrid' if common else '')
    sample = Sample.from_disk(work/'dy_deep/core',label)
    for spec, key in [('sha256','lhe'), ('obs','obs'), ('shower','shower')]:
        if sample.meta['source'][key] != meta[spec]:
            raise ValueError('inconsistent input')
    raw = (work/'dy_deep/external' if common else work/'obs')/(tag+'.csv')
    require(raw,meta['obs'])
    n = sample.meta['n']
    changes = target.with_suffix('.cuts.csv')
    require(changes,meta['cuts'])
    data = np.loadtxt(raw, delimiter=',', skiprows=1, usecols=(0,7,10,11))
    index, w, p, y = data.T
    updates = np.loadtxt(changes, delimiter=',', skiprows=1, usecols=(0,2,3,4,5), ndmin=2)
    rows = updates[:,0].astype(int)
    if (meta['events'] != n or meta['scale'] != scale or not np.array_equal(index,np.arange(n))
            or len(set(rows)) != len(rows) or np.any(rows<0) or np.any(rows>=n)
            or not np.all(updates[:,3]+updates[:,4]>0)
            or not np.all(np.isfinite(updates)) or not np.all(abs(w) == sample.meta['J'])):
        raise ValueError('invalid replay rows')
    prev, rapidity = p.copy(), y.copy()
    prev[rows], rapidity[rows] = updates[:,1:3].T
    pos = float(np.nextafter(0., 1.))
    for region in ('all','forward','central'):
        def keep(arr):
            x = abs(arr)
            return np.ones(n, dtype=bool) if region=='all' else x>=3.5 if region=='forward' else x<.5
        for name, low, high in (('zero',0.,pos), ('underfloor',0.,scale), ('soft',pos,scale),
                                ('left',scale*2**(-1/3),scale), ('right',scale,scale*2**(1/3)),
                                ('under2',0.,2.), ('peak',2.,5.), ('tail',5.,np.inf)):
            before = w * (prev>=low) * (prev<high) * keep(rapidity)
            after = w * (p>=low) * (p<high) * keep(y)
            movement = after-before
            def error(vec):
                return np.hypot(np.std(vec,ddof=1)/np.sqrt(n),sample.meta['rel']*vec.mean())
            yield dict(tag=tag, scale=scale, region=region, bin=name, n=n, affected=len(rows),
                       before=before.mean(), before_se=error(before), after=after.mean(),
                       after_se=error(after), migration=movement.mean(), migration_se=error(movement))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--build',action='store_true')
    parser.add_argument('--scale',type=float,default=1.)
    parser.add_argument('--read',action='store_true')
    parser.add_argument('--common',action='store_true',help='replay the grid_replay.py shower')
    opts = parser.parse_args()
    root = opts.work.resolve()
    dest = root/'dy_deep'/('crossings_grid' if opts.common else 'crossings')
    if not .2 < opts.scale <= 2.:
        parser.error('choose a scale between the Pythia cutoff and the ISR regulator')
    if opts.build:
        build(dest/'bin', opts.common)
    for sample in opts.tags:
        if not sample.startswith('dy_') or not sample[3:].isalnum():
            parser.error('invalid DY tag')
        if not opts.read:
            replay(root, dest, sample, opts.scale, opts.common)
        res = list(summary(root, dest, sample, opts.scale, opts.common))
        with (dest/f'{opts.scale:g}'/(sample+'.csv')).open('w',newline='') as out:
            writer = csv.DictWriter(out, fieldnames=res[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(res)
