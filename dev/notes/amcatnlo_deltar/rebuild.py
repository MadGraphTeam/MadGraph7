#!/usr/bin/env python3
"""Render the note from its numerical tables in an empty temporary directory.

Running the script leaves the source tree unchanged. Pass --check to compare
all figures, data and the resulting PDF byte for byte with the tracked files.
The optional --output argument copies the rebuilt PDF to a new path.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
BASE = 'amcatnlo_deltar'


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalogue(directory, pattern):
    return {p.name: fingerprint(p) for p in directory.glob(pattern) if p.is_file()}


def compare(original, drawn, label):
    differences = sorted(k for k in original.keys() | drawn.keys()
                         if original.get(k) != drawn.get(k))
    if differences:
        raise RuntimeError(f'{label} differ for {", ".join(differences)}')
    print(f'{len(original)} {label} match')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='require byte-identical output')
    parser.add_argument('--output', type=Path, help='save the rebuilt PDF here')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f'{args.output} already exists')
    with tempfile.TemporaryDirectory(prefix='deltar-note-') as tmp:
        root = Path(tmp)
        env = dict(os.environ, MPLCONFIGDIR=str(root / 'mpl'), PYTHONHASHSEED='0',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
        shutil.copytree(SOURCE / 'data', root / 'data')
        src = BASE + '.typ'
        pdf = BASE + '.pdf'
        shutil.copyfile(SOURCE / src, root / src)
        for note in ('buffered_content.typ', 'buffered_benchmark.typ'):
            shutil.copyfile(SOURCE / note, root / note)
        figure = 'buffered_spectra.svg'
        for script in ('first_folding.py', 'buffered_spectra.py'):
            shutil.copyfile(SOURCE / script, root / script)
        subprocess.run([sys.executable, '-B', 'buffered_spectra.py'], cwd=root, env=env, check=True)
        compare(catalogue(SOURCE, figure), catalogue(root, figure), 'current figure')
        subprocess.run(['typst', 'compile', '--jobs', '1', 'buffered_benchmark.typ',
                        'buffered_benchmark.pdf'], cwd=root, env=env, check=True)
        if args.check:
            compare(catalogue(SOURCE, 'buffered_benchmark.pdf'),
                    catalogue(root, 'buffered_benchmark.pdf'), 'current report')
        scripts = [SOURCE / 'plot.py'] + sorted(SOURCE.glob('first_*.py'))
        for script in scripts:
            shutil.copyfile(script, root / script.name)
        produced = {}
        for script in scripts:
            print(f'Replaying {script.name}', flush=True)
            subprocess.run([sys.executable, '-B', script.name], cwd=root, env=env, check=True)
            current = catalogue(root, '*.svg')
            for name, value in produced.items():
                if current.get(name) != value:
                    raise RuntimeError(f'{script.name} overwrote an earlier figure, {name}')
            produced = current
        compare(catalogue(SOURCE / 'data', '*'), catalogue(root / 'data', '*'), 'data files')
        subprocess.run(['typst', 'compile', '--jobs', '1', src, pdf], cwd=root, env=env, check=True)
        if args.check:
            compare(catalogue(SOURCE, '*.svg'), catalogue(root, '*.svg'), 'figures')
            compare(catalogue(SOURCE, pdf), catalogue(root, pdf), 'PDF files')
        print(fingerprint(root / pdf), pdf)
        if args.output:
            with args.output.open('xb') as out:
                out.write((root / pdf).read_bytes())


if __name__ == '__main__':
    main()
