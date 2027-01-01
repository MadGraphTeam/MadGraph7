#!/usr/bin/env python3
"""Write src/lanes/jets.rs and src/lanes/subs.rs from the sources of NinjaRS.

    python3 tools/generate_lanes.py [--check] <NinjaRS checkout at the revision of Cargo.toml>

--check writes nothing and fails if a file is not what it would write. Both files are NinjaRS's generated straight-line code (0BSD licence) with its
scalar types replaced by those of src/lanes/math.rs, statement by statement.
Run it again when the revision changes.
"""
import re
import sys
from pathlib import Path

HEADER = """//! {what}, one integral per lane: NinjaRS's
//! crates/ninjars/src/fast/{source} with vector types.
//! Written by tools/generate_lanes.py; do not edit by hand.
"""
AVX2 = '#[target_feature(enable = "avx2")]\n'


def subtractions(text):
    text = text[text.index('/// `cuts::'):]
    for old, new in (('pub(super) fn', 'pub fn'), ('C64::', 'C::'), ('C64', 'C'),
                     ('CMom', 'CV'), ('RMom', 'RV'), (': f64', ': F')):
        text = text.replace(old, new)
    text = re.sub(r'^#\[inline.*\]\n', '', text, flags=re.M)
    text = re.sub(r'^pub fn', AVX2 + 'pub fn', text, flags=re.M)
    return '#![allow(clippy::all)]\nuse super::math::*;\n\n' + text


def jets(text):
    trait = text[text.index('/// Truncated jet algebra'):text.index('pub(super) struct')]
    kinds = re.findall(r'pub\(super\) struct (\w+);\n\nimpl Jet<(\d+)> for \1 \{\n(.*?)\n\}\n', text, flags=re.S)
    kinds = [k for k in kinds if k[0] not in ('T3K5', 'T2K4', 'Mu3')]  # rank n+2 stays scalar
    text = trait + '\n'.join('pub struct %s;\n\nimpl Jet<%s> for %s {\n%s\n}\n' % (k[0], k[1], k[0], k[2]) for k in kinds)
    text = re.sub(r'    ///[^\n]*moves each.*?\n    const U_SHIFT[^\n]*\n', '', text, flags=re.S)
    text = re.sub(r'    const U_SHIFT[^;]*;[^;]*;\n', '', text)
    text = re.sub(r'///\n/// Generic over.*?(?=pub)', '', text, flags=re.S)
    text = text.replace('<T: JetScalar>', '').replace('pub(super) ', 'pub ')
    text = re.sub(r'\bT\b(?=[;,)])', 'C', text)
    text = text.replace('T::ZERO', 'C::zero()')
    return '#![allow(clippy::all)]\nuse super::math::C;\n\n' + text


def main():
    check = '--check' in sys.argv[1:]
    [checkout] = [x for x in sys.argv[1:] if x != '--check']
    fast = Path(checkout) / 'crates/ninjars/src/fast'
    old = []
    out = Path(__file__).resolve().parent.parent / 'src/lanes'
    for source, name, what, convert in (
            ('subtractions.rs', 'subs.rs', 'The coefficient-level subtractions', subtractions),
            ('tensor_jets.rs', 'jets.rs', 'The truncated jets of the numerator', jets)):
        text = convert((fast / source).read_text())
        text = HEADER.format(what=what, source=source) + text
        if not check:
            (out / name).write_text(text)
        elif (out / name).read_text() != text:
            old.append(name)
    if old:
        sys.exit('not what NinjaRS gives: ' + ', '.join(old))


if __name__ == '__main__':
    main()
