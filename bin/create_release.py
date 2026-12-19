#! /usr/bin/env python3

################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################

"""Package a MadGraph7 release tarball from the current git checkout.

Non-interactive, meant to run from the release GitHub Actions workflow (or
locally for testing):

    python bin/create_release.py --version 0.2.0 --output dist/

It performs the following actions:
  1. Check that VERSION agrees with --version, that madspace still derives
     its version from it, and that pyamplicol is pinned to <version>.1, the
     pyamplicol release published with it. (UpdateNotes.txt still tracks the legacy MG5_aMC@NLO
     3.7.x series and is not part of this check.)
  2. git-archive the current HEAD into a clean MG7_v<version> directory
     (preserves the madgraph/VERSION symlink; ignores untracked/gitignored
     working-tree files).
  3. Prune bin/ to the release-facing scripts only.
  4. Materialize the default config/run-card files, and point the mg7
     run_card's documentation link at this version's docs.
  5. Vendor offline copies of collier/ninja/SMWidth/the HEPToolsInstaller
     bundle into vendor/ (unless --skip-vendor; any failure aborts the release).
  6. Write input/authors.md (first-contribution date per author, used by the
     anniversary banner) and the input/.release marker read by
     madspace/install.py to decide whether the PyPI wheel may be offered --
     including, when --wheels-dir is given, the filenames of the wheels
     actually built, so install.py can check platform/Python availability
     locally instead of querying PyPI, and the sha256 of the pyamplicol
     wheels, which pyamplicol/install.py downloads from the GitHub release.
  7. tar everything up.
"""

import argparse
import glob
import hashlib
import os
import os.path as path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import tomllib
import unicodedata
import urllib.error
import urllib.request
from datetime import date, datetime, timezone

pjoin = os.path.join
ROOT = path.dirname(path.dirname(path.realpath(__file__)))


# Letters NFKD does not split into a base letter and an accent: the accent
# stripping below would drop them altogether ('Jørgen' -> 'jrgen').
TRANSLITERATE = str.maketrans({'ø': 'o', 'Ø': 'O', 'æ': 'ae', 'Æ': 'AE',
                               'œ': 'oe', 'Œ': 'OE', 'ß': 'ss', 'ł': 'l',
                               'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'þ': 'th',
                               'Þ': 'TH', 'ı': 'i'})


def sanitize_author(name):
    # Remove email addresses, parenthesized asides and accents so that the
    # same person under slightly different git identities collapses to one key.
    name = name.strip()
    if re.fullmatch(r'\S+@\S+', name):
        # an address given as the name ('partois@nikhef.nl'): its local part
        # is all the name there is, and removing the address leaves nothing
        name = name.split('@')[0]
    name = re.sub(r'\S+@\S+', '', name)
    name = re.sub(r'\(.*?\)', '', name)
    name = name.translate(TRANSLITERATE)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = name.lower()
    name = re.sub(r'[^a-z0-9]+', '', name)
    return name.strip()


# Aliases for contributors who committed under more than one identity.
ALIAS = {'herquet': 'michelherquet',
         'mherquet': 'michelherquet',
         'janovak': 'jakobnovak',
         'davidepaganicluster': 'davidepagani',
         'davide': 'davidepagani',
         'pagani': 'davidepagani',
         'rikkert': 'rikkertfrederix',
         'frederix': 'rikkertfrederix',
         'riruiz': 'richardruiz',
         'richardphysics': 'richardruiz',
         'mguser': 'marcozaro',             # marco.zaro@gmail.com
         'githubbot': 'oliviermattelaer',
         'shjeon': 'sihyunjeon',
         'paolotorriell': 'paolotorrielli',
         'sc': 'oliviermattelaer',
         'omatt': 'oliviermattelaer',
         'priscilaaquino': 'prisciladeaquino',
         'mattelaerolivier': 'oliviermattelaer',
         'shaohuasheng': 'huashengshao',
         'ti5714vi': 'timeavitos',          # timea.vitos@thep.lu.se
         'partois': 'pierreartoisenet',
         'nathansnichols': 'nathannichols',
         'vdurupt': 'valentindurupt',
         'stloufra': 'frantisekstloukal',
         'jooorgen': 'jorgenteig',
         'jorgent': 'jorgenteig',
         'sargyro': 'spyridonargyropoulos',
         'spyrosargyropoulos': 'spyridonargyropoulos',
         'zenny': 'zennywettersten',
         'zeniheisser': 'zennywettersten',
         'frantisekmassaro': 'danielemassaro',
         }

# Git identities that are not people: AI coding agents and placeholder
# names.  GitHub apps ('copilot-swe-agent[bot]', 'pre-commit-ci[bot]') are
# recognised by their '[bot]' suffix instead.
NOT_CONTRIBUTORS = {'claude', 'codex', 'copilot', 'changeme', 'tmp'}


def get_first_contributions(repo_path):
    """Map each author (sanitized name) to the date of their first commit."""
    cmd = ["git", "-C", repo_path, "log", "--pretty=format:%an|%at"]
    output = subprocess.check_output(cmd, text=True)

    first_dates = {}
    for line in output.splitlines():
        try:
            author, timestamp = line.split("|")
        except ValueError:
            continue
        if author.strip().endswith('[bot]'):
            continue
        author = ALIAS.get(sanitize_author(author), sanitize_author(author))
        if not author or author in NOT_CONTRIBUTORS:
            continue
        d = datetime.fromtimestamp(int(timestamp), tz=timezone.utc).strftime("%Y-%m-%d")
        if author not in first_dates or d < first_dates[author]:
            first_dates[author] = d
    return first_dates


def parse_info_file(filepath):
    """Parse a 'name = value' file, e.g. VERSION or input/.release."""
    info = {}
    for line in open(filepath):
        line = line.strip()
        if not line:
            continue
        name, _, value = line.partition('=')
        info[name.strip()] = value.strip()
    return info


def check_versions(version):
    """Fail loudly if VERSION disagrees with the version being released, if
    madspace/pyproject.toml has stopped deriving its version from VERSION, or
    if pyamplicol is not pinned to <version>.1 (Cargo crates at <version>)."""
    errors = []

    mg_version = parse_info_file(pjoin(ROOT, 'VERSION')).get('version')
    if mg_version != version:
        errors.append(f"VERSION says '{mg_version}', expected '{version}'")

    with open(pjoin(ROOT, 'madspace', 'pyproject.toml'), 'rb') as f:
        pyproject = tomllib.load(f)
    if 'version' not in pyproject['project'].get('dynamic', []):
        errors.append(
            "madspace/pyproject.toml pins its own version instead of reading it "
            "from VERSION; madspace must be released in lockstep with MadGraph")

    sync = subprocess.run(
        [sys.executable, pjoin(ROOT, 'pyamplicol', 'tools', 'release', 'sync_version.py'),
         '--check', '--version', f'{version}.1'],
        capture_output=True, text=True)
    if sync.returncode:
        errors.append(
            sync.stderr.strip() + "; run pyamplicol/tools/release/sync_version.py "
            f"--version {version}.1")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


def archive_source(version, workdir):
    """git-archive HEAD into workdir/MG7_v<version_>/, preserving symlinks."""
    version_ = version.replace('.', '_')
    filepath = pjoin(workdir, f"MG7_v{version_}")
    os.makedirs(filepath)

    archive = subprocess.Popen(
        ['git', '-C', ROOT, 'archive', '--format=tar', 'HEAD'],
        stdout=subprocess.PIPE)
    extract = subprocess.Popen(['tar', '-x', '-C', filepath],
                                stdin=archive.stdout)
    archive.stdout.close()
    extract.communicate()
    if archive.wait() or extract.returncode:
        print("ERROR: git archive | tar extraction failed", file=sys.stderr)
        sys.exit(1)
    return filepath


def prune_bin(filepath):
    for name in ('create_release.py', 'create_aloha_release.py'):
        candidate = pjoin(filepath, 'bin', name)
        if path.exists(candidate):
            os.remove(candidate)
    compile_py = pjoin(filepath, 'bin', 'compile.py')
    if path.exists(compile_py):
        os.rename(compile_py, pjoin(filepath, 'bin', '.compile.py'))


def materialize_config(filepath):
    input_dir = pjoin(filepath, 'input')
    shutil.copy(pjoin(input_dir, '.mg7_configuration_default.txt'),
                pjoin(input_dir, 'mg7_configuration.txt'))
    for card in ('default_run_card_lo.dat', 'default_run_card_nlo.dat',
                 'default_run_card_mg7.toml', 'default_switch.txt'):
        src = pjoin(input_dir, f'.{card}')
        if path.exists(src):
            shutil.copy(src, pjoin(input_dir, card))
    shutil.copy(pjoin(input_dir, 'proc_card_default.dat'),
                pjoin(filepath, 'proc_card.dat'))


def pin_docs_link(filepath, version):
    """Point the mg7 run_card's docs link at docs/v<version>/; prereleases
    publish no docs of their own, so they keep latest/."""
    if '-' in version:
        return
    card = pjoin(filepath, 'madgraph', 'iolibs', 'template_files', 'mg7',
                 'run_card.toml')
    with open(card) as f:
        text = f.read()
    old = 'https://docs.madgraph.org/latest/'
    if old not in text:
        sys.exit(f"ERROR: {card} has no '{old}' documentation link to pin")
    with open(card, 'w') as f:
        f.write(text.replace(old, f'https://docs.madgraph.org/v{version}/'))


COLLIER_MIRROR = 'http://madgraph.phys.ucl.ac.be/Downloads/collier'
COLLIER_SHA256 = {
    # The same file as hepforge's, and as vendor/collier.tar.gz in v0.4.0.
    '1.2.9': '98d14f638d6dda826303f24720715af8c23f1185ddaffd46533c61a92a7fcb54',
}


def download_archive(url, dest, sha256=None, attempts=4):
    """Download a .tar.gz into dest and check it really is one.

    A network error is retried (with a growing pause); a file that is not a
    readable gzip tarball -- an HTML page such as hepforge's anti-bot check,
    saved under the archive's name -- or that does not match sha256 fails at
    once, since downloading it again returns the same page."""
    for attempt in range(1, attempts + 1):
        try:
            urllib.request.urlretrieve(url, dest)
            break
        except (OSError, urllib.error.URLError) as error:
            if attempt == attempts:
                raise RuntimeError(
                    f"could not download {url} after {attempts} attempts: {error}") from error
            print(f"download of {url} failed ({error}); retrying "
                  f"({attempt}/{attempts})", flush=True)
            time.sleep(15 * attempt)
    with open(dest, 'rb') as f:
        data = f.read()
    if data[:2] != b'\x1f\x8b':
        snippet = data[:120].decode('utf-8', 'replace').replace('\n', ' ')
        raise RuntimeError(
            f"{url} did not return a gzip archive ({len(data)} bytes, "
            f"starting {snippet!r}); an HTML page here usually means an "
            "anti-bot check or an error page.")
    try:
        with tarfile.open(dest, 'r:gz') as tf:
            tf.getmembers()
    except (tarfile.TarError, OSError, EOFError) as error:
        raise RuntimeError(f"{url} is not a readable tar.gz: {error}") from error
    if sha256 is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256:
            raise RuntimeError(
                f"{url} has sha256 {digest}, expected {sha256}.")


def vendor_offline_tools(filepath):
    """Bundle offline copies of collier/ninja/SMWidth and the
    HEPToolsInstaller scripts, so a release tarball can be used without
    network access to the HEPTools installer's usual sources. Required for a
    release: any failure here aborts it rather than shipping a tarball
    silently missing the offline installers."""
    vendor_dir = pjoin(filepath, 'vendor')
    os.makedirs(vendor_dir, exist_ok=True)

    clone_dir = pjoin(filepath, '..', 'HEPToolsInstallers')
    subprocess.run(
        ['git', 'clone', '--depth', '1',
         'https://github.com/mg5amcnlo/HEPToolsInstallers.git', clone_dir],
        check=True)
    shutil.rmtree(pjoin(clone_dir, '.git'))
    with tarfile.open(pjoin(vendor_dir, 'OfflineHEPToolsInstaller.tar.gz'), 'w:gz') as tf:
        tf.add(clone_dir, arcname='HEPToolsInstallers')

    sys.path.insert(0, path.dirname(clone_dir))
    from HEPToolsInstallers.HEPToolInstaller import _HepTools
    # COLLIER comes from our own server, not from the HEPToolsInstaller link:
    # collier.hepforge.org (like all of hepforge) now answers scripts with an
    # anti-bot HTML page, and from GitHub's runners the connection times out
    # (v0.9.9's tarball job). The server has no https, so the file is pinned by
    # its sha256; a new COLLIER version in HEPToolsInstaller needs its tarball
    # uploaded next to this one and its hash added to COLLIER_SHA256.
    collier_version = _HepTools['collier']['version']
    if collier_version not in COLLIER_SHA256:
        raise RuntimeError(
            f"HEPToolsInstaller now wants COLLIER {collier_version}: upload "
            f"collier-{collier_version}.tar.gz to {COLLIER_MIRROR} and add its "
            "sha256 to COLLIER_SHA256 in bin/create_release.py.")
    download_archive(f'{COLLIER_MIRROR}/collier-{collier_version}.tar.gz',
                     pjoin(vendor_dir, 'collier.tar.gz'),
                     sha256=COLLIER_SHA256[collier_version])
    ninja_link = _HepTools['ninja']['tarball'][1] % _HepTools['ninja']
    download_archive(ninja_link, pjoin(vendor_dir, 'ninja.tar.gz'))
    download_archive('http://madgraph.phys.ucl.ac.be/Downloads/SMWidth.tgz',
                     pjoin(vendor_dir, 'SMWidth.tar.gz'))


def write_authors(filepath):
    first_contribs = get_first_contributions(ROOT)
    with open(pjoin(filepath, 'input', 'authors.md'), 'w') as f:
        for author in sorted(first_contribs):
            f.write(f'{author} {first_contribs[author]}\n')


def write_release_marker(filepath, version, wheels_dir=None):
    """Write input/.release, read back by madspace/install.py to decide
    whether the PyPI wheel may be offered. When wheels_dir is given, record
    the filenames of the wheels actually built for this release, so
    install.py can check platform/Python availability purely locally
    (no PyPI query) instead of guessing from the CI build matrix. The
    pyamplicol wheels, assets of the GitHub release, also get one
    'filename = sha256' line each, for pyamplicol/install.py."""
    wheels = []
    if wheels_dir:
        wheels = sorted(path.basename(w) for w in glob.glob(pjoin(wheels_dir, '*.whl')))

    with open(pjoin(filepath, 'input', '.release'), 'w') as f:
        f.write(f'version = {version}\n')
        f.write(f'date = {date.today().isoformat()}\n')
        f.write(f'wheels = {",".join(wheels)}\n')
        for wheel in wheels:
            if wheel.startswith('pyamplicol-'):
                with open(pjoin(wheels_dir, wheel), 'rb') as w:
                    digest = hashlib.file_digest(w, 'sha256').hexdigest()
                f.write(f'{wheel} = {digest}\n')


def make_tarball(workdir, filepath, output_dir, version):
    for pyc in glob.glob(pjoin(filepath, '**', '*.pyc'), recursive=True):
        os.remove(pyc)

    os.makedirs(output_dir, exist_ok=True)
    tarname = pjoin(output_dir, f"MG7_v{version}.tar.gz")
    # Do not ship macOS metadata (xattrs such as com.apple.provenance, ACLs,
    # AppleDouble ._ files, generated or already on disk): GNU tar on linux
    # warns about every such entry.
    tar_env = dict(os.environ, COPYFILE_DISABLE='1')
    tar_options = ['--no-xattrs', '--no-acls', '--exclude=._*']
    if b'bsdtar' in subprocess.check_output(['tar', '--version']):
        tar_options += ['--no-mac-metadata', '--no-fflags']
    subprocess.run(['tar'] + tar_options +
                   ['-czf', tarname, '-C', workdir, path.basename(filepath)],
                   check=True, env=tar_env)
    return tarname


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', required=True,
                         help="Version being released, e.g. 0.2.0. Must match "
                              "VERSION.")
    parser.add_argument('--output', default='dist',
                         help="Directory to write the tarball into (default: dist/).")
    parser.add_argument('--skip-vendor', action='store_true',
                         help="Skip bundling offline collier/ninja/SMWidth/HEPToolsInstaller.")
    parser.add_argument('--wheels-dir', default=None,
                         help="Directory holding the madspace and pyamplicol wheels "
                              "built for this release (e.g. the downloaded "
                              "cibuildwheel artifacts). Their filenames are recorded "
                              "in input/.release so install.py can check "
                              "platform/Python availability without querying PyPI, "
                              "with the sha256 of the pyamplicol wheels.")
    parser.add_argument('--check-only', action='store_true',
                         help="Only run the version consistency check, then exit.")
    args = parser.parse_args()

    check_versions(args.version)
    if args.check_only:
        return

    workdir = pjoin(args.output, '_work')
    filepath = archive_source(args.version, workdir)
    prune_bin(filepath)
    materialize_config(filepath)
    pin_docs_link(filepath, args.version)
    if not args.skip_vendor:
        vendor_offline_tools(filepath)
    write_authors(filepath)
    write_release_marker(filepath, args.version, wheels_dir=args.wheels_dir)
    tarname = make_tarball(workdir, filepath, args.output, args.version)
    shutil.rmtree(workdir)

    print(f"Created {tarname}")


if __name__ == '__main__':
    main()
