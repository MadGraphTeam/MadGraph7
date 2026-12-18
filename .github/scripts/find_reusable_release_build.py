#!/usr/bin/env python3
"""Find an earlier release run whose madspace and pyamplicol builds this
release can reuse instead of building them again (~3 h).

A run qualifies when
  * it is a completed run of release.yml (any tag), not this one;
  * the files that differ between its commit and SHA all match REUSE_PATHS --
    release plumbing that does not go into, or change how we build, the
    wheels and the prepared-model archive (madspace.yml, pyamplicol.yml and
    the actions they use are deliberately not in the list);
  * every madspace / pyamplicol job of its latest attempt succeeded (or was
    skipped by the workflow's own conditions) -- a later job, such as the
    tarball, may have failed: that is the case this exists for;
  * its artifacts are still there: cibw-* (madspace), pyamplicol-validated-
    release and pyamplicol-prepared-models.

Writes run_id=<id> (empty when nothing qualifies) to $GITHUB_OUTPUT. Any
error means "build again", never a failed release. Standard library only.
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get('GITHUB_API_URL', 'https://api.github.com').rstrip('/')
TOKEN = os.environ['GH_TOKEN']
REPO = os.environ['REPO']
SHA = os.environ['SHA']
RUN_ID = int(os.environ.get('RUN_ID', '0'))
REUSE_PATHS = [line.strip() for line in os.environ.get('REUSE_PATHS', '').splitlines()
               if line.strip()]
BUILD_JOB_PREFIXES = ('madspace / ', 'pyamplicol / ')
ARTIFACTS = ('pyamplicol-validated-release', 'pyamplicol-prepared-models')
MAX_RUNS = 30


def api(path):
    request = urllib.request.Request(
        API + path,
        headers={'Authorization': 'Bearer ' + TOKEN,
                 'Accept': 'application/vnd.github+json',
                 'X-GitHub-Api-Version': '2022-11-28'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def paged(path, key):
    items, page = [], 1
    while True:
        sep = '&' if '?' in path else '?'
        data = api('%s%sper_page=100&page=%d' % (path, sep, page))
        batch = data.get(key, [])
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def changed_files(sha):
    """Files that differ between sha and SHA, or None if sha is not here."""
    try:
        return subprocess.run(['git', 'diff', '--name-only', sha, SHA], check=True,
                              capture_output=True, text=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None


def why_not(run):
    """None if run's builds can be reused, else the reason they cannot."""
    changed = changed_files(run['head_sha'])
    if changed is None:
        return 'its commit %s is not in this history' % run['head_sha'][:10]
    other = [name for name in changed
             if not any(re.search(pattern, name) for pattern in REUSE_PATHS)]
    if other:
        return 'sources differ: %s%s' % (', '.join(other[:4]), ' ...' if len(other) > 4 else '')
    jobs = paged('/repos/%s/actions/runs/%d/jobs?filter=latest' % (REPO, run['id']), 'jobs')
    builds = [job for job in jobs if job['name'].startswith(BUILD_JOB_PREFIXES)]
    for prefix in BUILD_JOB_PREFIXES:
        if not any(job['name'].startswith(prefix) for job in builds):
            return 'it has no %s jobs (reused or never ran)' % prefix.strip(' /')
    bad = [job['name'] for job in builds if job['conclusion'] not in ('success', 'skipped')]
    if bad:
        return 'build jobs did not succeed: %s' % ', '.join(bad[:3])
    artifacts = [a for a in paged('/repos/%s/actions/runs/%d/artifacts' % (REPO, run['id']),
                                  'artifacts') if not a.get('expired')]
    names = {a['name'] for a in artifacts}
    missing = [name for name in ARTIFACTS if name not in names]
    if not any(name.startswith('cibw-') for name in names):
        missing.append('cibw-*')
    if missing:
        return 'artifacts gone: %s' % ', '.join(missing)
    return None


def main():
    output = os.environ.get('GITHUB_OUTPUT')
    chosen = ''
    if REUSE_PATHS:
        try:
            runs = api('/repos/%s/actions/workflows/release.yml/runs?status=completed&per_page=%d'
                       % (REPO, MAX_RUNS)).get('workflow_runs', [])
            for run in sorted(runs, key=lambda r: r['id'], reverse=True):
                if run['id'] == RUN_ID:
                    continue
                reason = why_not(run)
                label = 'run %d (%s, %s)' % (run['id'], run.get('head_branch'),
                                             run['head_sha'][:10])
                if reason is None:
                    chosen = str(run['id'])
                    print('::notice::Reusing the madspace and pyamplicol builds of %s: its '
                          'sources are those of %s.' % (label, SHA[:10]))
                    break
                print('not reusing %s: %s' % (label, reason))
        except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
            print('::warning::could not look for reusable builds (%s); building again.' % error)
            chosen = ''
    if not chosen:
        print('No earlier release run has reusable builds; building them in this run.')
    if output:
        with open(output, 'a') as f:
            f.write('run_id=%s\n' % chosen)
    return 0


if __name__ == '__main__':
    sys.exit(main())
