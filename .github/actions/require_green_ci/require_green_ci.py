#!/usr/bin/env python3
"""Release CI gate: wait until the required workflows are green for a commit.

Standard library only (no gh, no jq), so the gate runs on any runner with a
python3, the self-hosted alma10 machines included. All settings come from the
environment set by action.yml; see the input descriptions there.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get('GITHUB_API_URL', 'https://api.github.com').rstrip('/')
TOKEN = os.environ['GH_TOKEN']
REPO = os.environ['REPO']
SHA = os.environ['SHA']
BRANCH = os.environ.get('BRANCH', 'main')
REQUIRED = [line.strip() for line in os.environ['REQUIRED'].splitlines() if line.strip()]
ABSENT_IS_FAILURE = os.environ.get('ABSENT_IS_FAILURE', 'true') == 'true'
REDISPATCH_REF = os.environ.get('REDISPATCH_REF', '').strip()
TIMEOUT = int(os.environ.get('POLL_TIMEOUT_MINUTES', '330')) * 60
INTERVAL = int(os.environ.get('POLL_INTERVAL_SECONDS', '60'))
# Regexes (one per line) for files whose change does not need a new CI run;
# empty: always wait for SHA's own CI. See ci_only_shortcut().
CI_ONLY_PATHS = [line.strip() for line in os.environ.get('CI_ONLY_PATHS', '').splitlines()
                 if line.strip()]
MAX_ANCESTORS = 20
# A dispatched run takes a few seconds to be listed; past this grace period a
# dispatch that never shows up is a failure, not "pending".
DISPATCH_GRACE = 600


def api(method, path, body=None):
    request = urllib.request.Request(
        API + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': 'Bearer ' + TOKEN,
                 'Accept': 'application/vnd.github+json',
                 'X-GitHub-Api-Version': '2022-11-28',
                 'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    return json.loads(payload) if payload else None


def runs_for_sha(sha=None):
    runs, page = [], 1
    while True:
        query = urllib.parse.urlencode({'head_sha': sha or SHA, 'per_page': 100, 'page': page})
        data = api('GET', '/repos/%s/actions/runs?%s' % (REPO, query))
        batch = data.get('workflow_runs', [])
        runs += batch
        if len(batch) < 100 or len(runs) >= data.get('total_count', 0):
            return runs
        page += 1


def dispatch(path):
    name = path.rsplit('/', 1)[-1]
    url = '/repos/%s/actions/workflows/%s/dispatches' % (REPO, name)
    # The test suites require a free-text `message` input; madspace.yml and
    # pyamplicol.yml declare no such input and reject unknown ones (HTTP 422).
    message = 'release gate: re-run for %s (%s)' % (SHA, REDISPATCH_REF)
    for inputs in ({'message': message}, {}):
        try:
            api('POST', url, {'ref': REDISPATCH_REF, 'inputs': inputs})
        except urllib.error.HTTPError as error:
            if error.code == 422 and inputs:
                continue
            print('::error::could not dispatch %s on %s: HTTP %s %s'
                  % (name, REDISPATCH_REF, error.code, error.read().decode(errors='replace')[:300]))
            return False
        print('::notice::re-dispatched %s on %s (its push run on %s was cancelled or never ran).'
              % (name, REDISPATCH_REF, BRANCH), flush=True)
        return True
    return False


def newest(runs, predicate):
    chosen = [run for run in runs if predicate(run)]
    return max(chosen, key=lambda run: run['id']) if chosen else None


def git(*args):
    return subprocess.run(('git',) + args, check=True, capture_output=True,
                          text=True).stdout.split()


def green_for(sha):
    """Whether every required workflow has a green run for sha: its newest
    push run on BRANCH or workflow_dispatch run (the gate's own re-dispatch
    on an earlier release tag), whichever is newer."""
    runs = runs_for_sha(sha)
    for path in REQUIRED:
        run = newest(runs, lambda r: r.get('path') == path and (
            (r['event'] == 'push' and r.get('head_branch') == BRANCH)
            or r['event'] == 'workflow_dispatch'))
        if not run or run['status'] != 'completed' or run.get('conclusion') != 'success':
            return False, path.rsplit('/', 1)[-1]
    return True, None


def ci_only_shortcut():
    """The commit whose CI already covers SHA, or None.

    Walks SHA's first-parent ancestors on BRANCH, newest first, as long as
    every file changed between the ancestor and SHA matches CI_ONLY_PATHS (CI
    and release tooling, which the release run exercises itself). The first
    such ancestor whose required workflows are all green tested the same code
    as SHA, so SHA's own CI need not be waited for. A change to anything else
    ends the walk: then only SHA's own CI counts."""
    try:
        ancestors = git('rev-list', '--first-parent', '--max-count=%d' % (MAX_ANCESTORS + 1),
                        SHA)[1:]
    except (OSError, subprocess.CalledProcessError) as error:
        print('::warning::cannot read the history of %s (%s); waiting for its own CI.'
              % (SHA, error))
        return None
    for ancestor in ancestors:
        changed = git('diff', '--name-only', ancestor, SHA)
        other = [name for name in changed
                 if not any(re.search(pattern, name) for pattern in CI_ONLY_PATHS)]
        if other:
            print('%s changes %s since %s (not only CI/release tooling); waiting for its own CI.'
                  % (SHA, ', '.join(other[:5]) + (' ...' if len(other) > 5 else ''),
                     ancestor))
            return None
        try:
            green, missing = green_for(ancestor)
        except (urllib.error.URLError, OSError, ValueError) as error:
            print('::warning::could not list runs for %s (%s); waiting for the CI of %s.'
                  % (ancestor, error, SHA))
            return None
        if green:
            print('Since %s, whose CI is green across all %d required workflows, %s changes '
                  'only CI/release tooling:' % (ancestor, len(REQUIRED), SHA))
            print('\n'.join('  ' + name for name in changed) or '  (nothing)')
            return ancestor
        print('%s changes only CI/release tooling since %s, but %s is not green there; '
              'looking further back.' % (SHA, ancestor, missing))
    return None


def main():
    if REDISPATCH_REF:
        try:
            ref_sha = api('GET', '/repos/%s/commits/%s'
                          % (REPO, urllib.parse.quote(REDISPATCH_REF, safe='')))['sha']
        except urllib.error.HTTPError:
            ref_sha = None
        if ref_sha != SHA:
            print("::error::redispatch_ref '%s' points at '%s', not %s."
                  % (REDISPATCH_REF, ref_sha or 'nothing', SHA))
            return 1

    if CI_ONLY_PATHS:
        tested = ci_only_shortcut()
        if tested:
            print('::notice::CI of %s accepted for %s: it differs only in CI/release tooling.'
                  % (tested, SHA))
            return 0

    deadline = time.time() + TIMEOUT
    dispatched_at = {}
    while True:
        try:
            runs = runs_for_sha()
        except (urllib.error.URLError, OSError, ValueError) as error:
            print('::warning::could not list runs for %s (%s), retrying' % (SHA, error), flush=True)
            time.sleep(INTERVAL)
            continue
        pending = bad = 0
        summary = []
        to_dispatch = []
        for path in REQUIRED:
            mine = [run for run in runs if run.get('path') == path]
            # The same commit can have several runs of one workflow (a re-run
            # of the merge, say), so take the newest. A dispatch run on the
            # release ref, once it exists, supersedes the push run it replaces.
            run = None
            if REDISPATCH_REF:
                run = newest(mine, lambda r: r['event'] == 'workflow_dispatch'
                             and r.get('head_branch') == REDISPATCH_REF)
            run = run or newest(mine, lambda r: r['event'] == 'push'
                                and r.get('head_branch') == BRANCH)
            status = run['status'] if run else 'absent'
            conclusion = (run or {}).get('conclusion')
            url = run['html_url'] if run else '-'
            can_dispatch = bool(REDISPATCH_REF) and path not in dispatched_at
            if status == 'completed' and conclusion == 'success':
                state = 'ok'
            elif status == 'absent':
                if path in dispatched_at:
                    if time.time() - dispatched_at[path] < DISPATCH_GRACE:
                        state = 'dispatched'
                        pending += 1
                    else:
                        state = 'dispatch lost'
                        bad += 1
                elif can_dispatch:
                    state = 'needs re-run'
                    to_dispatch.append(path)
                elif ABSENT_IS_FAILURE:
                    state = 'never ran'
                    bad += 1
                else:
                    state = 'not triggered'
            elif status == 'completed' and conclusion == 'cancelled':
                if can_dispatch:
                    state = 'needs re-run'
                    to_dispatch.append(path)
                else:
                    state = 'cancelled'
                    bad += 1
            elif status == 'completed':
                state = conclusion or 'failed'
                bad += 1
            else:
                state = status
                pending += 1
            summary.append('  %-13s %s  %s' % (state, path.rsplit('/', 1)[-1], url))

        # A failed run will not become green by waiting, and a cancelled one
        # only does through its single re-dispatch -- which is pointless (and
        # wastes runners) when another suite has already failed for real.
        if not bad:
            for path in to_dispatch:
                if dispatch(path):
                    dispatched_at[path] = time.time()
                    pending += 1
                else:
                    bad += 1
        if bad:
            print('\n'.join(summary))
            print('::error::CI for %s is not green -- %d required workflow(s) failed, '
                  'were cancelled, or never ran.' % (SHA, bad))
            return 1
        if not pending:
            print('\n'.join(summary))
            print('CI for %s is green across all %d required workflows.' % (SHA, len(REQUIRED)))
            return 0
        if time.time() >= deadline:
            print('\n'.join(summary))
            print('::error::timed out after %dm waiting for %d workflow(s) on %s.'
                  % (TIMEOUT // 60, pending, SHA))
            if dispatched_at:
                print('::error::The re-dispatched runs keep going on %s; re-publish the release '
                      'once they finish and the gate will pick them up.' % REDISPATCH_REF)
            return 1
        print('waiting on %d workflow(s) for %s...' % (pending, SHA), flush=True)
        time.sleep(INTERVAL)


if __name__ == '__main__':
    sys.exit(main())
