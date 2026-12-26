"""
Keeps a copy of the finished stories of brieflyai.in in this project, in the branch "nightly-stories".

Render gives the site an empty disk with every update, so the site adds this copy again when it starts
(load_nightly in Rev14.py). GitHub runs this file every night and with every update
(.github/workflows/save-stories.yml). It needs nothing but Python and git.

It only ever adds. A story that was saved once stays as it is, no file gets smaller, and the branch is
never overwritten. There is one file for each day, with a line for each story:
[id, headline, description, address, photo, newsroom, topic, published, summary, points, written]
"""
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

SITE = os.environ.get('SITE', 'https://brieflyai.in')
REMOTE = os.environ['REMOTE']                                  # the address of this project, for git
BRANCH = os.environ.get('BRANCH', 'nightly-stories')
PATIENCE = float(os.environ.get('PATIENCE_MINUTES', '12')) * 60  # the site may be in the middle of an update
ALARM_DAYS = 3                                                 # only then is a run marked as failed, and GitHub writes an email

ABOUT = """# The stories of BrieflyAI, saved every night

This branch is written by the job "Save the finished stories" (.github/workflows/save-stories.yml in the
branch main). The site reads it when it starts on a new machine. Please do not delete it.

One file for each day, one line for each story: headline, link to the newspaper and our own summary.
There is nothing about readers or payments in it.
"""


def git(*words, folder=None, check=True):
    done = subprocess.run(['git', *(['-C', folder] if folder else []), *words], capture_output=True, text=True)
    if check and done.returncode:
        said = done.stderr.strip().replace(REMOTE, '(this project)')  # the address holds the key of this run
        raise RuntimeError(f'git {words[0]} did not work: {said[-400:]}')
    return done


def open_branch(folder):
    """The branch with everything saved so far, or an empty one the first time."""
    there = git('ls-remote', '--exit-code', '--heads', REMOTE, BRANCH, check=False)
    if there.returncode == 0:
        git('clone', '-q', '--depth', '1', '--single-branch', '--branch', BRANCH, REMOTE, folder)
    elif there.returncode == 2:  # git's answer for "no such branch"; anything else means GitHub is not there
        git('init', '-q', '-b', BRANCH, folder)
        git('remote', 'add', 'origin', REMOTE, folder=folder)
    else:
        raise RuntimeError('GitHub did not answer.')


def ask(since, first_time):
    """The stories finished since this moment, from the site itself. The first time there must be some."""
    until, wait = time.time() + PATIENCE, 10
    while True:
        try:
            request = urllib.request.Request(f'{SITE}/api/finished-stories?since={since}',
                                             headers={'User-Agent': 'BrieflyAI saving its own stories', 'Accept-Encoding': 'gzip'})
            with urllib.request.urlopen(request, timeout=90) as answer:
                body = answer.read()
                if answer.headers.get('Content-Encoding') == 'gzip':
                    body = gzip.decompress(body)
            answer = json.loads(body)
            if isinstance(answer.get('stories'), list) and (answer['stories'] or not first_time):
                return answer
            problem = 'an answer without stories'
        except (OSError, ValueError, AttributeError) as e:  # not there, too slow, or not what was asked for
            problem = f'{type(e).__name__} {getattr(e, "code", "")}'.strip()
        if time.time() + wait > until:
            raise ConnectionError(problem)
        print(f'The site is not ready ({problem}), next try in {wait} seconds.', flush=True)
        time.sleep(wait)
        wait = min(60, wait * 1.5)


def sound(story):
    return (isinstance(story, list) and len(story) == 11 and all(isinstance(x, str) for x in story[:9])
            and re.fullmatch(r'[0-9a-f]{32}', story[0]) and story[3].startswith('http') and len(story[8]) >= 20
            and isinstance(story[9], list) and re.match(r'20\d\d-\d\d-\d\dT\d\d:\d\d', str(story[10])))


def read(folder, name, otherwise):
    try:
        with open(os.path.join(folder, name), encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return otherwise


def write(folder, name, text):
    with open(os.path.join(folder, name), 'w', encoding='utf-8') as f:
        f.write(text)


def add(folder, answer):
    """Sort what is new into the files of its days. Returns how many stories were new."""
    index = read(folder, 'index.json', {'saved_at': None, 'days': {}, 'picks': {}})
    known = {story[0] for day in sorted(index['days'])[-40:] for story in read(folder, f'{day}.json', [])}
    new = {}
    for story in answer['stories']:
        if sound(story) and story[0] not in known:
            known.add(story[0])
            new.setdefault(story[10][:10], []).append(story)
    for day, stories in new.items():
        saved = read(folder, f'{day}.json', [])
        write(folder, f'{day}.json', '[\n' + ',\n'.join(json.dumps(s, ensure_ascii=False, separators=(',', ':')) for s in saved + stories) + '\n]\n')
        index['days'][day] = len(saved) + len(stories)
    picks = {**(answer.get('picks') or {}), **index['picks']}  # a choice that was saved stays
    count = sum(len(stories) for stories in new.values())
    if count or picks != index['picks']:
        index = {'saved_at': datetime.now(timezone.utc).isoformat()[:19], 'days': dict(sorted(index['days'].items())), 'picks': dict(sorted(picks.items()))}
        write(folder, 'index.json', json.dumps(index, ensure_ascii=False, indent=1) + '\n')
        write(folder, 'README.md', ABOUT)
    return count


def save():
    for attempt in (1, 2, 3):  # a second run may have saved something at the same time: start again from there
        with tempfile.TemporaryDirectory() as home:
            folder = os.path.join(home, 'saved')
            open_branch(folder)
            index = read(folder, 'index.json', {})
            last = max(index.get('days') or {'': 0})
            now = datetime.now(timezone.utc)
            since = (datetime.fromisoformat(last) - timedelta(days=1)).isoformat() if last else (now - timedelta(days=10)).isoformat()[:19]
            try:
                answer = ask(since, first_time=not last)
            except ConnectionError as e:
                late = bool(last) and (now.date() - datetime.fromisoformat(last).date()).days > ALARM_DAYS
                print(f'::{"error" if late else "warning"}::Nothing saved this time: the site did not answer ({e}). Last saved day: {last or "none"}.')
                return 1 if late else 0
            count = add(folder, answer)
            git('add', '-A', folder=folder)
            if git('diff', '--cached', '--quiet', folder=folder, check=False).returncode == 0:
                print('Nothing new since the last time.')
                return 0
            git('-c', 'user.name=github-actions[bot]', '-c', 'user.email=41898282+github-actions[bot]@users.noreply.github.com',
                'commit', '-q', '-m', f'{count} new stories saved', folder=folder)
            if git('push', '-q', 'origin', f'HEAD:{BRANCH}', folder=folder, check=False).returncode == 0:
                total = sum(read(folder, 'index.json', {})['days'].values())
                print(f'{count} new stories saved, {total} in all. The site runs version {answer.get("version")}.')
                return 0
            print(f'Attempt {attempt}: somebody else saved at the same moment.', flush=True)
            time.sleep(5)
    print('::error::The stories could not be written to the project.')
    return 1


if __name__ == '__main__':
    sys.exit(save())
