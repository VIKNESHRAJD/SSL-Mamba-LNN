#!/usr/bin/env python3
"""Phase 3 private repository helper. prepare copies verified files; verify creates a receipt.
No commit, push, tag creation or release publication is performed by this script.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone

REPO = 'VIKNESHRAJD/SSL-Mamba-LNN'
TAG = 'v0.3.0'
NAME = 'SSL-Mamba-LNN-' + TAG
DOWNLOADS = Path.home() / 'Downloads'
WORK = Path.home() / 'Research-Releases' / 'SSL-Mamba-LNN-v030-publication'
ZIP = DOWNLOADS / 'SSL-Mamba-LNN-v030-verified' / (NAME + '.zip')
INVENTORY = 'RELEASE_CONTENTS_v0.3.0.json'
ALLOWED = {
    'src/phase3/target_engineering.py', 'src/phase3/hardening.py', 'tests/test_phase3_release.py',
    'reports/phase3_forecasting_aggregate.csv', 'reports/phase3_auxiliary_alignment_aggregate.csv',
    'configs/phase3_target_policy.json', 'configs/phase3_task_alignment_contract.json',
    'reports/phase3_acceptance_aggregate.json', 'requirements-phase3.txt',
    'RELEASE_NOTES_v0.3.0.md', 'CHANGELOG_v0.3.0.md', 'docs/PHASE3.md', INVENTORY,
}

def need(ok, message):
    if not ok:
        raise SystemExit(message)

def cmd(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()

def git(*args):
    return cmd('git', *args, cwd=WORK)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def expected_hash():
    value = os.environ.get('RELEASE_SHA256', '').strip().lower()
    need(re.fullmatch('[0-9a-f]{64}', value), 'Set RELEASE_SHA256 to the authoritative checksum printed in Colab.')
    return value

def read_verified_zip():
    expected = expected_hash()
    if ZIP.is_file() and digest(ZIP.read_bytes()) == expected:
        raw = ZIP.read_bytes()
    else:
        raw = None
        for candidate in sorted(DOWNLOADS.glob(NAME + '-' + expected[:12] + '*.txt')):
            try:
                data = base64.b64decode(b''.join(candidate.read_bytes().split()), validate=True)
            except ValueError:
                continue
            if digest(data) == expected:
                raw = data
                break
        need(raw is not None, 'No Base64 file matches Colab checksum. Download 65B.5 again; do not bypass.')
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        need(not ZIP.exists() or digest(ZIP.read_bytes()) == expected, 'Different ZIP exists in verified folder; move it aside first.')
        ZIP.write_bytes(raw)
    need(digest(raw) == expected, 'ZIP checksum mismatch')
    with zipfile.ZipFile(ZIP) as z:
        prefix = NAME + '/'
        names = z.namelist()
        need(len(names) == len(ALLOWED) and set(names) == {prefix + k for k in ALLOWED}, 'Unexpected ZIP contents')
        need(z.testzip() is None, 'Corrupt ZIP')
        data = {k: z.read(prefix+k) for k in ALLOWED}
    inv = json.loads(data[INVENTORY])
    need(inv['version'] == TAG and inv['privacy_screen_passed'] and inv['synthetic_tests_passed'], 'Invalid package evidence')
    need(len(inv['files']) == inv['payload_files'] == len(ALLOWED)-1, 'Wrong inventory length')
    need({x['path'] for x in inv['files']} == ALLOWED-{INVENTORY}, 'Inventory mismatch')
    for x in inv['files']:
        need(len(data[x['path']]) == x['bytes'] and digest(data[x['path']]) == x['sha256'], 'Payload hash mismatch')
    print('[PASS] ZIP and all payload hashes verified')
    return data

def repo_info():
    r=json.loads(cmd('gh','repo','view',REPO,'--json','nameWithOwner,isPrivate,defaultBranchRef'))
    need(r['nameWithOwner'].casefold()==REPO.casefold() and r['isPrivate'] is True,'Expected private repository not verified')
    return r

def prepare():
    data=read_verified_zip()
    info=repo_info()
    prior=json.loads(cmd('gh','release','view','v0.2.0','--repo',REPO,'--json','tagName,isDraft,isPrerelease'))
    need(prior['tagName']=='v0.2.0' and not prior['isDraft'] and not prior['isPrerelease'],'Publish or verify v0.2.0 first')
    WORK.parent.mkdir(parents=True,exist_ok=True)
    if not WORK.exists():
        subprocess.run(['gh','repo','clone',REPO,str(WORK)],check=True)
    need((WORK/'.git').is_dir(),'Publication workspace is not a normal clone')
    need(git('remote','get-url','origin').lower().rstrip('/').removesuffix('.git') in {'https://github.com/'+REPO.lower(),'git@github.com:'+REPO.lower()},'Wrong origin')
    need(not git('status','--porcelain'),'Working tree is not clean; inspect existing work')
    branch=info['defaultBranchRef']['name']
    need(git('branch','--show-current')==branch,'Checkout default branch before preparation')
    git('fetch','origin','--tags')
    need(git('rev-parse','HEAD')==git('rev-parse','origin/'+branch),'Local branch must match remote')
    need(not git('tag','--list',TAG) and not git('ls-remote','--tags','origin','refs/tags/'+TAG),'Tag already exists; use verify if published')
    # No overwrites, symlinks, or writes through linked parents.
    for name,content in data.items():
        dest=WORK/name
        need(dest.resolve().is_relative_to(WORK.resolve()),'Unsafe destination')
        need(not any(p.is_symlink() for p in [dest,*dest.parents] if p!=WORK.parent),'Symlink in destination path')
        need(not dest.exists() or (dest.is_file() and dest.read_bytes()==content),'Existing conflicting file: '+name)
    for name,content in sorted(data.items()):
        dest=WORK/name; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(content)
    git('add','--',*sorted(ALLOWED))
    git('diff','--cached','--check')
    print('[PASS] Approved files staged; no existing files replaced')
    print('Repository:',WORK)
    print('ZIP:',ZIP)
    print('Review all staged changes, existing tracked private files and dataset redistribution terms before committing.')
    print(git('diff','--cached','--stat'))

def verify():
    data=read_verified_zip(); repo_info()
    release=json.loads(cmd('gh','release','view',TAG,'--repo',REPO,'--json','tagName,isDraft,isPrerelease,url,publishedAt,assets'))
    need(release['tagName']==TAG and not release['isDraft'] and not release['isPrerelease'] and release['publishedAt'],'Release not published')
    need(any(a['name']==ZIP.name for a in release['assets']),'Release asset missing')
    need((WORK/'.git').is_dir(),'Publication clone missing')
    need(git('remote','get-url','origin').lower().rstrip('/').removesuffix('.git') in {'https://github.com/'+REPO.lower(),'git@github.com:'+REPO.lower()},'Wrong origin')
    git('fetch','origin','--tags')
    local=git('rev-parse',TAG+'^{commit}')
    remote=git('ls-remote','--tags','origin','refs/tags/'+TAG+'^{}')
    if not remote: remote=git('ls-remote','--tags','origin','refs/tags/'+TAG)
    need(remote and local==remote.split()[0],'Remote tag mismatch')
    for name,content in data.items():
        actual=subprocess.check_output(['git','show',TAG+':'+name],cwd=WORK)
        need(actual==content,'Tag content differs from package: '+name)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(['gh','release','download',TAG,'--repo',REPO,'--pattern',ZIP.name,'--dir',td],check=True)
        asset_hash=digest((Path(td)/ZIP.name).read_bytes())
        need(asset_hash==expected_hash(),'Published asset checksum mismatch')
    receipt=dict(repository=REPO,repository_private=True,tag=TAG,status='GITHUB_RELEASE_VERIFIED',is_draft=False,is_prerelease=False,release_url=release['url'],published_at=release['publishedAt'],commit_sha=local,remote_tag_verified=True,asset_filename=ZIP.name,asset_sha256=asset_hash,downloaded_asset_verified=True,verified_at=datetime.now(timezone.utc).isoformat())
    path=DOWNLOADS/'phase3_github_publication_receipt.json'; path.write_text(json.dumps(receipt,indent=2)+'\n')
    print('[PASS] Remote release, tag content and downloaded asset verified')
    print('Upload to 65B.6:',path)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','verify'])
    args=parser.parse_args()
    (prepare if args.action=='prepare' else verify)()
