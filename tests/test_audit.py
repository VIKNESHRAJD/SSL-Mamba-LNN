import csv
from pathlib import Path
from src.audit import run, timestamp, registry, EVENT_FIELDS, COVERAGE_FIELDS
import pytest


def write(p,fields,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(fields); w.writerows(rows)


def setup(tmp):
    raw=tmp/'raw'; ans=tmp/'answers'; out=tmp/'reports'
    for r in ('r4.2','r5.2'):
        write(raw/r/'logon.csv',['id','date','user','pc','activity'],[['e1','01/02/2010 08:00:00','U1','P1','Logon'],['e2','01/02/2010 09:00:00','U2','P2','Logon']])
    write(ans/'events.csv',EVENT_FIELDS,[['r4.2','U1','s1','logon','e1','2010-01-02T08:00:00','answer.txt:1']])
    write(ans/'coverage.csv',COVERAGE_FIELDS,[['r4.2','complete','answer.txt','reviewed fixture']])
    return raw,ans,out


def test_exact_match_overlap_and_pending(tmp_path):
    raw,ans,out=setup(tmp_path)
    r=run(raw,ans,out,['r4.2','r5.2'])
    a,b=r['release_summaries']; assert a['matched_events']==1
    assert a['malicious_users_if_reviewed_complete']==1 and a['other_observed_users_if_reviewed_complete']==1
    assert b['status']=='blocked' and b['malicious_users_if_reviewed_complete'] is None
    assert r['pairwise_overlap'][0]['common_user_ids']==2
    assert r['pairwise_overlap'][0]['identical_file_hashes']
    assert not r['training_approved']


def test_mismatched_identity_blocks(tmp_path):
    raw,ans,out=setup(tmp_path)
    write(ans/'events.csv',EVENT_FIELDS,[['r4.2','U2','s1','logon','e1','2010-01-02T08:00:00','answer.txt:1']])
    a=run(raw,ans,out,['r4.2'])['release_summaries'][0]
    assert a['matched_events']==0 and a['status']=='blocked'


def test_duplicate_raw_event_blocks(tmp_path):
    raw,ans,out=setup(tmp_path)
    p=raw/'r4.2'/'logon.csv'
    with p.open('a') as f: f.write('e1,01/02/2010 08:00:00,U1,P1,Logon\n')
    assert run(raw,ans,out,['r4.2'])['release_summaries'][0]['status']=='blocked'


def test_bad_timestamp(tmp_path):
    raw,ans,out=setup(tmp_path)
    p=raw/'r4.2'/'logon.csv'
    with p.open('a') as f: f.write('e3,unknown,U2,P1,Logon\n')
    r=run(raw,ans,out,['r4.2']); assert r['files'][0]['invalid_times']==1
    assert r['release_summaries'][0]['status']=='blocked'


def test_missing_release(tmp_path):
    raw,ans,out=setup(tmp_path)
    assert run(raw,ans,out,['r1'])['release_summaries'][0]['status']=='blocked'


def test_duplicate_answer(tmp_path):
    raw,ans,out=setup(tmp_path)
    with (ans/'events.csv').open('a') as f: f.write('r4.2,U1,s1,logon,e1,2010-01-02T08:00:00,answer.txt:1\n')
    with pytest.raises(ValueError): registry(ans)


def test_timestamp_rejects_unknown():
    with pytest.raises(ValueError): timestamp('02-01-10')


def test_exact_history_fingerprints(tmp_path):
    raw,ans,out=setup(tmp_path)
    r=run(raw,ans,out,['r4.2','r5.2'],fingerprint=True)
    assert r['pairwise_overlap'][0]['exact_history_fingerprints_shared']==2
