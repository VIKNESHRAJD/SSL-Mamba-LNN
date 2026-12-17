"""Phase 1 screening for cross-release logon-history overlap.
Standard library only. No annotation labels are used in comparisons.
"""
import bz2
import csv
import hashlib
import itertools
import json
import shutil
import sqlite3
import tarfile
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

POLICY = {'version': 1, 'window_days': 7, 'min_active_days': 4,
          'min_events': 12, 'coarse_seconds': 300,
          'anchor': 'observed activity day', 'require_full_release_window': True,
          'features': 'relative day, time of day, normalized activity; no identifiers or workstation'}


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _atomic_copy(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + '.partial')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    tmp.replace(path)


def _daily_signature(events, seconds):
    tokens = sorted((t // seconds, action) for t, action in events)
    return _sha(json.dumps(tokens, separators=(',', ':')))


def _windows(user, daily, first_day, last_day):
    # Empty days are explicitly represented; no window extends beyond observed release bounds.
    for start in sorted(daily):
        if start < first_day or start + timedelta(days=6) > last_day:
            continue
        days = [daily.get(start + timedelta(days=i)) for i in range(7)]
        active = sum(x is not None for x in days)
        n = sum(x[2] for x in days if x is not None)
        if active < POLICY['min_active_days'] or n < POLICY['min_events']:
            continue
        exact = _sha('|'.join(x[0] if x else '-' for x in days))
        coarse = _sha('|'.join(x[1] if x else '-' for x in days))
        yield (user, start.isoformat(), exact, coarse, active, n)


def _read_meta(db):
    with sqlite3.connect(db) as c:
        return json.loads(c.execute('SELECT value FROM metadata').fetchone()[0])


def build_logon_index(release, data_dir, report_dir, cache_dir):
    data_dir, report_dir, cache_dir = map(Path, (data_dir, report_dir, cache_dir))
    cache_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f'{release}_release_audit.json'
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if not report.get('scan_completed'):
        raise ValueError(f'{release}: earlier audit not completed')
    logs = [f for f in report['files'] if f.get('modality') == 'logon' and f.get('status') == 'SCANNED']
    if len(logs) != 1:
        raise ValueError(f'{release}: expected one audited logon file, found {len(logs)}')
    log = logs[0]
    source = data_dir / f'{release}.tar.bz2'
    stat = source.stat()
    identity = {'release': release, 'policy': POLICY,
                'report_sha256': hashlib.sha256(report_bytes).hexdigest(),
                'archive_sha256_from_prior_audit': report.get('sha256'),
                'archive_bytes': stat.st_size, 'archive_mtime_ns': stat.st_mtime_ns,
                'member': log['filename'], 'expected_rows': log['total_rows']}
    dest = cache_dir / f'{release}_logon_index.sqlite'
    if dest.exists():
        try:
            meta = _read_meta(dest)
            if meta['identity'] == identity:
                print(f'{release}: using completed index', flush=True)
                return meta
        except (sqlite3.Error, KeyError, ValueError, TypeError):
            pass
        print(f'{release}: cache incompatible; rebuilding', flush=True)
    with tempfile.TemporaryDirectory(prefix='cert-logon-') as tmp:
        db = Path(tmp) / 'index.sqlite'
        c = sqlite3.connect(db)
        try:
            c.execute('PRAGMA temp_store=FILE')
            c.execute('PRAGMA cache_size=-32768')
            c.executescript('''CREATE TABLE events(event_id TEXT NOT NULL, account TEXT NOT NULL,
                stamp TEXT NOT NULL, action TEXT NOT NULL);
                CREATE TABLE windows(account TEXT NOT NULL, start_day TEXT NOT NULL,
                exact_hash TEXT NOT NULL, coarse_hash TEXT NOT NULL, active_days INTEGER, event_count INTEGER);
                CREATE TABLE metadata(value TEXT NOT NULL);''')
            total = 0
            batch = []
            found = False
            print(f'{release}: streaming to {log["filename"]}', flush=True)
            with bz2.BZ2File(source, 'rb') as decompressed:
                with tarfile.open(fileobj=decompressed, mode='r|', bufsize=1024*1024) as archive:
                    for member in archive:
                        if not member.isfile() or member.name != log['filename']:
                            continue
                        found = True
                        with archive.extractfile(member) as stream:
                            first = stream.readline().decode('utf-8-sig')
                            reader = csv.reader(itertools.chain([first], (line.decode('utf-8') for line in stream)), strict=True)
                            header = [x.strip().lower() for x in next(reader)]
                            if len(header) != len(set(header)) or not {'id','date','user','activity'}.issubset(header):
                                raise ValueError(f'{release}: unsupported logon header {header}')
                            ix = [header.index(x) for x in ('id','date','user','activity')]
                            for row in reader:
                                total += 1
                                if len(row) != len(header):
                                    raise ValueError(f'{release}: malformed logon row {total}')
                                eid, stamp, account, action = (row[i].strip() for i in ix)
                                if not eid or not account or not action:
                                    raise ValueError(f'{release}: missing logon value at row {total}')
                                dt = datetime.strptime(stamp, '%m/%d/%Y %H:%M:%S')
                                batch.append((eid, account, dt.isoformat(sep=' '), action.lower()))
                                if len(batch) >= 25000:
                                    c.executemany('INSERT INTO events VALUES (?,?,?,?)', batch)
                                    batch.clear()
                                if total % 500000 == 0:
                                    print(f'{release}: {total:,} logon rows', flush=True)
                        break  # Do not scan remaining archive members.
            if not found or not total or total != log['total_rows']:
                raise ValueError(f'{release}: logon count mismatch: {total} vs {log["total_rows"]}')
            if batch:
                c.executemany('INSERT INTO events VALUES (?,?,?,?)', batch)
            c.commit()
            print(f'{release}: indexing and generating seven-day fingerprints', flush=True)
            c.execute('CREATE INDEX events_id ON events(event_id)')
            lo, hi, accounts = c.execute('SELECT min(stamp), max(stamp), count(DISTINCT account) FROM events').fetchone()
            first_day, last_day = datetime.fromisoformat(lo).date(), datetime.fromisoformat(hi).date()
            cursor = c.execute('SELECT account, stamp, action FROM events ORDER BY account, stamp, action')
            n_windows = 0
            for account, group in itertools.groupby(cursor, key=lambda r: r[0]):
                days = defaultdict(list)
                for _, stamp, action in group:
                    dt = datetime.fromisoformat(stamp)
                    t = dt.hour*3600 + dt.minute*60 + dt.second
                    days[dt.date()].append((t, action))
                daily = {d: (_daily_signature(es, 1), _daily_signature(es, POLICY['coarse_seconds']), len(es)) for d, es in days.items()}
                rows = list(_windows(account, daily, first_day, last_day))
                c.executemany('INSERT INTO windows VALUES (?,?,?,?,?,?)', rows)
                n_windows += len(rows)
            c.execute('CREATE INDEX windows_exact ON windows(exact_hash)')
            c.execute('CREATE INDEX windows_coarse ON windows(coarse_hash)')
            meta = {'identity': identity, 'release': release, 'logon_rows': total,
                    'distinct_event_ids': c.execute('SELECT count(DISTINCT event_id) FROM events').fetchone()[0],
                    'accounts': accounts, 'first_timestamp': lo, 'last_timestamp': hi,
                    'eligible_windows': n_windows,
                    'accounts_with_eligible_windows': c.execute('SELECT count(DISTINCT account) FROM windows').fetchone()[0],
                    'complete': True}
            c.execute('INSERT INTO metadata VALUES (?)', (json.dumps(meta),))
            c.commit()
            if c.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('SQLite integrity check failed')
        finally:
            c.close()
        _atomic_copy(db, dest)
    _atomic_json(cache_dir / f'{release}_logon_index_summary.json', meta)
    print(f'{release}: saved {total:,} logons; {n_windows:,} windows', flush=True)
    return meta


def compare_logon_indices(releases, cache_dir, report_dir):
    cache_dir, report_dir = Path(cache_dir), Path(report_dir)
    reports, examples = [], []
    # Copy one completed release at a time; compare on local disk rather than Drive SQLite.
    with tempfile.TemporaryDirectory(prefix='cert-compare-') as tmp:
        local = {}
        for r in releases:
            src = cache_dir / f'{r}_logon_index.sqlite'
            local[r] = Path(tmp) / src.name
            shutil.copyfile(src, local[r])
            meta = _read_meta(local[r])
            if not meta.get('complete') or meta['release'] != r or meta['identity']['policy'] != POLICY:
                raise ValueError(f'{r}: incomplete or incompatible index')
        for a,b in itertools.combinations(releases,2):
            print(f'Comparing {a} / {b}', flush=True)
            with sqlite3.connect(':memory:') as c:
                c.execute('PRAGMA temp_store=FILE')
                c.execute('ATTACH DATABASE ? AS a', (str(local[a]),))
                c.execute('ATTACH DATABASE ? AS b', (str(local[b]),))
                row = {'release_a': a, 'release_b': b}
                row['shared_logon_event_ids'] = c.execute('SELECT count(*) FROM (SELECT event_id FROM a.events INTERSECT SELECT event_id FROM b.events)').fetchone()[0]
                for kind in ('exact', 'coarse'):
                    h = kind+'_hash'
                    row[kind+'_shared_signatures'] = c.execute(f'SELECT count(*) FROM (SELECT {h} FROM a.windows INTERSECT SELECT {h} FROM b.windows)').fetchone()[0]
                    for x,y in [('a','b'),('b','a')]:
                        n, users = c.execute(f'SELECT count(*), count(DISTINCT w.account) FROM {x}.windows w WHERE EXISTS (SELECT 1 FROM {y}.windows z WHERE z.{h}=w.{h})').fetchone()
                        row[f'{kind}_matching_windows_{x}'] = n
                        row[f'{kind}_affected_accounts_{x}'] = users
                    # At most one representative window on each side per signature; bounded output.
                    query = f'''WITH common AS (SELECT {h} FROM a.windows INTERSECT SELECT {h} FROM b.windows LIMIT 20)
                        SELECT common.{h},
                        (SELECT account || '|' || start_day FROM a.windows w WHERE w.{h}=common.{h} ORDER BY account,start_day LIMIT 1),
                        (SELECT account || '|' || start_day FROM b.windows w WHERE w.{h}=common.{h} ORDER BY account,start_day LIMIT 1)
                        FROM common'''
                    for sig, left, right in c.execute(query):
                        ua, da = left.rsplit('|',1); ub, db = right.rsplit('|',1)
                        examples.append({'release_a':a,'release_b':b,'kind':kind,'signature':sig,
                                         'account_a':ua,'day_a':da,'account_b':ub,'day_b':db})
                reports.append(row)
    _atomic_json(report_dir/'logon_behavior_overlap.json', {'policy':POLICY,'releases':list(releases),'pairs':reports,'examples':examples})
    return reports, examples
