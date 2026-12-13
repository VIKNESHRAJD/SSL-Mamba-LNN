"""List archives and answer files; never extract automatically."""
import argparse
import tarfile
from pathlib import Path
from src.audit import sha256, json_write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,default=Path('data/archives'))
    p.add_argument('--answers',type=Path,default=Path('data/answers/original'))
    p.add_argument('--out',type=Path,default=Path('reports/archive_inventory.json'))
    p.add_argument('--members',action='store_true',help='Read entire tar stream (slow)')
    a=p.parse_args(); records=[]; failed=False
    for f in sorted(a.archives.glob('*.tar.bz2')):
        print(f'Hashing {f}',flush=True)
        record={'name':f.name,'bytes':f.stat().st_size,'sha256':sha256(f)}
        if a.members:
            try:
                with tarfile.open(f,'r|bz2') as t:
                    members=[]; total=0; suspicious=[]
                    for m in t:
                        total+=m.size
                        name=Path(m.name)
                        if name.is_absolute() or '..' in name.parts or not (m.isfile() or m.isdir()):
                            suspicious.append(m.name)
                        members.append({'name':m.name,'size':m.size})
                    record.update(members=members,uncompressed_bytes=total,suspicious_members=suspicious)
                    failed |= bool(suspicious)
            except (OSError,tarfile.TarError) as e:
                record['error']=str(e); failed=True
        records.append(record)
    answers=[{'path':f.relative_to(a.answers).as_posix(),'bytes':f.stat().st_size,'sha256':sha256(f)} for f in sorted(a.answers.rglob('*')) if f.is_file()]
    json_write(a.out,{'archives':records,'original_answer_files':answers,'member_scan_requested':a.members})
    return 2 if failed or not records else 0

if __name__=='__main__':
    raise SystemExit(main())
