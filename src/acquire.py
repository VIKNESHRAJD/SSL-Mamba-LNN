"""Download selected official files with curl, verify metadata, and extract safely."""
import argparse
import csv
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path


def manifest():
    with Path('configs/archive_manifest.csv').open(newline='') as f:
        return {r['name']:r for r in csv.DictReader(f)}


def verify(path, row):
    if path.stat().st_size != int(row['bytes']):
        raise ValueError(f'{path}: incorrect byte count')
    with path.open('rb') as f:
        actual=hashlib.file_digest(f,'md5').hexdigest()
    if actual != row['md5']:
        raise ValueError(f'{path}: MD5 mismatch; do not use this file')


def safe_extract(path, dest):
    if dest.exists():
        raise FileExistsError(f'{dest} exists; review before extracting again')
    temp=dest.with_name(dest.name+'.partial')
    if temp.exists():
        raise FileExistsError(f'{temp} exists; review incomplete extraction')
    temp.mkdir(parents=True)
    seen=set()
    try:
        with tarfile.open(path,'r|bz2') as archive:
            for m in archive:
                name=Path(m.name)
                if name.is_absolute() or '..' in name.parts or not (m.isfile() or m.isdir()):
                    raise ValueError(f'Unsafe archive member: {m.name}')
                if name in seen and m.isfile():
                    raise ValueError(f'Duplicate member: {m.name}')
                seen.add(name)
                if m.isfile() and m.size>shutil.disk_usage(temp).free:
                    raise OSError('Insufficient disk space for next archive member')
                archive.extract(m,path=temp,filter='data')
        temp.rename(dest)
    except BaseException:
        print(f'Extraction incomplete; inspect {temp} before deleting or retrying.')
        raise


def main():
    rows=manifest(); p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('download','verify','extract'))
    p.add_argument('names',nargs='+',choices=sorted(rows)); a=p.parse_args()
    root=Path('data/archives'); root.mkdir(parents=True,exist_ok=True)
    for name in a.names:
        row=rows[name]; path=root/name
        if a.action=='download' and not path.exists():
            part=path.with_name(path.name+'.part')
            url='https://ndownloader.figshare.com/files/'+row['file_id']
            subprocess.run(['curl','--fail','--location','--retry','3','--continue-at','-','--output',str(part),url],check=True)
            verify(part,row); part.rename(path)
        verify(path,row); print(f'Verified size and MD5: {name}')
        if a.action=='extract':
            if not name.endswith('.tar.bz2'): raise ValueError('Not an archive')
            stem=name.removesuffix('.tar.bz2')
            dest=Path('data/answers/original') if stem=='answers' else Path('data/raw')/stem
            safe_extract(path,dest); print(f'Extracted: {dest}')

if __name__=='__main__':
    main()
