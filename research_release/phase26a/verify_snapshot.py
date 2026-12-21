from pathlib import Path,PurePosixPath
import json,hashlib,sys
root=Path(__file__).resolve().parent
m=json.loads((root/'manifest.json').read_text())
expected={i['path']:i for i in m['files']}
if len(expected)!=len(m['files']):raise SystemExit('Duplicate manifest paths')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,item in expected.items():
 p=PurePosixPath(name)
 if p.is_absolute() or '..' in p.parts or chr(92) in name:raise SystemExit('Unsafe path')
 f=root/name
 if f.is_symlink() or not f.resolve().is_relative_to(root) or not f.is_file():raise SystemExit('Missing/unsafe file: '+name)
 if f.stat().st_size!=item['size'] or sha(f)!=item['packaged_sha256']:raise SystemExit('Changed file: '+name)
 if f.suffix=='.ipynb':
  n=json.loads(f.read_text())
  if any(c.get('outputs') or c.get('execution_count') is not None or c.get('attachments') for c in n['cells']):raise SystemExit('Notebook not sanitized: '+name)
  if item.get('redacted_review') and (not n['metadata'].get('private_review_redacted') or any(c['cell_type']=='code' for c in n['cells'])):raise SystemExit('Redacted copy not inert: '+name)
actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and not any(x in {'.git','__pycache__','.ipynb_checkpoints'} for x in p.relative_to(root).parts)}
if actual!=set(expected)|{'manifest.json'}:raise SystemExit('Unexpected or missing files: '+str(sorted(actual.symmetric_difference(set(expected)|{'manifest.json'}))))
print('Integrity verified:',len(expected),'files')
print('Review status:',m['review_status'])
print('Missing phases:',m['missing_phases'])
print('Excluded entries:',len(m['excluded']))
print('Manual privacy and Git review STILL required.')
