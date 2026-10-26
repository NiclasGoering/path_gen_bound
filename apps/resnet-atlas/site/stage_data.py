"""Stage precisely the audited web assets pinned by data-assets.json."""
import argparse,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--destination',required=True,type=Path);p.add_argument('--inventory',default='data-assets.json',type=Path);a=p.parse_args()
inventory=json.loads(a.inventory.read_text());a.destination.mkdir(parents=True,exist_ok=True)
for record in inventory['files']:
    relative=Path(record['path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe asset path')
    src=a.source/relative;dst=a.destination/relative
    if src.stat().st_size!=record['bytes'] or hashlib.sha256(src.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Asset hash mismatch: '+str(relative))
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and dst.stat().st_size==record['bytes'] and hashlib.sha256(dst.read_bytes()).hexdigest()==record['sha256']:continue
    shutil.copyfile(src,dst)
print('Verified and staged',len(inventory['files']),'audited assets')
