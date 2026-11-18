#!/usr/bin/env python
"""Download only completed paper-refresh results, with hashes and no archive extraction.

Every transfer is retained in its own empty directory; fetched data is never executed or used
as an import directory. Existing mirror files are replaced only if they still match our index.
Run with python -I. Checkpoints, caches and unfinished outputs are not downloaded.
"""
from __future__ import annotations
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REL = 'outputs/IMUHOI++/RNN_cano/paper_newfull_20261113'
REMOTE_SCRIPT = r'''
import base64,hashlib,json
from pathlib import Path
C=Path('/workspace/IMUHOI/outputs/IMUHOI++/RNN_cano/paper_newfull_20261113')
request=json.loads(__REQUEST__)
paths=set()
verified=[]
kind=request['kind']
for group in ('cross','sensitivity'):
 if kind not in ('all',group): continue
 pattern='cross/*.done' if group=='cross' else 'sensitivity/runs/*.done'
 for marker in sorted(C.glob(pattern)):
  proof=json.loads(marker.read_text())
  if proof.get('passed') is not True: continue
  stem=marker.with_suffix('')
  required=[marker,stem.with_suffix('.json'),stem.with_name(stem.name+'_records.json'),
            stem.with_name(stem.name+'_verification.json')]
  if group=='sensitivity':  # the [A3] lines report the injected error (flipped frames, vanished segments)
   required.append(stem.with_suffix('.log'))
  if not all(p.is_file() for p in required): raise RuntimeError('Incomplete verified artifact: '+str(marker))
  paths.update(required); verified.append(str(marker.relative_to(C)))
if kind in ('all','plugin'):
 for manifest in sorted(C.glob('train/plugin_*/experiment_manifest.json')):
  data=json.loads(manifest.read_text())
  if data.get('status') != 'complete': continue
  ds=data['dataset']; pipeline=manifest.parent/'v2c_lg_static_biclose'
  required=[manifest,pipeline/'config.yaml']
  for tag in ('best','final'):
   required += [pipeline/f'eval_{ds}_{tag}.json',pipeline/f'eval_{ds}_{tag}_records.json']
  if not all(p.is_file() for p in required): raise RuntimeError('Incomplete trained row: '+str(manifest))
  paths.update(required); verified.append(str(manifest.relative_to(C)))
files={}; total=0; remaining=False
for p in sorted(paths):
 rel=str(p.relative_to(C))
 p.resolve().relative_to(C.resolve())
 if p.is_symlink(): raise RuntimeError('Unexpected symlink: '+rel)
 content=p.read_bytes(); digest=hashlib.sha256(content).hexdigest()
 if request['known'].get(rel)==digest: continue
 if total+len(content)>100*1024*1024:
  remaining=True; continue
 files[rel]={'sha256':digest,'content_b64':base64.b64encode(content).decode('ascii')}
 total+=len(content)
print(json.dumps({'files':files,'verified':verified,'remaining':remaining,'bytes':total}))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=('all','cross','sensitivity','plugin'),default='all')
    args=p.parse_args()
    campaign=ROOT/REL
    mirror=campaign/'server_results'
    mirror.mkdir(parents=True,exist_ok=True)
    index_path=mirror/'file_hashes.json'
    index=json.loads(index_path.read_text()) if index_path.exists() else {}
    request=json.dumps({'kind':args.kind,'known':index})
    code=REMOTE_SCRIPT.replace('__REQUEST__',repr(request))
    command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o',
             'ControlPath=/home/l/.ssh/imuhoi-paper-%C','llz@202.120.59.70',
             'docker exec -i mmzhou_imuhoi /workspace/envs/IMUHOI/bin/python -I -']
    result=subprocess.run(command,input=code,text=True,capture_output=True,timeout=180)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f'ssh exit {result.returncode}')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    transfer=campaign/'transfers'/stamp
    transfer.mkdir(parents=True,exist_ok=False)
    (transfer/'bundle.json').write_text(result.stdout)
    bundle=json.loads(result.stdout)
    for relative,entry in bundle['files'].items():
        path=PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts or not relative.startswith(('cross/','sensitivity/runs/','train/plugin_')):
            raise ValueError(f'Unexpected downloaded path: {relative}')
        content=base64.b64decode(entry['content_b64'],validate=True)
        if hashlib.sha256(content).hexdigest()!=entry['sha256']:
            raise ValueError(f'Transfer checksum mismatch: {relative}')
        # All allowed payloads are text JSON/YAML; parse JSON before installing it.
        if path.suffix in ('.json','.done'): json.loads(content.decode('utf-8'))
        dest=mirror/Path(*path.parts)
        dest.resolve().relative_to(mirror.resolve())
        if dest.exists():
            old=hashlib.sha256(dest.read_bytes()).hexdigest()
            if old!=index.get(relative):
                raise RuntimeError(f'Mirror was edited externally; refusing overwrite: {dest}')
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_name(dest.name+'.incoming'); tmp.write_bytes(content); tmp.replace(dest)
        index[relative]=entry['sha256']
    tmp=index_path.with_suffix('.tmp'); tmp.write_text(json.dumps(index,indent=2)+'\n'); tmp.replace(index_path)
    (mirror/'last_transfer.json').write_text(json.dumps({'at':stamp,'kind':args.kind,
        'files_received':len(bundle['files']),'bytes_received':bundle['bytes'],
        'verified_tasks':bundle['verified'],'remaining':bundle['remaining']},indent=2)+'\n')
    print(f"Fetched {len(bundle['files'])} files / {bundle['bytes']/1024/1024:.2f} MiB; "
          f"verified tasks available: {len(bundle['verified'])}; more: {bundle['remaining']}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
