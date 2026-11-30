#!/usr/bin/env python3
"""Run all exports serially, checking each group before continuing.
Usage: python scripts/qual_render/run_exports.py
Logs and resumable complete groups stay under outputs/qualitative_20261117.

2026-11-29 rebuild (other output root and candidate list through QUAL_OUT / QUAL_CANDIDATES, see common.py):
 python scripts/qual_render/run_exports.py --spec-root outputs/IMUHOI++/RNN_cano/paper_hpfix_20261118/specs \
     --policy seqmean --gt-reference-root outputs/qualitative_20261117
A group whose prediction files all exist is only verified, so exports copied from an earlier root are reused.
With --policy seqmean a failed item is recorded and skipped; only a failed export stops the queue.
"""
from pathlib import Path
import argparse
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import candidates, METHODS, OUT


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets',nargs='+');p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--spec-root',help='passed to export_predictions.py (ours/imuhoi run the current main-table command)')
    p.add_argument('--policy',choices=['final','seqmean'],default='final',help='passed to verify_predictions.py')
    p.add_argument('--gt-reference-root',help='passed to verify_predictions.py (seqmean)')
    a=p.parse_args()
    export_args=['--spec-root',a.spec_root] if a.spec_root else []
    verify_args=(['--policy',a.policy] if a.policy!='final' else [])+(['--gt-reference-root',a.gt_reference_root] if a.gt_reference_root else [])
    (OUT/'logs').mkdir(parents=True,exist_ok=True)
    rows=candidates()
    for ds in dict.fromkeys(r['dataset'] for r in rows):
        if a.datasets and ds not in a.datasets:continue
        for method in a.methods:
            selected=[r for r in rows if r['dataset']==ds]
            complete=all((OUT/'predictions'/ds/r['seq_name']/f'{method}.pt').exists() for r in selected)
            for script in (['verify_predictions.py'] if complete else ['export_predictions.py','verify_predictions.py']):
                log=OUT/'logs'/f'{ds}_{method}_{script[:-3]}.log'
                print(ds,method,script,flush=True)
                with log.open('w') as stream:
                    result=subprocess.run([sys.executable,str(ROOT/'scripts/qual_render'/script),'--dataset',ds,'--method',method]+(export_args if script=='export_predictions.py' else verify_args),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode and script=='export_predictions.py':
                    print(f'STOP: method export failed: {log} exit {result.returncode}',flush=True)
                    return result.returncode
                if result.returncode and a.policy=='seqmean':
                    print(f'Flag failed items and continue: {log}',flush=True)
                elif result.returncode:
                    import json
                    verification=json.loads((OUT/f'verify_{ds}_{method}.json').read_text())
                    records=verification['results']
                    protocol_errors=[r for r in records if 'Protocol error' in r.get('error','')]
                    large_mean_errors=sum(any(c['difference_cm']>1 for c in r.get('comparisons',[]) if 'maximum_frame_difference' not in c['metric']) for r in records)
                    if protocol_errors or large_mean_errors>=3:
                        print(f'STOP: evident protocol mismatch: {log}',flush=True)
                        return 3
                    print(f'Flag failed items and continue: {log}',flush=True)
    subprocess.call([sys.executable,str(ROOT/'scripts/qual_render/verify_predictions.py')]+verify_args,cwd=ROOT)
    return 0


if __name__=='__main__':raise SystemExit(main())
