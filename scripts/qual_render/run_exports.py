#!/usr/bin/env python3
"""Run all exports serially, checking each group before continuing.
Usage: python scripts/qual_render/run_exports.py
Logs and resumable complete groups stay under outputs/qualitative_20261117.
"""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/qualitative_20261117'
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import candidates, METHODS


def main():
    rows=candidates()
    for ds in dict.fromkeys(r['dataset'] for r in rows):
        for method in METHODS:
            selected=[r for r in rows if r['dataset']==ds]
            complete=all((OUT/'predictions'/ds/r['seq_name']/f'{method}.pt').exists() for r in selected)
            for script in (['verify_predictions.py'] if complete else ['export_predictions.py','verify_predictions.py']):
                log=OUT/'logs'/f'{ds}_{method}_{script[:-3]}.log'
                print(ds,method,script,flush=True)
                with log.open('w') as stream:
                    result=subprocess.run([sys.executable,str(ROOT/'scripts/qual_render'/script),'--dataset',ds,'--method',method],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode and script=='export_predictions.py':
                    print(f'STOP: method export failed: {log} exit {result.returncode}',flush=True)
                    return result.returncode
                if result.returncode:
                    import json
                    verification=json.loads((OUT/f'verify_{ds}_{method}.json').read_text())
                    records=verification['results']
                    protocol_errors=[r for r in records if 'Protocol error' in r.get('error','')]
                    large_mean_errors=sum(any(c['difference_cm']>1 for c in r.get('comparisons',[]) if 'maximum_frame_difference' not in c['metric']) for r in records)
                    if protocol_errors or large_mean_errors>=3:
                        print(f'STOP: evident protocol mismatch: {log}',flush=True)
                        return 3
                    print(f'Flag failed items and continue: {log}',flush=True)
    subprocess.call([sys.executable,str(ROOT/'scripts/qual_render/verify_predictions.py')],cwd=ROOT)
    return 0


if __name__=='__main__':raise SystemExit(main())
