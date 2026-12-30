# Store the final message of every finished run: collect.py <log_name>=<target_md> ...
import json,sys
S='/tmp/claude-1000/s/583469538715/scratchpad/panel/'
for a in sys.argv[1:]:
    r,t=a.split('=',1); res=None
    for l in open(S+f'logs/{r}.jsonl'):
        try: d=json.loads(l)
        except: continue
        if d.get('type')=='result': res=d
    if res: open(t,'w').write(res['result']); print(r,'saved',len(res['result']),'chars | session',res.get('session_id'),'|',res.get('subtype'),'| %.0f s'%(res.get('duration_ms',0)/1000))
    else: print(r,'running')
