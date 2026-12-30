# List what each reviewer opened: files outside /tmp/review, and every web query / URL.
import json,sys,re
S='/tmp/claude-1000/s/583469538715/scratchpad/panel/logs/'
for r in sys.argv[1:]:
    q=[];u=[];out=[];n={}
    try: lines=open(S+r+'.jsonl')
    except FileNotFoundError: print(r,'no log'); continue
    for l in lines:
        try: d=json.loads(l)
        except: continue
        if d.get('type')!='assistant': continue
        for c in d['message'].get('content',[]):
            if c.get('type')!='tool_use': continue
            n[c['name']]=n.get(c['name'],0)+1; i=c['input']
            if c['name']=='WebSearch': q.append(i.get('query'))
            elif c['name']=='WebFetch': u.append(i.get('url'))
            else:
                t=json.dumps(i)
                for p in re.findall(r'(?<![\w.])/(?:mnt|home|etc|root|var|opt|tmp)[\w./+-]*',t):
                    if not p.startswith('/tmp/review'): out.append((c['name'],p))
    print('=====',r,n); print(' outside:',sorted(set(out)))
    for x in q: print('  Q:',x)
    for x in u: print('  U:',x)
