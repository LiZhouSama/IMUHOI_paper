import json
f=json.load(open('frames.json')); r=json.load(open('ratings.json')); ok=True
for t,n in f.items():
    m=[x for x in n if x not in r.get(t,{})]; b=[x for x,e in r.get(t,{}).items() if e.get('rating') not in ('good','fair','bad','unclear')]
    if m or b: ok=False; print(t,'missing',m[:10],'invalid',b[:10])
print('OK' if ok else 'NOT OK')
