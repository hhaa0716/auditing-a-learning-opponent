import csv
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/'followup.csv').open()))
def col(method,key):
    k=sorted((int(r['seed']),float(r[key])) for r in rows if r['policy']==method)
    assert [s for s,v in k]==list(range(9200,9232))
    return np.array([v for s,v in k])
rng=np.random.default_rng(1235)
ix=rng.integers(0,32,(20000,32))
def show(tag,x):
    print(tag,round(x.mean(),5),np.quantile(x[ix].mean(axis=1),[.025,.975]).round(5))
for m in ('tuned','counts','em'):
    diff=col(m,'G')-col(m,'G_uniform')
    show(m+' effect',diff);show(m+' absolute',abs(diff))
    print('decrease',sum(diff<0))
for m in ['counts','tuned']:
    for k in ['G_uniform','G','start']:
        show('em - '+m+' '+k,col('em',k)-col(m,k))
for k in ['exact','last_exact','drift','average','free','fresh','G']:
    z=sum((col(m,k)>.03).astype(float) for m in ('tuned','counts','em'))
    show(k,z/3)
    if k!='exact':
        show('exact minus '+k,(sum((col(m,'exact')>.03).astype(float) for m in ('tuned','counts','em'))-z)/3)
for a in [.005,.2]:
    s=[r for r in rows if float(r['last_a'])==a]
    print('last',a,len(s),[sum(float(r[k])>.03 for r in s) for k in ['G','drift','last_exact','exact','fresh']])
print('replayed games, excluding independent QA replays',24*(2*48*4096+16*8192+3*8*8192+2*32768),32*(2*48*4096+16*8192+4*8*8192+3*32768))
