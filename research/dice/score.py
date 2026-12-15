"""Offline referee. Never imported in train.py. Run with -B."""
from pathlib import Path
import numpy as np
import csv, hashlib, sys
from evalgame import gap, value
D=Path(__file__).resolve().parent
def curve(y,a,H,events=240):
    S=y.mean(1); rho=np.cumprod(1-a[::-1])[::-1]
    v=np.cumsum(2*a[::-1])[::-1]
    L=np.log(2*events/.05)
    data={}
    for k in (1,2,4,8):
        sub=slice(-k,None)
        lo=S[sub].mean()-np.sqrt(2*L/(8192*k))
        div=np.mean(1/rho[sub])
        r=dict(drift=lo-v[-k],average=lo-2*(1-rho[sub]).mean(),free=(lo+1)/div-1,exact=(lo+H)/div-H)
        if k==1:
            data.update({'last_'+key:float(item) for key,item in r.items()})
        for key,item in r.items():
            if key not in data or item>data[key]:
                data[key]=float(item)
                data['k_'+key]=k
        if k==8: data['pooled']=float(lo)
    return data
def score(seed,full=True):
    plus=seed>=9200
    names=('tuned','counts','em') if plus else ('public','tuned')
    events=480 if plus else 240
    if full: from evalgame import gap_mix
    with np.load(D/('followup' if plus else 'raw')/f'{seed}.npz') as f:
        d=dict(f)
    targets={}
    for name in (*names,'uniform'):
        def get(k): return d[name+'_'+k]
        x,y,a,w,Y=[get(k) for k in ('x','y','a','w','Y')]
        assert np.all(abs(Y)==1) and np.array_equal(a,np.where(Y.mean(1)>.15,.2,.005))
        weights=np.array([1.])
        for aa in a: weights=np.r_[weights*(1-aa),aa]
        assert np.allclose(w,weights)
        targets[name]=(x,y,w,gap_mix(x,y,w) if full else 1.)
    for i,name in enumerate(names):
        def get(k): return d[name+'_'+k]
        p,q,Y,a,F=[get(k) for k in ('p','q','Y','a','holdout')]
        assert np.all(abs(F)==1) and len(F)==32768
        assert [hashlib.sha256(t.tobytes()).hexdigest() for t in (p,q)]==list(d['commit'][2*i:2*i+2])
        H=gap(p,q)
        r=dict(seed=seed,policy=name,H=H,fast=int((a>.1).sum()),last_a=a[-1])
        for label,(x,y,w,delta) in targets.items():
            gains=np.array([value(p,u)-value(v,q) for v,u in zip(x,y)])
            assert min(gains)>=-H-1e-9
            r['G_'+label]=w@gains
            r['gap_'+label]=delta
            assert r['G_'+label] <= delta+1e-8
            if label==name:
                g=gains[0]; logs=[]
                for b in range(8):
                    logs.append(g)
                    g=(1-a[b])*g+a[b]*gains[b+1]
                assert abs(g-r['G_'+label])<1e-10
                r.update(start=gains[0],G=g,avg=np.mean(logs),sample=Y.mean(),frozen_score=F.mean(),delta=delta)
        r.update(curve(Y,a,H,events))
        r.update(fresh=F.mean()-np.sqrt(2*np.log(2*events/.05)/len(F)))
        yield r
def save(rows,f):
    with f.open('w',newline='',encoding='UTF-8') as h:
        c=csv.DictWriter(h,fieldnames=list(rows[0]))
        c.writeheader();c.writerows(rows)
def summary(rows):
    for name in (['tuned','counts','em','both'] if rows[0]['seed']>=9200 else ['public','tuned','both']):
        sub=[r for r in rows if name in (r['policy'],'both')]
        def v(key): return np.array([r[key] for r in sub])
        print(name,'n',len(sub),'means',[(key,round(float(v(key).mean()),4)) for key in 'H fast last_a start avg G G_uniform G_tuned delta'.split()])
        print('eligible',sum(v('G')>.03),'fast last',sum(v('last_a')>.1),'nonconstant',sum((v('fast')>0)&(v('fast')<8)))
        print('method: certs / false positives / violations / mean slack')
        for key in 'drift average free exact last_drift last_average last_free last_exact pooled fresh'.split():
            print(key,sum(v(key)>.03),sum((v(key)>.03)&(v('G')<=.03)),sum(v(key)>v('G')),round(float((v('G')-v(key)).mean()),5))
        print('winners',[(k,sum(v('k_exact')==k)) for k in (1,2,4,8)])
if __name__=='__main__':
    full='--quick' not in sys.argv
    plus='--followup' in sys.argv
    seeds=range(9200,9232) if plus else range(9100,9124)
    if '--part' in sys.argv:
        n=int(sys.argv[sys.argv.index('--part')+1])
        seeds=seeds[n::4]
    table=[r for i in seeds for r in score(i,full)]
    summary(table)
    if full: save(table,D/(('followup' if plus else 'results')+(str(n) if '--part' in sys.argv else '')+'.csv'))
