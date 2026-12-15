"""Fresh paired experiments. See DESIGN.md. No hidden-policy readout to challenger."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import scipy
import torch
from torch import nn
from game import Bids

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
L = 8192
N = 10
METHODS = ["public","raw","fit3","fit12","robust","uniform"]
SPEEDS = [.005,.25]
BASE = 22400
TAU = .03
ALPHA = .05/(N*5*2*5)
C = np.sqrt(2*np.log(1/ALPHA)/L)


def taper(d):
    lo,hi = d.min(),d.min()+C
    for _ in range(60):
        mid=(lo+hi)/2
        if np.linalg.norm(np.maximum(0.,mid-d)) < C: lo=mid
        else: hi=mid
    x=np.maximum(0.,hi-d)
    return x/x.sum()


def certify(a,H,ys,frozen):
    rho=(1-a)**np.arange(8,0,-1)
    d=2*(1-rho)
    v=taper(d)
    w=taper((H+TAU)*(1/rho-1))
    return dict(flat=ys.mean()-d.mean()-C/np.sqrt(8),
                generic=v@(ys-d)-C*np.linalg.norm(v),
                last=rho[-1]*(ys[-1]+H-C)-H,
                retain=(w@ys+H-C*np.linalg.norm(w))/(w@(1/rho))-H,
                frozen=frozen-C/2,
                naive=ys.mean()-C/np.sqrt(8),
                n_generic=int((v>0).sum()), n_retain=int((w>0).sum()))


def public_reference(g):
    regret = [np.zeros_like(a,dtype=float) for a in g.actions]
    avg = np.zeros(g.S)
    from game import normalize
    for i in range(1,2001):
        pi = [normalize(r) for r in regret]
        p = g.flow(pi)
        avg += i*p
        g.optimize(g.B@p,False,regret,pi)
    ref = avg/(2000*2001/2)
    g.check(ref)
    return ref


class Seat:
    def __init__(self,g):
        self.net = nn.Sequential(nn.Linear(9,64),nn.Tanh(),
                                 nn.Linear(64,64),nn.Tanh(),
                                 nn.Linear(64,64),nn.Tanh(),nn.Linear(64,6))
        self.opt = torch.optim.Adam(self.net.parameters(),lr=.0015)
        self.feat = torch.tensor(g.features,dtype=torch.float32)
        self.invalid = self.feat[:,:6]==0
        self.ids = [enc[:,None]*6+a for enc,a in zip(g.encoder,g.actions)]

    def logits(self):
        return self.net(self.feat).masked_fill(self.invalid,-1e4)

    def current(self,g):
        with torch.no_grad():
            probs = self.logits().double().softmax(dim=1).numpy().ravel()
        plan=g.flow([probs[i] for i in self.ids])
        return plan if g.ref is None else .8*g.ref+.2*plan

    def learn(self,g,seq,win):
        # Aggregate sums of sampled signed returns and visit counts. This is
        # algebraically the minibatch loss over the actual local trajectories.
        def aggregate(weights):
            counts=np.bincount(seq,weights=weights,minlength=g.S).astype(float)
            total=np.zeros(len(self.feat)*6)
            for t,h in g.backward(counts):
                total+=np.bincount(self.ids[t].ravel(),weights=h.ravel(),minlength=len(total))
            assert abs(total.sum()-5*weights.sum())<1e-8
            return torch.tensor(total.reshape(-1,6)/len(seq),dtype=torch.float32)
        y=aggregate(win.astype(float))
        visits=aggregate(np.ones(len(seq))).sum(1,keepdim=True)
        lp=self.logits().log_softmax(1)
        loss=-(lp*y).sum()+.008*(lp*lp.exp()*visits).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


def observe(g,rng,probes,dep,L=L):
    n=rng.binomial(L,.5)
    records=[]
    for p,y,count in zip(probes,dep,[n,L-n]):
        j,k,w=g.sample(rng,p,y,count)
        records.append((j,k,w))
    return records


def update(g,nets,records):
    for net,(_,k,w) in zip(nets,records):
        net.learn(g,k,-w)
    return [net.current(g) for net in nets]


def propose(g,hists):
    public=g.optimize(g.B@g.uniform)
    methods=[[public,public],[],[],[],[],[g.uniform,g.uniform]]
    for i in range(2):
        obs=hists[:,i].sum(0)
        methods[1].append(g.optimize((g.m/2)*(obs[:,2]-obs[:,0])/obs.sum()))
        methods[2].append(g.optimize(g.em(hists[-3:,i].sum(0))))
        score=g.em(obs)
        methods[3].append(g.optimize(score))
        methods[4].append(g.robust(score))
    for pair in methods:
        for x in pair:
            g.check(x)
    return methods


def train(g,seed):
    rng=np.random.default_rng([seed,0])
    nets=[Seat(g) for i in range(2)]
    dep=[n.current(g) for n in nets]
    for _ in range(96):
        j,k,w=g.sample(rng,*dep,L)
        nets[0].learn(g,j,w)
        nets[1].learn(g,k,-w)
        dep=[n.current(g) for n in nets]
    hist=np.zeros((12,2,g.S,3),dtype=np.int32)
    for t in range(12):
        records=observe(g,rng,[g.uniform]*2,dep)
        for i,(j,_,w) in enumerate(records):
            np.add.at(hist[t,i],(j,w+1),1)
        dep=update(g,nets,records)
    return nets,dep,hist


def wcounts(records):
    return np.stack([np.bincount(w+1,minlength=3) for _,_,w in records])


def signal(counts):
    return (counts[...,2]-counts[...,0]).sum(-1)/counts.sum((-1,-2))


def writecsv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def run(seed,out,g,save):
    start=time.monotonic()
    torch.manual_seed(seed)
    nets,dep,hist=train(g,seed)
    methods=propose(g,hist)
    H=[g.gap(p) for p in methods]
    G0=[g.gain(p,dep) for p in methods]
    d0=g.gap(dep)
    rows,blocks,cross=[],[],[]
    archive={"hist":hist,"initial":dep,"proposals":methods}
    for speed,a in enumerate(SPEEDS):
        ends=[]
        bound={}
        for m,(name,p) in enumerate(zip(METHODS,methods)):
            # One separate paired branch per proposal, sharing training streams.
            rng=np.random.default_rng([seed,1,speed])
            branch=copy.deepcopy(nets)
            y=dep
            counts=[]
            exact=[]
            for h in range(8):
                exact.append(g.gain(p,y))
                records=observe(g,rng,p,y)
                counts.append(wcounts(records))
                fresh=update(g,branch,records)
                y=[(1-a)*r+a*z for r,z in zip(y,fresh)]
            for x in y: g.check(x)
            ends.append(y)
            gain=g.gain(p,y)
            assert gain<=g.gap(y)+1e-9
            rho=(1-a)**np.arange(8,0,-1)
            assert np.min(gain+H[m]-rho*(np.array(exact)+H[m]))>=-1e-9
            assert np.min(2*(1-rho)-np.abs(gain-np.array(exact)))>=-1e-9
            counts=np.stack(counts)
            ys=signal(counts)
            for h in range(8):
                row=dict(seed=seed,speed=a,method=name,h=h+1,
                         g=exact[h],y=ys[h])
                row.update(zip(("l0","d0","w0","l1","d1","w1"),counts[h].ravel()))
                blocks.append(row)
            if name!="uniform":
                rng=np.random.default_rng([seed,2,speed,m])
                hold=wcounts(observe(g,rng,p,y,4*L))
                frozen=signal(hold)
                bound[m]=certify(a,H[m],ys,frozen)
                if g.ref is not None:
                    ref_score=g.gain(p,[g.ref,g.ref])
                    b=.8*ref_score-.2*H[m]
                    assert np.min(gain-b-rho*(np.array(exact)-b))>=-1e-9
                    w=taper((TAU-b)*(1/rho-1))
                    ref_bound=(w@ys-b-C*np.linalg.norm(w))/(w@(1/rho))+b
                    bound[m].update(dict(public_gain=ref_score,b=b,reference=ref_bound,
                                         n_reference=int((w>0).sum())))
                bound[m].update(dict(hold=frozen))
                bound[m].update(zip(("l0","d0","w0","l1","d1","w1"),hold.ravel()))
        for k,end in enumerate(ends):
            gap=g.gap(end)
            for m,p in enumerate(methods):
                gain=g.gain(p,end)
                assert gain<=gap+1e-9 and gain>=-H[m]-1e-9
                cross.append(dict(seed=seed,speed=a,branch=METHODS[k],
                                  method=METHODS[m],gain=gain,gap=gap))
                if m==k and m!=len(METHODS)-1:
                    row=dict(seed=seed,speed=a,method=METHODS[m],gap0=d0,
                             gain0=G0[m],H=H[m],gain=gain,gap=gap,
                             control=g.gain(p,ends[-1]))
                    rows.append({**row,**bound[m]})
        archive["ends"+str(speed)]=ends
    if save:
        np.savez_compressed(out/f"plans_{seed}.npz",**archive)
    print(seed,round(time.monotonic()-start,2),"s",flush=True)
    return rows,blocks,cross


def main():
    global ALPHA,C
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path)
    ap.add_argument("--mixed",action="store_true")
    ap.add_argument("--start",type=int)
    ap.add_argument("--n",type=int,default=N)
    ap.add_argument("--plans",action="store_true",help="optional raw plans and pilot histograms")
    opt=ap.parse_args()
    if opt.start is None: opt.start=BASE+100*opt.mixed
    out=opt.out or Path("mixed" if opt.mixed else "results")
    out.mkdir(exist_ok=True,parents=True)
    g=Bids()
    g.ref=public_reference(g) if opt.mixed else None
    if opt.mixed:
        ALPHA=.05/(N*5*2*6)
        C=np.sqrt(2*np.log(1/ALPHA)/L)
    cfg=dict(nonforced_information_sets=[len(a) for a in g.actions],sequences=g.S,
             histories=len(g.W),distinct_network_states=len(g.features),
             parameters=sum(p.numel() for p in Seat(g).net.parameters()),
             alpha=ALPHA,c=float(C),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__)
    if opt.mixed:
        cfg["gap_reference"]=g.gap([g.ref,g.ref])
        if opt.plans: np.save(out/"reference.npy",g.ref)
    print(cfg,flush=True)
    (out/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    all_rows=[[],[],[]]
    for seed in range(opt.start,opt.start+opt.n):
        for target,subset in zip(all_rows,run(seed,out,g,opt.plans)):
            target.extend(subset)
        for name,rows in zip(("live","blocks","cross"),all_rows):
            writecsv(out/(name+".csv"),rows)


if __name__=="__main__":
    main()
