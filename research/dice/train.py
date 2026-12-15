"""Neural replay for asymmetric Liar's Dice. No exact evaluator imported here."""
import os
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import torch
import numpy as np
from itertools import combinations_with_replacement
from pathlib import Path
from copy import deepcopy
import hashlib, sys, time
from torch import nn
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
HANDS=list(combinations_with_replacement(range(1,7),2))
IDX=np.array([[HANDS.index(tuple(sorted((i,j)))) for j in range(1,7)] for i in range(1,7)])
MATCH=np.array([[[sum(x==6 or x==1+(b-1)%6 for x in (i,j,c)) >= 1+(b-1)//6
                   for b in range(19)] for c in range(1,7)] for i,j in HANDS])
OUT=Path(__file__).resolve().parent/'raw'
def game_features(actor):
    hands=HANDS if actor==0 else [(x,) for x in range(1,7)]
    ix=[]; fe=[]; mask=[]
    for k,h in enumerate(hands):
        for d in range(actor,19,2):
            for b in (range(d,19) if d else [0]):
                ix.append((k*19+d)*19+b)
                n=np.array([sum(x==i for x in h) for i in range(1,7)])
                useful=n+n[-1]; useful[-1]=n[-1]
                face=(b-1)%6
                fe.append([*n,*useful,*np.eye(7)[1+face if b else 0],
                           *np.eye(4)[(b+5)//6],d/18,b/18,useful[face] if b else 0])
                mask.append([b!=0]+[i>b for i in range(1,19)])
    return np.array(ix), torch.tensor(np.array(fe),dtype=torch.float32),torch.tensor(mask),len(hands)
FE=[game_features(i) for i in range(2)]
def uniform(i):
    ix,_,mask,n=FE[i]
    lut=np.zeros((n*361,19))
    lut[ix]=mask.numpy()/mask.sum(dim=1).numpy()[:,None]
    return lut.reshape(n,19,19,19)
class Net:
    def __init__(self,i):
        self.ix,self.fe,self.mask,self.n=FE[i]
        self.mod=nn.Sequential(nn.Linear(self.fe.shape[1],64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,19))
        self.reset(.003)
    def reset(self,rate):
        self.opt=torch.optim.Adam(self.mod.parameters(),lr=rate)
    def lp(self):
        return self.mod(self.fe).masked_fill(~self.mask,-1e5).log_softmax(1)
    def policy(self):
        out=np.zeros((self.n*361,19))
        prob=self.lp().detach().double().exp().numpy()
        out[self.ix]=prob/prob.sum(1)[:,None]
        return out.reshape(self.n,19,19,19)
    def fit(self,log,win,nstep=1):
        # Only this player's own public context, actions and terminal reward.
        who=np.concatenate([r[0] for r in log])
        codes=np.concatenate([r[1] for r in log])
        rew=(2*win.astype(float)-1)[who]
        def hist(w):
            return torch.tensor(np.bincount(codes,weights=w,minlength=self.n*361*19).reshape(-1,19)[self.ix],dtype=torch.float32)
        signal=hist(rew)
        visits=hist(None).sum(1)
        for k in range(nstep):
            lp=self.lp()
            loss=(-(signal*lp).sum()+.008*(visits*(lp.exp()*lp).sum(1)).sum())/len(win)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.mod.parameters(),2.)
            self.opt.step()

def sample(rng,N,pol,resp=None,weights=None):
    # resp is an ensemble of whole-policy pairs, only its non-probed seat is used.
    if resp is None: seat=np.zeros(N,dtype=int)
    else: seat=rng.integers(2,size=N)
    private=[IDX[rng.integers(6,size=N),rng.integers(6,size=N)], rng.integers(6,size=N)]
    tables=[]
    if resp is not None:
        selected=rng.choice(len(resp),N,p=weights)
        for i in range(2):
            tables.append(np.stack([pol[i]]+[t[i] for t in resp]).reshape(len(resp)+1,-1,19))
    live=np.arange(N)
    last=np.zeros(N,dtype=int)
    rowwon=np.zeros(N,dtype=bool)
    logs=[[[],[]] for i in range(2)]
    for d in range(19):
        i=d%2
        ctx=(private[i][live]*19+d)*19+last[live]
        own=(seat[live]==i) if resp is not None else np.ones(len(live),bool)
        if resp is None: pr=pol[i].reshape(-1,19)[ctx]
        else: pr=tables[i][np.where(own,0,selected[live]+1),ctx]
        a=(np.cumsum(pr,axis=1)<=rng.random((len(live),1))).sum(1).clip(max=18)
        if not (((a==0)&(d>0))|(a>last[live])).all(): raise AssertionError('illegal move')
        for j,keep in enumerate([own,~own]):
            if keep.any(): logs[j][i].append((live[keep],ctx[keep]*19+a[keep]))
        end=live[a==0]
        true=MATCH[private[0][end],private[1][end],last[end]]
        rowwon[end]=true if i==1 else ~true
        last[live]=a
        live=live[a!=0]
        if not len(live): break
    assert len(live)==0
    return logs,rowwon,seat

def snap(nets): return tuple(net.policy() for net in nets)
def update(pair,log,rowwin,k):
    for i in range(2):
        pair[i].fit(log[i],(rowwin if i==0 else ~rowwin),k)
def play(rng,n,probe,pool,w):
    logs,y,seat=sample(rng,n,probe,pool,w)
    signs=2*(y==(seat==0)).astype(np.int8)-1
    return logs,y,seat,signs
def unit(seed):
    ts=time.time()
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    pairs=[]
    for j in range(2):
        pair=[Net(i) for i in range(2)]
        for t in range(48):
            logs,y,_=sample(rng,4096,snap(pair))
            update(pair,logs[0],y,1)
        pairs.append(pair)
    public,server=pairs
    ref=snap(public)
    obj={}
    for j in range(16):
        logs,y,seat,score=play(rng,8192,snap(public),[snap(server)],[1.])
        update(public,logs[0],y,1)
        update(server,logs[1],y,1)
        obj['pilot%d'%j]=score
    tuned=snap(public)
    obj['commit']=np.array([hashlib.sha256(a.tobytes()).hexdigest() for a in (*ref,*tuned)])
    for label,probe in [('public',ref),('tuned',tuned),('uniform',tuple(uniform(i) for i in range(2)))]:
        res=deepcopy(server)
        for net in res: net.reset(.005)
        pool=[snap(res)]; w=np.array([1.])
        r=np.random.default_rng(100000+seed)
        vals=[]; seats=[]; rates=[]; chosen=[]
        for t in range(8):
            logs,y,seat,score=play(r,8192,probe,pool,w)
            vals.append(score); seats.append(seat.astype(np.int8))
            update(res,logs[1],y,2)
            a=.20 if score.mean()>.15 else .005
            w=np.r_[w*(1-a),a]
            pool.append(snap(res)); rates.append(a)
        data=dict(w=w,a=rates,Y=vals,S=seats,p=probe[0],q=probe[1],x=[pr[0] for pr in pool],y=[pr[1] for pr in pool])
        if label!='uniform':
            data['holdout']=play(np.random.default_rng(seed+200000),32768,probe,pool,w)[3]
        obj.update({label+'_'+k:np.asarray(v) for k,v in data.items()})
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/(str(seed)+'.npz'),**obj)
    print(seed,'%.2fs'%(time.time()-ts),flush=True)
if __name__=='__main__':
    for seed in map(int,sys.argv[1:] or range(9100,9124)): unit(seed)
