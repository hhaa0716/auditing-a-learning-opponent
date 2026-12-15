"""Fresh follow-up. Plug-in full-tree best replies to two models of public pilot data."""
from train import (nn,np,torch,deepcopy,snap,Net,update,sample,play,uniform,sys,Path,
                   FE,HANDS,MATCH,IDX,hashlib,time)
from evalgame import br_pair
OUT=Path(__file__).resolve().parent/'followup'
LOCK=('tuned','counts','em')
def observe(logs,y,seat):
    # A trajectory contains publicly visible actions and only the probe's roll.
    # The simulator also has server observations. Strip private fields at source.
    bids=np.full((len(y),19),-1,dtype='i1')
    hand=np.full(len(y),-1,dtype='i1')
    for j in range(2):
        for i in range(2):
            for ids,c in logs[j][i]:
                bids[ids,(c//361)%19]=c%19
                if j==0: hand[ids]=c//6859
    # A column probe always gets at least one action.
    assert (hand>=0).all() and ((bids==0).sum(1)==1).all()
    return np.column_stack((seat,hand,y,bids)).astype('i1')
def model(data,i):
    # i is the seat being estimated.
    obs=data[data[:,0]!=i].astype(int)
    h,won,bids=obs[:,1],obs[:,2],obs[:,3:]
    call=np.argmax(bids==0,1)
    last=bids[np.arange(len(h)),call-1]
    true=(won==(call%2==1))
    if i==0:
        prior=np.array([1+(x!=y) for x,y in HANDS])/36.
        keep=(MATCH[:,h,last].T==true[:,None])
    else:
        prior=np.ones(6)/6.
        keep=(MATCH[h,:,last]==true[:,None])
    lik=keep*prior
    codes=[]
    ix,mask=np.nonzero(bids[:,i::2]>=0)
    d=i+2*mask
    b=np.where(d,bids[ix,d-1],0)
    ctx=(d*19+b)*19+bids[ix,d]
    unif=uniform(i)
    freq=np.bincount(ctx,minlength=19**3).reshape(1,19,19,19)
    def norm(x):
        s=x.sum(axis=-1,keepdims=True)
        return x/np.where(s>0,s,1)
    init=norm(freq+2*unif)
    model=init.copy()
    for step in range(8):
        counts=np.empty((len(prior),19**3))
        post=lik.copy()
        for k in range(len(prior)):
            post[:,k]*=np.exp(np.bincount(ix,np.log(model[k].ravel()[ctx]),minlength=len(h)))
        assert (post.sum(1)>0).all()
        post=norm(post)
        for k in range(len(prior)):
            counts[k]=np.bincount(ctx,post[ix,k],minlength=19**3)
        model=norm(counts.reshape(unif.shape)+2*unif)
    return init,model
def proposals(data):
    f0=model(data,0)
    f1=model(data,1)
    return [br_pair(f0[j],f1[j]) for j in range(2)]
def against(rng,N,probe,pool,w):
    # Pure-mask challengers. Neural challengers and control use the original kernel.
    if probe[0].ndim!=2: return play(rng,N,probe,pool,w)
    seat=rng.integers(2,size=N)
    private=[IDX[rng.integers(6,size=N),rng.integers(6,size=N)],rng.integers(6,size=N)]
    chosen=rng.choice(len(pool),N,p=w)
    table=[np.stack([t[i] for t in pool]).reshape(len(pool),-1,19) for i in range(2)]
    live=np.arange(N)
    last=np.zeros(N,dtype=int); bits=last.copy()
    rowwon=np.zeros(N,dtype=bool); logs=[[[],[]] for i in range(2)]
    for d in range(19):
        i=d%2
        ctx=(private[i][live]*19+d)*19+last[live]
        own=seat[live]==i
        pr=table[i][chosen[live],ctx]
        a=(np.cumsum(pr,1)<=rng.random((len(live),1))).sum(1).clip(max=18)
        a[own]=probe[i][private[i][live[own]],bits[live[own]]]
        assert (((a==0)&(d>0))|(a>last[live])).all()
        if (~own).any(): logs[1][i].append((live[~own],ctx[~own]*19+a[~own]))
        end=live[a==0]
        true=MATCH[private[0][end],private[1][end],last[end]]
        rowwon[end]=true if i==1 else ~true
        last[live]=a
        live=live[a!=0]
        bits[live]|=1<<(last[live]-1)
        if not len(live): break
    assert len(live)==0
    return logs,rowwon,seat,2*(rowwon==(seat==0)).astype(np.int8)-1

def run(seed):
    start=time.time()
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    pairs=[]
    for j in range(2):
        pair=[Net(i) for i in range(2)]
        for t in range(48):
            logs,y,_=sample(rng,4096,snap(pair))
            update(pair,logs[0],y,1)
        pairs.append(pair)
    public,server=pairs
    records=[]
    for j in range(16):
        logs,y,seat,score=play(rng,8192,snap(public),[snap(server)],[1.])
        records.append(observe(logs,y,seat))
        update(public,logs[0],y,1); update(server,logs[1],y,1)
    data=np.vstack(records)
    probes=[snap(public),*proposals(data),tuple(uniform(i) for i in range(2))]
    obj=dict(obs=data,commit=np.array([hashlib.sha256(t.tobytes()).hexdigest() for pr in probes for t in pr]))
    for label,probe in zip((*LOCK,'uniform'),probes):
        res=deepcopy(server)
        for net in res: net.reset(.005)
        pool=[snap(res)]; w=np.array([1.])
        r=np.random.default_rng(100000+seed)
        vals=[]; seats=[]; rates=[]
        for b in range(8):
            logs,y,seat,score=against(r,8192,probe,pool,w)
            vals.append(score); seats.append(seat.astype(np.int8))
            update(res,logs[1],y,2)
            a=.20 if score.mean()>.15 else .005
            w=np.r_[w*(1-a),a]
            pool.append(snap(res)); rates.append(a)
        data=dict(w=w,a=rates,Y=vals,S=seats,p=probe[0],q=probe[1],x=[pr[0] for pr in pool],y=[pr[1] for pr in pool])
        if label!='uniform':
            data['holdout']=against(np.random.default_rng(seed+200000),32768,probe,pool,w)[3]
        obj.update({label+'_'+k:np.asarray(v) for k,v in data.items()})
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/(str(seed)+'.npz'),**obj)
    print(seed,'%.2fs'%(time.time()-start),flush=True)
if __name__=='__main__':
    for seed in map(int,sys.argv[1:] or range(9200,9232)): run(seed)
