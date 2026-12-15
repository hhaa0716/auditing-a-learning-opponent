"""Check the batched learner independently against literal hand histories."""
import copy
import json
from run import Seat,Bids,torch,np


def main():
    g=Bids()
    g.ref=None
    torch.manual_seed(23705)
    learner=Seat(g)
    x=g.uniform
    # The behavior deliberately differs from the model whose gradient we test.
    y=.55*g.uniform+.45*learner.current(g)
    n=1536
    seed=22001
    j,k,w=g.sample(np.random.default_rng(seed),x,y,n)
    cdf=np.cumsum(x[g.j]*y[g.k])
    h=np.searchsorted(cdf,np.random.default_rng(seed).random(n)*cdf[-1],side="right")
    assert np.array_equal(j,g.j[h]) and np.array_equal(k,g.k[h])
    own=g.perms[h%720].astype(int)
    opp=g.perms[h//720].astype(int)
    signed=np.sign(own-opp)
    returns=np.sign(signed@np.arange(6,0,-1))
    assert np.array_equal(returns,-w)
    direct=copy.deepcopy(learner)
    learner.learn(g,k,-w)
    feats=[]
    for t in range(5):
        hand=~(own[:,:t,None]==np.arange(6)).any(1)
        total=signed[:,:t]@np.arange(6,6-t,-1)
        last=signed[:,t-1] if t else np.zeros(n)
        feat=np.column_stack([hand,total/21,last,np.full(n,t/6)])
        feats.append(feat)
    v=torch.tensor(np.stack(feats,1),dtype=torch.float32)
    logits=direct.net(v).masked_fill(v[:,:,:6]==0,-1e4)
    lp=logits.log_softmax(2)
    chosen=lp.gather(2,torch.tensor(own[:,:5,None],dtype=torch.long)).squeeze(2)
    objective=chosen*torch.tensor(returns[:,None],dtype=torch.float32)-.008*(lp*lp.exp()).sum(2)
    direct.opt.zero_grad(set_to_none=True)
    (-objective.sum(1).mean()).backward()
    params=list(zip(direct.net.parameters(),learner.net.parameters()))
    grad_diff=max((a.grad-b.grad).abs().max().item() for a,b in params)
    assert grad_diff<1e-5
    direct.opt.step()
    step_diff=max((a.detach()-b.detach()).abs().max().item() for a,b in params)
    assert step_diff<1e-4
    print(json.dumps({"actual_mixed_hands":n,"decisions":5*n,
                      "max_abs_gradient_difference":grad_diff,
                      "max_abs_parameter_difference_after_Adam":step_diff},indent=2))


if __name__=="__main__":
    main()
