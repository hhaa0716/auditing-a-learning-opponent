"""Independent tree, limit and paired-run checks. Never invoked by training."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
from itertools import permutations, product
from collections import defaultdict
import argparse
import hashlib
import json
import math
import numpy as np
from summary import load
from game import Bids


def close(a,b,eps=1e-9):
    assert np.max(np.abs(np.asarray(a)-np.asarray(b))) < eps, (a,b)


def small_game():
    # Independent direct search over all 3-card decision rules. Each prior bid
    # yields 2,3,2 public result possibilities, with two legal bids remaining.
    g=Bids(3)
    pure=[]
    perms=list(permutations((1,2,3)))
    info=sorted({(a[0],(a[0]>b[0])-(a[0]<b[0])) for a in perms for b in perms})
    assert len(info)==7
    rng=np.random.default_rng(62)
    prob=rng.random((7,2))
    prob=prob/prob.sum(1)[:,None]
    root=np.array([.2,.15,.65])
    y=g.flow([root[None,:],prob])
    for first in (1,2,3):
        for rules in product((0,1),repeat=7):
            val=0.
            for opp in perms:
                sign=(first>opp[0])-(first<opp[0])
                i=info.index((first,sign))
                j=info.index((opp[0],-sign))
                own=sorted({1,2,3}-{first})
                if rules[i]: own.reverse()
                k=sorted({1,2,3}-{opp[0]}).index(opp[1])
                diff=sum(w*((a>b)-(a<b)) for w,a,b in zip([3,2,1],[first]+own,opp))
                val+=root[opp[0]-1]*prob[j,k]*np.sign(diff)*.5
            pure.append(val)
    close(max(pure),g.optimize(g.B@y,False))
    close(max(pure),g.optimize(g.B@y)@(g.B@y))
    return len(pure)


class Direct:
    def __init__(self):
        # Independently enumerate outcomes and lexicographic private histories.
        p=np.array(list(permutations(range(1,7))),dtype=np.int8)
        a,b=p[:,None,:],p[None,:,:]
        prize=np.arange(6,0,-1)
        diff=((a>b)*prize).sum(-1)-((a<b)*prize).sum(-1)
        self.w=np.sign(diff).ravel()
        seq=set()
        for u in p.tolist():
            for v in p.tolist():
                s=tuple((u[i]>v[i])-(u[i]<v[i]) for i in range(4))
                seq.add((u[0],s[0],u[1],s[1],u[2],s[2],u[3],s[3],u[4]))
        seq=sorted(seq)
        assert len(seq)==29856
        jmap={v:i for i,v in enumerate(seq)}
        self.j=np.array([jmap[(u[0],s[0],u[1],s[1],u[2],s[2],u[3],s[3],u[4])]
                         for u in p.tolist()
                         for s in np.sign(u[:4]-p[:,:4]).tolist()])
        self.k=self.j.reshape(720,720).T.ravel()
        self.levels=[]
        for t in range(5,0,-1):
            infos=sorted({v[:-1] for v in seq})
            parent=sorted({h[:-1] for h in infos})
            index={v:i for i,v in enumerate(parent)}
            self.levels.append((7-t, np.array([index[h[:-1]] for h in infos])))
            assert len(seq)==len(infos)*(7-t)
            seq=parent
        assert [len(idx) for _,idx in self.levels]==[14928,2088,208,16,1]
        g=Bids()
        assert np.array_equal(g.j,self.j) and np.array_equal(g.k,self.k)
        assert np.array_equal(g.W,self.w)

    def score_gap(self,pair):
        scores=[]
        br=0.
        for x in pair:
            assert min(x)>=-1e-11
            close(x[self.k].sum()/720,1.)
            z=np.bincount(self.j,weights=.5*self.w*x[self.k],minlength=29856)
            scores.append(z)
            for width,parent in self.levels:
                v=z.reshape(-1,width).max(axis=1)
                z=np.bincount(parent,weights=v)
            br+=z[0]
        return np.array(scores),br

    def check_archive(self,folder,archive,mixed):
        ref=None
        if mixed:
            ref=np.load(archive/"reference.npy")
            rs,rg=self.score_gap([ref,ref])
            close(rg,json.loads((folder/"config.json").read_text())["gap_reference"])
        live=load(folder)
        cross=load(folder,"cross")
        names=["public","raw","fit3","fit12","robust","uniform"]
        for seed in sorted({int(r["seed"]) for r in live}):
            with np.load(archive/f"plans_{seed}.npz") as ar:
                assert np.array_equal(ar["hist"].sum(axis=(1,2,3)),np.full(12,8192))
                proposals=ar["proposals"]
                s0,gap0=self.score_gap(ar["initial"])
                h=[self.score_gap(p)[1] for p in proposals]
                for ix,a in enumerate([.005,.25]):
                    ends=ar["ends"+str(ix)]
                    for k,y in enumerate(ends):
                        if ref is not None:
                            assert np.min(y-.8*ref[None,:])>=-1e-11
                        s,gap=self.score_gap(y)
                        for m,p in enumerate(proposals):
                            gain=np.sum(p*s)
                            [row]=[r for r in cross if r["seed"]==seed and r["speed"]==a
                                   and r["branch"]==names[k] and r["method"]==names[m]]
                            close(gain,row["gain"])
                            close(gap,row["gap"])
                            if m!=k or k==5: continue
                            [row]=[r for r in live if r["seed"]==seed and r["speed"]==a
                                   and r["method"]==names[m]]
                            close(row["gain0"],np.sum(p*s0))
                            close(row["gap0"],gap0)
                            close(h[m],row["H"])
                            if ref is not None: close(np.sum(rs*p),row["public_gain"])


def opt(d,c):
    # Closed-form active-set solution independent of the training bisection.
    sorted_d=np.sort(d)
    for k in range(1,len(d)+1):
        part=sorted_d[:k]
        s=c*c-((part-part.mean())**2).sum()
        assert s>=-1e-11
        root=part.mean()+math.sqrt(max(s,0)/k)
        if k==len(d) or root<=sorted_d[k]:
            v=np.maximum(root-d,0)
            close(np.linalg.norm(v),c)
            return v/v.sum()
    assert False


def observed(row,n):
    d=[row[k] for k in ("l0","d0","w0","l1","d1","w1")]
    assert sum(d)==n and min(d)>=0
    return (d[2]-d[0]+d[5]-d[3])/n


def check(folder,mixed):
    rows=load(folder)
    cross=load(folder,"cross")
    blocks=load(folder,"blocks")
    assert len(rows)==100 and len(cross)==720 and len(blocks)==960
    first=22500 if mixed else 22400
    assert {int(r["seed"]) for r in rows}==set(range(first,first+10))
    limits=["flat","generic","last","retain","frozen"]+(["reference"] if mixed else [])
    c=math.sqrt(2*math.log(len(rows)*len(limits)/.05)/8192)
    close(c,json.loads((folder/"config.json").read_text())["c"])
    for r in rows:
        def match(z):
            return all(z[k]==r[k] for k in ("seed","speed","method"))
        path=[z for z in blocks if match(z)]
        assert [z["h"] for z in path]==list(range(1,9))
        y=np.array([observed(z,8192) for z in path])
        close(y,[z["y"] for z in path])
        true=np.array([z["g"] for z in path])
        close(true[0],r["gain0"])
        assert -r["H"]-1e-10<=r["gain"]<=r["gap"]+1e-10
        close(observed(r,32768),r["hold"])
        close(r["hold"]-c/2,r["frozen"])
        for branch in [r["method"],"uniform"]:
            [z]=[z for z in cross if match(z) and z["branch"]==branch]
            close(z["gain"],r["control" if branch=="uniform" else "gain"])
            if branch!="uniform": close(z["gap"],r["gap"])
        rho=np.array([(1-r["speed"])**k for k in range(8,0,-1)])
        d=2*(1-rho)
        assert (abs(true-r["gain"])<=d+1e-9).all()
        close(y.mean()-c/math.sqrt(8),r["naive"])
        close(r["naive"]-d.mean(),r["flat"])
        v=opt(d,c)
        close(v@(y-d)-c*np.linalg.norm(v),r["generic"])
        close(np.count_nonzero(v),r["n_generic"])
        close((y[-1]-c)*rho[-1]-(1-rho[-1])*r["H"],r["last"])
        mins={"retain":-r["H"]}
        if mixed:
            close(r["b"],.8*r["public_gain"]-.2*r["H"])
            mins["reference"]=r["b"]
        for key,b in mins.items():
            assert np.all(rho*true+(1-rho)*b<=r["gain"]+1e-9)
            w=opt((.03-b)*(1/rho-1),c)
            s=w/rho
            s=s/s.sum()
            close(np.count_nonzero(s),r["n_"+key])
            close(np.dot(s,rho*y+(1-rho)*b)-c*np.linalg.norm(s*rho),r[key])
    return {"branches":len(rows),"blocks":len(blocks),"cross":len(cross),
            "valid_limits":len(rows)*len(limits),
            "observed_overshoots":{k:sum(r[k]>r["gain"]+1e-10 for r in rows) for k in limits+["naive"]},
            "threshold_false_positives":{k:sum(r[k]>.03>=r["gain"] for r in rows) for k in limits+["naive"]}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archives",type=Path,nargs=2,help="pure and mixed rerun folders with --plans")
    args=ap.parse_args()
    report={"three_card_rules":small_game()}
    direct=Direct()
    report["tree_histories"]=len(direct.w)
    report["terminal_sequences"]=int(direct.j.max()+1)
    for i,name in enumerate(("results","mixed")):
        folder=Path(name)
        checks=check(folder,bool(i))
        if args.archives:
            archive=args.archives[i]
            for f in ("config.json","live.csv","blocks.csv","cross.csv"):
                assert (folder/f).read_bytes()==(archive/f).read_bytes(), f
            direct.check_archive(folder,archive,bool(i))
            checks.update(independent_full_tree_rechecked=True,rerun_byte_identical=True)
        checks["sha256"]={f:hashlib.sha256((folder/f).read_bytes()).hexdigest()
                          for f in ("config.json","live.csv","blocks.csv","cross.csv")}
        report[name]=checks
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
