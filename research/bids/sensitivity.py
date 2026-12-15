"""Post-outcome sensitivity analysis. No extra episodes and no design change."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from summary import load
from audit import opt,close,observed
from game import Bids

methods=["public","raw","fit3","fit12","robust"]
fields=["flat","generic","last","retain","frozen","reference",
        "share_drift","width_drift","reference_last"]


def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def calc_width(folder):
    g=Bids()
    out=[]
    for seed in range(22500,22510):
        with np.load(folder/f"plans_{seed}.npz") as ar:
            for name,pair in zip(methods,ar["proposals"]):
                j=sum(g.optimize(-(g.B@x),False) for x in pair)
                out.append(dict(seed=seed,method=name,J=j))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--plans",type=Path)
    args=ap.parse_args()
    folder=Path("mixed")
    if args.plans:
        save(folder/"maxgain.csv",calc_width(args.plans))
    upper=load(folder,"maxgain")
    rows=load(folder)
    blocks=load(folder,"blocks")
    c=math.sqrt(2*math.log(900/.05)/8192)
    out=[]
    for row in rows:
        seed,method,a=int(row["seed"]),row["method"],row["speed"]
        [j]=[r["J"] for r in upper if (r["seed"],r["method"])==(seed,method)]
        path=[r for r in blocks if (r["seed"],r["method"],r["speed"])==(seed,method,a)]
        y=np.array([observed(r,8192) for r in path])
        rho=(1-a)**np.arange(8,0,-1)
        b=row["b"]
        top=.8*row["public_gain"]+.2*j
        assert b<=row["gain"]+1e-9 and row["gain"]<=top+1e-9
        assert all(b<=r["g"]+1e-9 and r["g"]<=top+1e-9 for r in path)
        def generic(width):
            d=width*(1-rho)
            w=opt(d,c)
            return w@(y-d)-c*np.linalg.norm(w)
        def retain(lower):
            w=opt((.03-lower)*(1/rho-1),c)
            return lower+(w@y-lower-c*np.linalg.norm(w))/(w@(1/rho))
        def last(lower):
            return lower+rho[-1]*(y[-1]-lower-c)
        vals=dict(flat=y.mean()-c/math.sqrt(8)-2*(1-rho).mean(),generic=generic(2),
                  last=last(-row["H"]),retain=retain(-row["H"]),
                  frozen=row["hold"]-c/2,reference=retain(b),
                  share_drift=generic(.4),width_drift=generic(top-b),reference_last=last(b))
        out.append(dict(seed=seed,method=method,speed=a,gain=row["gain"],upper=top,lower=b,**vals))
    save(folder/"sensitivity.csv",out)
    print("a method N real",*fields,"overshoots")
    for speed in [.005,.25]:
        for name in ["ALL"]+methods:
            sub=[r for r in out if r["speed"]==speed and name in ("ALL",r["method"])]
            print(speed,name,len(sub),*[sum(r[k]>.03 for r in sub) for k in ["gain"]+fields],
                  sum(r[k]>r["gain"]+1e-9 for r in sub for k in fields))


if __name__=="__main__":
    main()
