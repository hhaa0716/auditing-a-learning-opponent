"""Finite-sum type-I probabilities in the deadline illustration. No simulation."""
import numpy as np
from scipy.stats import binom
def crit(n,alpha):
    t=int(binom.isf(alpha,n,.5))+1
    assert binom.sf(t-1,n,.5)<=alpha and (t==0 or binom.sf(t-2,n,.5)>alpha)
    return t
def compute(K):
    lengths=[32*4**j for j in reversed(range(K))]
    N=sum(lengths)+K
    prob=np.zeros(2)
    worst=np.zeros(2)
    survival=1.
    for j,n in enumerate(lengths):
        rem=sum(lengths[j+1:])+K-1-j
        thr=crit(n,.05) if j<K-1 else 0
        x=np.arange(thr,n+1)
        px=binom.pmf(x,n,.5)
        for k,a in enumerate((.05,.05/K)):
            c=crit(n+rem,a)
            prob[k]+=survival*np.dot(px,binom.sf(c-x-1,rem,.5))
            worst[k]=max(worst[k],binom.sf(c-1,n+rem,.5))
        survival*=binom.cdf(thr-1,n,.5)
    assert survival==0 and prob[1]<=.05+1e-11
    return [K,N,*worst,*prob]
if __name__=='__main__':
    print('stages horizon prescheduled prescheduled-adjusted reactive reactive-adjusted')
    for k in range(1,9):
        print(*[round(float(x),8) for x in compute(k)])
