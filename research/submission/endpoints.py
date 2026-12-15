"""Rational checks of the endpoint and transport identities, not probabilistic proofs."""
from fractions import Fraction as Q
from itertools import product
D=[Q(0), Q(1,2), Q(1)]
def score(A,p,q,x,y):
    def payoff(r,c):
        return r*(A[0]*c+A[1]*(1-c))+(1-r)*(A[2]*c+A[3]*(1-c))
    return payoff(p,y)-payoff(x,q)
def main():
    if not __debug__: raise RuntimeError("Enable assertions")
    count=0
    S=[Q(0),Q(1,5),Q(3,4),Q(99,100)]
    for A in product(D, repeat=4):
        for p,q in product(D, repeat=2):
            v=[score(A,p,q,x,y) for x,y in product((0,1),repeat=2)]
            H=max(q*A[0]+(1-q)*A[1],q*A[2]+(1-q)*A[3])-min(p*A[0]+(1-p)*A[2],p*A[1]+(1-p)*A[3])
            assert -H==min(v) and -H<=0<=max(v)
            J=max(v)
            g=score(A,p,q,Q(1,4),Q(2,3))
            ref=score(A,p,q,Q(2,5),Q(1,3))
            for a,h in product(S,D):
                low=h*ref-(1-h)*H
                high=h*ref+(1-h)*J
                lo=(1-a)*g+a*low
                hi=(1-a)*g+a*high
                mid=(lo+hi)/2
                d=a*(1-h)*(J+H)/2
                assert hi-lo==2*d and abs(hi-g)<=2*a and abs(lo-g)<=2*a
                t=g+Q(1,19)
                L=g-Q(1,23)
                est=(1-a)*t+a*(low+high)/2
                floor=(1-a)*L+a*low
                assert max(abs(est-lo),abs(est-hi))==d+(1-a)*abs(t-g)
                assert floor<=lo<=hi and hi-floor==2*d+(1-a)*(g-L)
                assert (mid-a*(low+high)/2)/(1-a)==g
                assert (floor-a*low)/(1-a)==L
                count+=1
    for a,h in product(S,D):
        t=a*(1-h)/2
        low=h*t-(1-h)*(Q(1,2)-t)
        assert (1-a)*t+a*low==0
    print("PASS: exact endpoint, transport and inverse checks on",count,"game/challenge/contract combinations.")
if __name__=="__main__": main()
