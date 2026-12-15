"""Simultaneous bidding, descending public prizes, terminal sign payoff."""
import itertools
import math
import numpy as np
from scipy.sparse import csr_matrix


def normalize(q):
    total = q.sum(1, keepdims=True)
    return np.divide(q, total, out=np.full(q.shape, 1/q.shape[1]), where=total > 0)


class Bids:
    def __init__(self, n=6):
        self.n = n
        self.m = m = math.factorial(n)
        self.perms = p = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
        score = np.zeros((m,m), dtype=np.int32)
        hist = np.zeros_like(score)
        last = np.zeros_like(hist)
        prior = np.zeros(m*m, dtype=int)
        self.parent, self.actions, self.encoder = [], [], []
        states = []
        for t in range(n):
            a = p[:,t]
            outcome = np.sign(a[:,None] - a[None,:])
            if t < n-1:
                _, ix, ids = np.unique(hist.ravel(), return_index=True, return_inverse=True)
                self.parent.append(prior[ix])
                assert np.array_equal(prior[ix][ids], prior)
                used = (p[ix//m, :t, None] == np.arange(n)).any(1)
                legal = np.where(~used)[1].reshape(len(ix), n-t)
                self.actions.append(legal)
                av = np.cumsum(~used, axis=1)-1
                prior = ids*(n-t) + av[ids, a[np.arange(m*m)//m]]
                assert np.array_equal(legal.ravel()[prior], a[np.arange(m*m)//m])
                # Restricted network information: own hand, score differential, last
                # win/draw/loss and depth. The responder DP uses the full history.
                states.append(np.column_stack([~used, score.ravel()[ix]/(n*(n+1)/2),
                                               last.ravel()[ix], np.full(len(ix), t/n)]))
                hist = (hist*n+a[:,None])*3+outcome+1
            score += (n-t)*outcome
            last = outcome
        self.W = np.sign(score.ravel()).astype(np.int8)
        self.j = prior
        self.k = prior.reshape(m,m).T.ravel()
        self.S = s = self.actions[-1].size
        assert s == prior.max()+1 and np.array_equal(score, -score.T)
        self.K = []
        for v in (-1,0,1):
            mask = self.W == v
            self.K.append(csr_matrix((np.ones(mask.sum()), (self.j[mask],self.k[mask])),shape=(s,s)))
        self.B = .5*(self.K[2]-self.K[0])
        assert (self.B + self.B.T).nnz == 0
        self.features, inv = np.unique(np.vstack(states),axis=0,return_inverse=True)
        ix = 0
        for a in self.actions:
            self.encoder.append(inv[ix:ix+len(a)])
            ix += len(a)
        self.uniform = np.full(self.S, 1/m)
        self.check(self.uniform)

    def check(self, x):
        assert x.min() >= -1e-12
        assert abs((x[self.j].sum()/self.m)-1)<1e-10
        assert abs(sum(np.sum(k@x) for k in self.K)/self.m - 1)<1e-10
        for ids,a in reversed(list(zip(self.parent,self.actions))):
            total = x.reshape(a.shape).sum(1)
            x = np.zeros(ids.max()+1)
            x[ids] = total
            assert np.allclose(x[ids], total, atol=1e-12,rtol=1e-12)
        assert abs(x.item()-1)<1e-10

    def flow(self, policies):
        x = np.ones(1)
        for prev, policy in zip(self.parent, policies):
            x = (x[prev,None]*policy).ravel()
        return x

    def backward(self, score):
        for t in reversed(range(self.n-1)):
            z = score.reshape(self.actions[t].shape)
            yield t, z
            score = np.bincount(self.parent[t], weights=z.sum(1))

    def optimize(self, score, return_plan=True, regrets=None, pi=None):
        rules = [None]*(self.n-1)
        for t in reversed(range(self.n-1)):
            z = score.reshape(self.actions[t].shape)
            if regrets is None:
                val = z.max(axis=1)
                if return_plan:
                    rules[t] = np.eye(z.shape[1])[z.argmax(axis=1)]
            else:
                val = (z*pi[t]).sum(1)
                regrets[t] = np.maximum(0., regrets[t]+z-val[:,None])
            score = np.bincount(self.parent[t], weights=val)
        return self.flow(rules) if return_plan else score.item()

    def gap(self, pair):
        return sum(self.optimize(self.B@x,False) for x in pair)

    def gain(self, pair, opponent):
        # Pair order denotes challenger seat. Opponent here/further below is
        # ordered by facing challenger seat, i.e. (incumbent col, incumbent row).
        return sum(p@(self.B@y) for p,y in zip(pair,opponent))

    def sample(self, rng, x, y, size):
        # Draw the exact joint terminal distribution, without observing hidden
        # bids in the learner. Root draws are independent with replacement.
        cdf = np.cumsum(x[self.j]*y[self.k])
        assert abs(cdf[-1]-1)<1e-8
        h = np.searchsorted(cdf, rng.random(size)*cdf[-1], side='right')
        return self.j[h], self.k[h], self.W[h]

    def em(self, obs, steps=32):
        y = self.uniform
        prev = -np.inf
        for _ in range(steps):
            z = np.zeros(self.S)
            ll = 0.
            for v,k in enumerate(self.K):
                prob = k@y
                seen = obs[:,v]>0
                assert (prob[seen]>0).all()
                ll += obs[seen,v] @ np.log(prob[seen]/self.m)
                z += k.T@np.divide(obs[:,v],prob,out=np.zeros_like(prob),where=seen)
            assert ll >= prev-1e-7
            prev = ll
            counts = y*z
            assert abs(counts.sum()-obs.sum())<1e-7
            pi = [None]*(self.n-1)
            for t,h in self.backward(counts):
                pi[t] = normalize(h)
            y = self.flow(pi)
        self.check(y)
        return self.B@y

    def robust(self, score, steps=160):
        # max_p min_z <p, .82*score+.18*Bz>. Since B is skew,
        # the opponent's action-dependent counterfactual payoff is .18*Bp.
        rp, rz = [[np.zeros_like(a,dtype=float) for a in self.actions] for _ in range(2)]
        avg = np.zeros(self.S)
        for i in range(1,steps+1):
            pi,zi = [normalize(r) for r in rp],[normalize(r) for r in rz]
            p,z = self.flow(pi), self.flow(zi)
            avg += i*p
            self.optimize(.82*score+.18*(self.B@z),False,rp,pi)
            self.optimize(.18*(self.B@p),False,rz,zi)
        x = avg/(steps*(steps+1)/2)
        self.check(x)
        return x
