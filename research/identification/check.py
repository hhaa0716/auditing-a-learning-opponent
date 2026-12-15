"""Independent endpoint diagnostics. No training or post-hoc test selection."""
import argparse
import csv
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
M, T, TAU = 8192, 8, 0.03
SPEEDS = (0.005, 0.25)
METHODS = ('public', 'raw', 'fit3', 'fit12', 'robust')
COHORTS = ('dice_initial', 'dice', 'bids_results', 'bids_mixed')


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    assert abs(float(x)-float(y)) < 1e-9, (x, y)


def save_or_check(path, rows, write):
    if write:
        with path.open('w', encoding='utf-8', newline='') as f:
            table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            table.writeheader()
            table.writerows(rows)
    expected = read(path)
    assert len(expected) == len(rows)
    for a, b in zip(rows, expected):
        assert list(a) == list(b)
        for k, v in a.items():
            if isinstance(v, float):
                close(v, b[k])
            else:
                assert str(v) == b[k], (k, v, b[k])


def extract_dice(d):
    """Rebuild compact input and exhibit full-history feasible minimizing policies."""
    import numpy as np
    sys.path.insert(0, str(d))
    from evalgame import br_pair, value
    for seeds, folder, names in [(range(9100, 9124), 'raw', ('public', 'tuned')),
                                  (range(9200, 9232), 'followup', ('tuned', 'counts', 'em'))]:
        for i in seeds:
            with np.load(d / folder / f'{i}.npz') as data:
                for method in names:
                    p, q, x, y, scores, hold, rates = (
                        data[method + '_' + k] for k in ('p','q','x','y','Y','holdout','a'))
                    assert scores.shape == (T,M) and hold.shape == (4*M,)
                    assert np.all(abs(scores)==1) and np.all(abs(hold)==1)
                    assert np.array_equal(rates, np.where(scores.mean(1)>.15,.2,.005))
                    # Each pure response uses its own hand and public history.
                    u, v = br_pair(p, q)
                    floor = value(p,v) - value(u,q)
                    row = dict(seed=i, method=method, attained=floor, hold_sum=int(hold.sum()))
                    row.update({f'sum_{h+1}':int(s) for h, s in enumerate(scores.sum(1))})
                    assert len(x)==len(y)==T+1
                    row.update({f'g_{h}':value(p,y[h])-value(x[h],q) for h in range(T+1)})
                    yield row


def check_bids_plans(b, plans):
    """Against the five fixed proposals explicitly construct full-tree minimizers."""
    import numpy as np
    sys.path.insert(0, str(b))
    from game import Bids
    game = Bids()
    for part, eta in [('results',0.), ('mixed',.8)]:
        folder = plans / part
        ref = np.load(folder / 'reference.npy') if eta else None
        if eta:
            game.check(ref)
        records = read(b / part / 'live.csv')
        for seed in sorted({int(r['seed']) for r in records}):
            with np.load(folder / f'plans_{seed}.npz') as data:
                probes = data['proposals']
                for i, name in enumerate(METHODS):
                    challenge = probes[i]
                    # In facing-seat order the payoff operator B is skew-symmetric.
                    reverse = [game.optimize(game.B@p) for p in challenge]
                    minimizer = [(1-eta)*v+eta*ref if eta else v for v in reverse]
                    for plan in (*challenge,*reverse,*minimizer):
                        game.check(plan)
                    for j, a in enumerate(SPEEDS):
                        (r,) = [e for e in records if int(e['seed'])==seed and
                                e['method']==name and float(e['speed'])==a]
                        close(game.gain(challenge, reverse), -float(r['H']))
                        if eta:
                            close(game.gain(challenge, [ref,ref]), r['public_gain'])
                        close(game.gain(challenge,minimizer), r.get('b',-float(r['H'])))
                        close(game.gain(challenge,data['ends'+str(j)][i]), r['gain'])


def diagnose(game, seed, method, a, h, eta, g_ref, old, latest, gain, live, frozen, drift, retain):
    b = eta*g_ref - (1-eta)*h
    close((1-a)*old+a*latest, gain)
    assert latest >= b-1e-9 and old >= -h-1e-9
    assert -1e-9 <= h <= 1+1e-9

    def worst(e):
        return min((1-r)*old+r*b for r in (max(0.,a-e), min(1.,a+e)))

    sharp = worst(0.)
    assert worst(.05) <= worst(.01)+1e-12 and worst(.01)<=sharp+1e-12
    assert sharp <= gain+1e-9
    critical = (TAU-a*b)/(1-a)
    close(sharp-TAU, (1-a)*(old-critical))
    assert (sharp>TAU) == (old>critical)
    # These are empirical checks on these particular rows, not deterministic
    # constraints on random confidence bounds in a future experiment.
    assert all(x<=gain+1e-9 for x in (live,frozen,drift,retain))
    assert not (live>TAU>=sharp)
    outcome = ('below_or_equal' if gain<=TAU else 'live_hit' if live>TAU else
               'unidentified' if sharp<=TAU else 'finite_miss')
    return dict(game=game,seed=seed,method=method,fast=int(a>.1),a=a,H=h,eta=eta,
                reference_gain=g_ref if eta else '',old=old,new=latest,b=b,gain=gain,
                drift=drift,ret=retain,rich=live,frozen=frozen,floor=sharp,
                err01=worst(.01),err05=worst(.05),critical_old=critical,
                margin=sharp-TAU,outcome=outcome)


def dice(d, compact):
    lookup = {(int(x['seed']),x['method']):x for x in compact}
    assert len(compact)==len(lookup)==144
    for label, filename, n in [('dice_initial','results.csv',48),('dice','followup.csv',96)]:
        source = read(d/filename)
        assert len(source)==n
        # Four prespecified suffixes plus one frozen evaluation; two tails.
        logterm = math.log(2*(5*n)/.05)
        for row in source:
            i, method = int(row['seed']), row['policy']
            z = lookup.pop((i, method))
            obs = [int(z[f'sum_{k}'])/M for k in range(1,T+1)]
            a = [.2 if v>.15 else .005 for v in obs]
            assert int(row['fast'])==a.count(.2)
            close(a[-1],row['last_a'])
            h = float(row['H'])
            close(z['attained'], -h)
            g = [float(z['g_0'])]
            for j in range(T):
                new = float(z[f'g_{j+1}'])
                assert new >= -h-1e-9
                g.append((1-a[j])*g[-1]+a[j]*new)
            close(g[0],row['start'])
            close(sum(g[:-1])/T,row['avg'])
            close(g[-1],row['G'])
            close(sum(obs)/T,row['sample'])
            live, drift = -math.inf, -math.inf
            for k in (1,2,4,8):
                lower = sum(obs[-k:])/k - math.sqrt(2*logterm/(M*k))
                inv = sum(1/math.prod(1-r for r in a[-j:]) for j in range(1,k+1))/k
                live = max(live,(lower+h)/inv-h)
                drift = max(drift,lower-2*sum(a[-k:]))
                if k==1:
                    close(live,row['last_exact'])
            close(live,row['exact'])
            close(drift,row['drift'])
            frozen = int(z['hold_sum'])/(4*M) - math.sqrt(2*logterm/(4*M))
            close(frozen,row['fresh'])
            yield diagnose(label,i,method,a[-1],h,0.,0.,g[-2],new,g[-1],live,frozen,drift,live)
    assert not lookup


def weights(d, radius):
    """Active-set solution of sum ((z-d_i)_+)^2 = radius^2."""
    ranked = sorted(d)
    for k in range(1,len(d)+1):
        mean = sum(ranked[:k])/k
        residual = radius**2 - sum((x-mean)**2 for x in ranked[:k])
        assert residual>=-1e-12
        z = mean + math.sqrt(max(0.,residual)/k)
        if k==len(d) or z<=ranked[k]:
            w = [max(z-x,0.) for x in d]
            close(math.hypot(*w),radius)
            return [u/sum(w) for u in w]
    raise AssertionError('empty active set')


def observed(row, n):
    l,d,w,u,e,v = [int(row[k]) for k in ('l0','d0','w0','l1','d1','w1')]
    assert l+d+w+u+e+v==n and min(l,d,w,u,e,v)>=0
    return (w+v-l-u)/n


def bids(b):
    for part, eta in [('results',0.), ('mixed',.8)]:
        source = read(b/part/'live.csv')
        block = {}
        def key(row):
            return int(row['seed']),row['method'],float(row['speed'])
        for r in read(b/part/'blocks.csv'):
            if r['method']!='uniform':
                block.setdefault(key(r),[]).append(r)
        assert len(block)==len(source)==100
        # Five (six with the reference) one-sided limits per branch.
        c = math.sqrt(2*math.log((6 if eta else 5)*len(source)/.05)/M)
        for row in source:
            i,name,a = key(row)
            hist = block.pop((i,name,a))
            assert [int(z['h']) for z in hist]==list(range(1,T+1))
            obs = [observed(z,M) for z in hist]
            for z,v in zip(hist,obs):
                close(v,z['y'])
            h, gain = float(row['H']),float(row['gain'])
            old = float(hist[-1]['g'])
            ref = float(row.get('public_gain',0))
            floor = eta*ref-(1-eta)*h
            if eta:
                close(floor,row['b'])
            raw = [float(z['g']) for z in hist]+[gain]
            for x,y in zip(raw,raw[1:]):
                assert y>=(1-a)*x+a*floor-1e-9
            rho = [(1-a)**j for j in range(T,0,-1)]
            def limit(b0):
                w = weights([(TAU-b0)*(1/r-1) for r in rho],c)
                num = sum(v*(z-b0) for v,z in zip(w,obs))-c*math.hypot(*w)
                return b0+num/sum(v/r for v,r in zip(w,rho))
            retain = limit(-h)
            close(retain,row['retain'])
            live = limit(floor)
            close(live,row.get('reference',row['retain']))
            d = [2*(1-r) for r in rho]
            w = weights(d,c)
            drift = sum(u*(z-v) for u,z,v in zip(w,obs,d))-c*math.hypot(*w)
            close(drift,row['generic'])
            frozen = observed(row,4*M)-c/2
            close(frozen,row['frozen'])
            new = (gain-(1-a)*old)/a
            yield diagnose('bids_'+part,i,name,a,h,eta,ref,old,new,gain,live,frozen,drift,retain)
        assert not block


def summary(rows):
    for game in COHORTS:
        for fast in (0,1):
            group = [r for r in rows if r['game']==game and r['fast']==fast]
            if not group:
                continue
            live = [r for r in group if r['gain']>TAU]
            report = dict(game=game,fast=fast,n=len(group),positive=len(live))
            for col in ('drift','ret','rich','frozen','floor','err01','err05'):
                report[col]=sum(r[col]>TAU for r in live)
            for status in ('unidentified','finite_miss'):
                report[status]=sum(r['outcome']==status for r in group)
            assert report['rich']+report['finite_miss']==report['floor']
            assert report['floor']+report['unidentified']==len(live)
            for col in ('gain','rich','floor','err01','err05'):
                report['min_abs_'+col]=min(abs(r[col]-TAU) for r in group)
                assert report['min_abs_'+col]>1e-8
            yield report


def main():
    if not __debug__:
        raise RuntimeError('Please enable Python assertions')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE.parent,help='directory containing dice/ and bids/')
    ap.add_argument('--archives',action='store_true',help='also reconstruct dice inputs from NPZs')
    ap.add_argument('--plans',type=Path,help='also exhibit bidding minimizers from --plans archives')
    ap.add_argument('--write',action='store_true',help='regenerate output CSVs (use a scratch copy)')
    opts = ap.parse_args()
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    d,b = opts.root.resolve()/'dice',opts.root.resolve()/'bids'
    file = HERE/'dice_blocks.csv'
    if opts.archives:
        save_or_check(file,list(extract_dice(d)),opts.write)
        print('Reconstructed dice observations, snapshot values and minimizing witnesses.')
    if opts.plans:
        check_bids_plans(b,opts.plans.resolve())
        print('Verified the minimizing witnesses for both bidding cohorts.')
    rows = [*dice(d,read(file)),*bids(b)]
    stats = list(summary(rows))
    save_or_check(HERE/'branches.csv',rows,opts.write)
    save_or_check(HERE/'summary.csv',stats,opts.write)
    print('game fast n positive live sharp unidentified finite_miss err01 err05')
    for row in stats:
        print(*(row[k] for k in 'game fast n positive rich floor unidentified finite_miss err01 err05'.split()))
    print('PASS',len(rows),'branches, including the initial dice cohort.')


if __name__=='__main__':
    main()

