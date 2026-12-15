"""Read-only quick verification, optionally with independent retraining in a temporary copy."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, os, subprocess, argparse, tempfile, shutil, csv, math
R=Path(__file__).resolve().parent
def run(d,*args):
    print('>>',d.name,*args,flush=True)
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=d,check=True)
def compare(a,b):
    with a.open(encoding='utf8') as u,b.open(encoding='utf8') as v:
        rows1=list(csv.reader(u)); rows2=list(csv.reader(v))
    assert rows1[0]==rows2[0] and len(rows1)==len(rows2)
    for i,(x,y) in enumerate(zip(rows1,rows2)):
        assert len(x)==len(y)
        for j,(s,t) in enumerate(zip(x,y)):
            if s!=t:
                assert math.isclose(float(s),float(t),abs_tol=1e-9,rel_tol=1e-9),(i,j,s,t)
def replay_dice(work):
    d=work/'dice'
    streams=[(script,seq[j::4]) for script,seq in [('train.py',range(9100,9124)),('respond.py',range(9200,9232))] for j in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(run,d,script,*seeds) for script,seeds in streams]
        for job in jobs: job.result()
    run(d,'score.py')
    run(d,'score.py','--followup')
    for k in ('results.csv','followup.csv'): compare(d/k,R/'dice'/k)
    run(d,'independent/audit.py','--jobs','3')
def main():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('--retrain',action='store_true')
    ap.add_argument('--retest-training',action='store_true',help='also train all 96 Appendix C retest seeds')
    arg=ap.parse_args()
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
    run(R/'submission','summary_checks.py')
    run(R/'submission','endpoints.py')
    run(R/'identification','check.py')
    run(R/'retest','verify.py')
    run(R/'dice','-m','evalgame.test')
    run(R/'dice','summarize.py')
    with tempfile.TemporaryDirectory(prefix='endpoint_check_') as folder:
        work=Path(folder)
        for k in ('bids','dice','submission'):
            shutil.copytree(R/k,work/k,ignore=shutil.ignore_patterns('*.npz','*.pdf','*.tex','*.sty','__pycache__'))
        run(work/'bids','reproduce.py')
        if arg.retrain:
            with ThreadPoolExecutor(max_workers=2) as pool:
                dice=pool.submit(replay_dice,work)
                run(work/'bids','reproduce.py','--work',work/'separate_goofspiel')
                dice.result()
            run(work/'submission','summary_checks.py')
            run(R/'identification','check.py','--root',work,'--archives','--plans',work/'separate_goofspiel')
    if arg.retest_training:
        run(R/'retest','regenerate.py')
    print('PASS ('+('full replay' if arg.retrain else 'quick checks')+')')
if __name__=='__main__': main()
