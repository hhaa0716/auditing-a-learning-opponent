"""Read-only finite-sum and published table cross-checks. Run Python with asserts enabled."""
import csv
from pathlib import Path
import numpy as np
from selection import compute
R=Path(__file__).resolve().parent.parent
def read(f):
    with (R/f).open(encoding="utf8") as s:return list(csv.DictReader(s))
def vector(d,k):return np.array([float(r[k]) for r in d])
def tally(d,*keys):return [int(sum(vector(d,k)>.03)) for k in keys]
def budget(d,k):
    l=vector(d,k); H=vector(d,"H")
    return np.median(((l-.03)/(np.maximum(.03,l)+H))[l>.03])
for k,ref in [(2,.0508),(4,.1001),(6,.1466),(8,.1889)]:
    out=compute(k)
    assert abs(out[-2]-ref)<.00005 and max(out[2],out[-1])<=.05
    print("binomial",out)
a=read("dice/results.csv")
b=read("dice/followup.csv")
assert len(a)==48 and len(b)==96
assert tally(a,"G","exact","fresh")==[2,1,2] and not any(vector(a,"fast"))
for m,ref in zip(("tuned","counts","em"),([5,1,2,3,1,3,4],[25,4,4,5,7,7,25],[28,10,11,12,11,12,27])):
    z=[r for r in b if r['policy']==m]
    assert tally(z,"G","drift","average","free","last_exact","exact","fresh")==ref
for d in [a,b]:
    for l in "drift average free exact last_drift last_average last_free last_exact fresh".split(): assert np.all(vector(d,l)<=vector(d,'G')+1e-10)
assert sum(vector(b,'pooled')>vector(b,'G'))==5
assert sum((vector(b,'fast')>0)&(vector(b,'fast')<8))==10
assert abs(budget(b,"exact")-.0511183)<1e-7
g=read('bids/mixed/live.csv')
for a,ref in [(.005,[43,41,34,41,41]),(.25,[37,0,11,11,36])]:
    z=[r for r in read('bids/mixed/sensitivity.csv') if float(r['speed'])==a]
    assert tally(z,'gain','width_drift','reference_last','reference','frozen')==ref
f=[r for r in g if float(r['speed'])==.25]
assert len(f)==50 and tally(f,'gain','generic','retain','reference','frozen')==[37,0,0,11,36]
assert sum(vector(f,'naive')>vector(f,'gain'))==23
assert sum((vector(f,'naive')>.03)&(vector(f,'gain')<=.03))==3
assert abs(budget(f,"reference")-.03111803)<1e-7
print('Detected-case repair lower bound medians',budget(b,"exact"),budget(f,"reference"))
print('PASS: finite sums, table rows, families, detection counts and repair prices.')
