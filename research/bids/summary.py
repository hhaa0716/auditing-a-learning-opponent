"""Descriptive, seed-level paired summaries. No independence across methods."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json


def load(folder,file="live"):
    with (folder/(file+".csv")).open(encoding="utf8") as f:
        return [{k:(v if k in ("method","branch") else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f)]


def summary(folder):
    allrows=load(folder)
    limits=["flat","generic","last","retain","frozen"]
    if "reference" in allrows[0]: limits.append("reference")
    groups=defaultdict(list)
    for row in allrows:
        for label in ("ALL",row["method"]):
            groups[row["speed"],label].append(row)
    totals=[]
    for (a,m),rows in groups.items():
        def avg(k):
            return mean(r[k] for r in rows)
        def n(k):
            return sum(r[k]>.03 for r in rows)
        def over(k):
            return sum(r[k]>r["gain"]+1e-10 for r in rows)
        line={"speed":a,"method":m,"n":len(rows)}
        for k in ["gap0","gain0","H","gain","gap","control"]:
            line[k]=avg(k)
        line.update(delta=avg("gain")-avg("control"),
                    abs_delta=mean(abs(r["gain"]-r["control"]) for r in rows),
                    n_drop=sum(r["gain"]<r["control"] for r in rows),
                    truth=n("gain"))
        for k in limits+["naive"]:
            line["avg_"+k]=avg(k)
            line["n_"+k]=n(k)
            line["over_"+k]=over(k)
            line["fp_"+k]=sum(r[k]>.03>=r["gain"] for r in rows)
        totals.append(line)
    return totals


def describe(folder):
    totals=summary(folder)
    with (folder/"summary.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(totals[0]))
        w.writeheader()
        w.writerows(totals)
    keys=["speed","method","gain0","H","gain","gap","control","delta","abs_delta","n_drop",
          "truth","n_flat","n_generic","n_last","n_retain","n_frozen"]
    if "n_reference" in totals[0]: keys+=["n_reference"]
    keys+=["over_naive","fp_naive"]
    print(folder.name,*keys)
    for row in totals:
        print(" ".join(f"{row[k]:.4f}" if isinstance(row[k],float) else str(row[k]) for k in keys))


if __name__=="__main__":
    import sys
    for folder in (sys.argv[1:] or ["results","mixed"]):
        describe(Path(folder))
