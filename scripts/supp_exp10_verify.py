"""Independent export audit with NumPy. Validates the two runs against Exp 9 and each other."""
from collections import defaultdict
from math import isclose
import numpy as np
from exp10_common import OUT, EXP9, METHODS, PROTOS, SENSE, UNIFORM, RF, FAST, rows, sha, read, check, json_out


def equal(a,b):
    check(isclose(float(a),float(b),rel_tol=0.00001,abs_tol=0.000005),(a,b))


def verify_run(base,n_cards):
    audit=read(base/"efficiency_audit.json")
    check(sha(base/"raw_timings.csv")==audit["raw_sha256"],"raw hash")
    for name,digest in audit["chunk_hashes"].items():
        check(sha(OUT/name)==digest,name)
    records=rows(base/"raw_timings.csv")
    groups=defaultdict(list)
    graphs={}
    paired={}
    for row in records:
        key=row["method"],row["scope"],row["protocol"]
        groups[key].append(row)
        graph=row["dataset"],row["protocol"],row["window"]
        graphs[graph]=row["graph_sha256"]
    count=0
    for file in ("efficiency_by_scale","efficiency_by_protocol"):
        for a in rows(base/(file+".csv")):
            m,s,p=a["method"],a["scope"],a["protocol"]
            g=groups[m,s,p]
            ms=np.array([float(r["latency_ms"]) for r in g],np.float64)
            total=sum(int(r["flows"]) for r in g)
            equal(a["mean_ms"],ms.mean())
            equal(a["p95_ms"],np.percentile(ms,95))
            equal(a["mflows_s"],total/ms.sum()/1000)
            if p in PROTOS:
                check(len(ms)==504,p)
                b=groups[m,s,PROTOS[0]]
                equal(a["input_scale_ratio"],total/sum(int(r["flows"]) for r in b))
                equal(a["latency_growth_ratio"],ms.sum()/sum(float(r["latency_ms"]) for r in b))
            else:
                check(len(ms)==100*(1 if m==RF else n_cards),p)
            if m!=RF:
                equal(a["peak_gpu_mb"],max(float(r["peak_gpu_mb"]) for r in g))
            count+=1
    check(count==150,count)
    for r in rows(base/"routing_overhead.csv"):
        scope,p=r["scope"],r["protocol"]
        sums=[]
        for m in (SENSE,UNIFORM):
            g=groups[m,scope,p]
            sums.append(sum(float(y["latency_ms"]) for y in g))
        equal(r["delta_ms"],(sums[0]-sums[1])/len(g))
        equal(r["relative_pct"],100*(sums[0]/sums[1]-1))
    original={a["Method"]:a for a in rows(EXP9/"table_a.csv")}
    for r in rows(base/"overall_efficiency.csv"):
        check(r["exp9_macro_f1"]==original[r["method"]]["Overall Macro-F1"],r)
        check(r["method"] in METHODS and r["method"]!=FAST,r)
    check(len(rows(base/"p0_p5_paired.csv"))==168*15,"P5 pair count")
    check(len(rows(base/"routing_overhead.csv"))==20,"routing")
    check(len(rows(base/"efficiency_by_dataset.csv"))==630,"dataset")
    check(len(rows(base/"table_v.csv"))==8,"Table V")
    check(len(rows(base/"fast_comparison.csv"))==6,"Fast")
    return graphs,len(records)


if __name__=="__main__":
    a,n=verify_run(OUT,1)
    b,m=verify_run(OUT/"shared_four_gpu",4)
    check(a==b and len(a)==1179,"Input mismatch")
    result=dict(verified=True,unique_graphs=len(a),single_run_rows=n,shared_run_rows=m,
        cpu_records_reused=3828,distinct_measured_calls=n+m-3828,aggregations_verified=300,
        exp9_detection_source_only=True,old_protocols_included=False)
    json_out(OUT/"verification.json",result)
    print(result)
