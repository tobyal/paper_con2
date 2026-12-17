"""Rebuild Exp 10 tables using the recorded timings, with no CUDA or model execution."""
from collections import Counter, defaultdict
from datetime import datetime
from statistics import fmean
import csv
import math
from exp10_common import (OUT as BASE, EXP6, EXP9, ROOT, SIZES, PROTOS, DATASETS, METHODS, SENSE, MAL,
                         MATCH, METRO, RES, RF, UNIFORM, FAST, TYPES, ROUTING, RNG, read, rows, sha,
                         write_csv, json_out, check)

RUNS = BASE/"runs"
SCALES = tuple(map(str,SIZES))
ALL = SCALES + PROTOS
BASIS = [(m,scope) for m in METHODS for scope in (("host",) if m==RF else ("host","gpu"))]


def q(vals,p):
    v=sorted(vals)
    a=(len(v)-1)*p
    return v[int(a)]+(a-int(a))*(v[math.ceil(a)]-v[int(a)])


def f(x):
    return f"{x:.6f}"


def collect(OUT, GPUS):
    cpu=read(RUNS/"cpu.json")
    env={dev:read(RUNS/dev/"environment.json") for dev in GPUS}
    base=env[GPUS[0]]
    for dev,a in env.items():
        check("end" in a and a["params"]==base["params"] and a["weights"]==base["weights"],dev)
        check(a["name"]=="NVIDIA RTX A6000" and not a["tf32"] and a["index"]==int(dev[-1]),dev)
        check(all(v["uniform_max_abs"]<1e-3 for v in a["checks"].values()),a)
    check(len({a["visible"] for a in env.values()})==len(GPUS),"GPU assignment")
    check(all(base["params"][m]["routing"]==v for m,v in ROUTING.items()),"Routing counts")
    paths=[("cpu",RUNS/"cpu.csv")]+[(dev,RUNS/dev/(chunk+".csv")) for dev in GPUS
                              for chunk in (*("scale_"+z for z in SCALES),*DATASETS)]
    records=[]
    seen=set()
    manifest={}
    device_of={}
    counts=Counter()
    for dev,path in paths:
        for row in rows(path):
            ds,p,w,m,s=row["dataset"],row["protocol"],row["window"],row["method"],row["scope"]
            synthetic=p in SCALES
            graph=(ds,p,w)
            check(p in ALL and (synthetic or ds in DATASETS),graph)
            check((ds=="synthetic")==synthetic==(row["workload"]=="scale"),graph)
            check(0<=int(row["rep"])<(100 if synthetic else 3),row)
            target=(m,s)
            if dev=="cpu":
                check(target==(RF,"host"),target)
            else:
                check((m in METHODS[1:] or m==UNIFORM or (synthetic and m==FAST))
                      and s in ("host","gpu") and float(row["peak_gpu_mb"])>0,target)
                if not synthetic:
                    check(device_of.setdefault((ds,w),dev)==dev,graph)
            key=(dev,graph,target,row["rep"])
            check(key not in seen,key)
            seen.add(key)
            sig=tuple(row[k] for k in ("graph_sha256","flows","targets","nodes"))
            check(manifest.setdefault(graph,sig)==sig,graph)
            check(int(row["flows"])>=int(row["targets"])>0 and 0<float(row["latency_ms"])<float("inf"),key)
            row.update(device=dev,status=TYPES[m])
            records.append(row)
            counts[dev,graph]+=1
    check(len(manifest)==1179 and len(records)==3828+56448+5400*len(GPUS) and len(device_of)==168,len(records))
    check(Counter(device_of.values())==Counter({d:168//len(GPUS) for d in GPUS}),"Unbalanced assignment")
    old=read(EXP9/"data_audit.json")
    for graph,sig in manifest.items():
        ds,p,w=graph
        scale=p in SCALES
        check(counts["cpu",graph]==(100 if scale else 3),graph)
        if scale:
            check(int(sig[1])==int(p) and all(counts[d,graph]==1800 for d in GPUS),graph)
        else:
            check(counts[device_of[ds,w],graph]==48,graph)
    protocol_sizes={}
    for p in PROTOS:
        for d in DATASETS:
            a=[v for (ds,pr,w),v in manifest.items() if (ds,pr)==(d,p)]
            check([sum(int(v[j]) for v in a) for j in (1,2)]==old[d]["total_and_evaluated"][p],(d,p))
            check(len(a)==old[d]["graphs"]["test"],(d,p))
        protocol_sizes[p]=[sum(int(v[j]) for k,v in manifest.items() if k[1]==p) for j in (1,2)]
        check({(ds,w) for ds,pr,w in manifest if pr==p}==set(device_of),p)
    check(protocol_sizes[PROTOS[5]][1]==protocol_sizes[PROTOS[0]][0],"P5 labels")
    write_csv(OUT/"raw_timings.csv",records)
    audit=dict(cpu=cpu,gpu_workers=env,raw_count=len(records),raw_sha256=sha(OUT/"raw_timings.csv"),
               chunk_hashes={p.relative_to(BASE).as_posix():sha(p) for d,p in paths},
               graph_count=len(manifest),real_windows=168,protocol_total_and_scored=protocol_sizes,
               timing="A6000; CUDA events for resident, synchronized wall for host",tf32=False,
               warmup_per_scale_and_scope=20,scale_reps_per_device=100,drift_reps_per_window=3,
               drift_warmup_per_scope=20,drift_rng=RNG,aggregation="sum(all flows) / sum(seconds); unweighted graph repetitions; linear p95",
               devices_per_synthetic_graph=len(GPUS),drift_windows_per_device=168//len(GPUS),
               memory="decimal MB: max per-call allocated increment + own model bytes + input (resident only); context and allocator reserve excluded",
               ref_f1_sha256=sha(EXP9/"table_a.csv"),exp6_sha256=sha(EXP6),
               model_fitting=False,source_types={m:TYPES[m] for m in METHODS},
               code_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
                 [*(ROOT/"scripts").glob("*exp10*.py"),*(ROOT/"scripts").glob("*exp10*.sh"),
                  *(ROOT/"src"/(k+".py") for k in ("invmoe","invmoe_v3","baselines","eval_harness","fast_sense_moe","supp_eval_utils")),
                  *(ROOT/"scripts"/(k+".py") for k in ("exp9_common","supp_exp5_fairness","supp_exp6_system"))]})
    audit["code_sha256"]=dict(sorted(audit["code_sha256"].items()))
    return records,audit


def aggregate(data):
    t=[float(r["latency_ms"]) for r in data]
    flows=sum(int(r["flows"]) for r in data)
    gpu=data[0]["device"]!="cpu"
    n=len({(r["dataset"],r["window"]) for r in data})
    return dict(graphs=n,n=len(t),flows_once=round(flows*n/len(t)),
                targets_once=round(sum(int(r["targets"]) for r in data)*n/len(t)),
                mean_flows=f(flows/len(t)),mean_ms=f(fmean(t)),median_ms=f(q(t,.5)),p95_ms=f(q(t,.95)),
                mflows_s=f(flows/(1000.*sum(t))),
                peak_gpu_mb=f(max(float(r["peak_gpu_mb"]) for r in data)) if gpu else "",
                extra_gpu_mb=f(max(float(r["extra_gpu_mb"]) for r in data)) if gpu else "")


def compare_to_p0(stats,p0):
    return dict(input_scale_ratio=f(float(stats["mean_flows"])/float(p0["mean_flows"])),
                latency_growth_ratio=f(float(stats["mean_ms"])/float(p0["mean_ms"])))


def routing(uniform,sense):
    def keyed(group):
        return {(r["device"],r["dataset"],r["window"],r["rep"]):r for r in group}
    u,v=keyed(uniform),keyed(sense)
    check(len(u)==len(uniform)==len(sense) and u.keys()==v.keys(),"Unpaired routing rows")
    check(all(abs(int(u[k]["order"])-int(v[k]["order"]))==1 for k in u),"Not consecutive")
    a=[float(u[k]["latency_ms"]) for k in u]
    b=[float(v[k]["latency_ms"]) for k in u]
    delta=[y-x for x,y in zip(a,b)]
    return dict(n=len(a),uniform_ms=f(fmean(a)),sense_ms=f(fmean(b)),delta_ms=f(fmean(delta)),
                relative_pct=f(100*fmean(delta)/fmean(a)),median_paired_delta_ms=f(q(delta,.5)),
                positive_pairs=sum(z>0 for z in delta),uniform_routing=0,sense_routing=5)


def summarize(single):
    OUT=BASE if single else BASE/"shared_four_gpu"
    OUT.mkdir(exist_ok=True)
    GPUS=("single0",) if single else tuple(f"gpu{i}" for i in range(4))
    data,audit=collect(OUT,GPUS)
    prev=read(EXP6)["part_a_strict_gpu"]
    ref={r["Method"]:r for r in rows(EXP9/"table_a.csv")}
    check(tuple(ref)==METHODS,"Wrong Table I")
    params=audit["gpu_workers"][GPUS[0]]["params"]
    table=[]
    for m in METHODS:
        table.append(dict(method=m,status=TYPES[m],device="CPU" if m==RF else "RTX A6000",
                          parameters=params[m]["total"] if m!=RF else "",
                          routing_parameters=params[m]["routing"] if m!=RF else 0,
                          trees=audit["cpu"]["trees"] if m==RF else "",tree_nodes=audit["cpu"]["nodes"] if m==RF else ""))
    write_csv(OUT/"parameter_counts.csv",table)
    stats={r["method"]:r for r in table}
    grouped=defaultdict(list)
    for r in data:
        k=(r["method"],r["scope"],r["protocol"])
        grouped[k+("all",)].append(r)
        grouped[k+(r["device"],)].append(r)
        if r["workload"]=="drift":
            grouped[k+(r["dataset"],)].append(r)
            grouped[k+((r["dataset"],r["window"]),)].append(r)
    summaries={k:aggregate(group) for k,group in grouped.items() if isinstance(k[-1],str)}
    results=[]
    for m,s in BASIS:
        for p in ALL:
            values=summaries[m,s,p,"all"]
            results.append(dict(method=m,status=TYPES[m],scope=s,protocol=p,**values,
                                **compare_to_p0(values,summaries[m,s,PROTOS[0],"all"] if p in PROTOS else summaries[m,s,SCALES[0],"all"])))
    write_csv(OUT/"efficiency_by_scale.csv",[r for r in results if r["protocol"] in SCALES])
    write_csv(OUT/"efficiency_by_protocol.csv",[r for r in results if r["protocol"] in PROTOS])
    write_csv(OUT/"efficiency_by_dataset.csv",
              (dict(dataset=d,method=m,scope=s,protocol=p,**summaries[m,s,p,d],
                    **compare_to_p0(summaries[m,s,p,d],summaries[m,s,PROTOS[0],d]))
               for d in DATASETS for m,s in BASIS for p in PROTOS))
    write_csv(OUT/"efficiency_by_device.csv",
              (dict(device=d,method=m,scope=s,protocol=p,**a)
               for (m,s,p,d),a in summaries.items() if d in GPUS))
    overall=[]
    for p in SCALES:
        for m in METHODS:
            ht=summaries[m,"host",p,"all"]
            dev=summaries.get((m,"gpu",p,"all"),{})
            overall.append(dict(**stats[m],flows=p,exp9_macro_f1=ref[m]["Overall Macro-F1"],
                                exp9_unseen=ref[m]["Unseen Drift"],exp9_acc=ref[m]["Overall ACC"],
                                host_mean_ms=ht["mean_ms"],host_p95_ms=ht["p95_ms"],host_mflows_s=ht["mflows_s"],
                                gpu_mean_ms=dev.get("mean_ms",""),gpu_p95_ms=dev.get("p95_ms",""),
                                gpu_mflows_s=dev.get("mflows_s",""),peak_gpu_mb=dev.get("peak_gpu_mb","")))
    write_csv(OUT/"overall_efficiency.csv",overall)
    write_csv(OUT/"table_v.csv",[r for r in overall if r["flows"]=="50000"])
    pair=[]
    for m,s in BASIS:
        for d,w in sorted({(r["dataset"],r["window"]) for r in grouped[m,s,PROTOS[0],"all"]}):
            p0,p5=[grouped[m,s,PROTOS[j],(d,w)] for j in (0,5)]
            a,b=aggregate(p0),aggregate(p5)
            check(a["flows_once"]==b["targets_once"] and a["n"]==b["n"]==3,(d,w))
            pair.append(dict(method=m,scope=s,dataset=d,window=w,device=p0[0]["device"],
                         p0_flows=a["flows_once"],p5_flows=b["flows_once"],p0_ms=a["mean_ms"],
                         p5_ms=b["mean_ms"],**compare_to_p0(b,a)))
    write_csv(OUT/"p0_p5_paired.csv",pair)
    rt=[]
    for level in ("all",*GPUS,*DATASETS):
        for p in (PROTOS if level in DATASETS else ALL):
            for s in ("gpu","host"):
                rt.append(dict(level=level,scope=s,protocol=p,
                               **routing(grouped[UNIFORM,s,p,level],grouped[SENSE,s,p,level])))
    write_csv(OUT/"routing_overhead.csv",[r for r in rt if r["level"]=="all"])
    write_csv(OUT/"routing_breakdown.csv",[r for r in rt if r["level"]!="all"])
    fast=[]
    for p in SCALES:
        for s in ("gpu","host"):
            a,b=summaries[SENSE,s,p,"all"],summaries[FAST,s,p,"all"]
            fast.append(dict(flows=p,scope=s,exact_ms=a["mean_ms"],fast_ms=b["mean_ms"],
                             speedup=f(float(a["mean_ms"])/float(b["mean_ms"])),
                             exact_mflows_s=a["mflows_s"],fast_mflows_s=b["mflows_s"],
                             exact_peak_mb=a["peak_gpu_mb"],fast_peak_mb=b["peak_gpu_mb"],
                             fast_p95_ms=b["p95_ms"],exact_p95_ms=a["p95_ms"]))
    write_csv(OUT/"fast_comparison.csv",fast)
    historic=[]
    for p in SCALES:
        for m,k in [(MAL,"MalMoE"),(SENSE,"SENSE_Exact"),(FAST,"FastSENSE")]:
            history=prev[p]["configs"]
            historic.append(dict(flows=p,method=m,exp6_eager_ms=history[k+"_FP32_Eager"]["mean_ms"],
                 exp6_compiled_fp16_ms=history[k+"_FP16_Compiled"]["mean_ms"],exp10_eager_ms=summaries[m,"gpu",p,"all"]["mean_ms"]))
    write_csv(OUT/"exp6_comparison.csv",historic)
    audit["n_paired_windows"]=len(pair)
    audit["n_routing_pairs"]=sum(r["n"] for r in rt if r["level"]=="all")
    audit["exp9_table_a"]=ref
    audit["timing_checks"]="unique, complete, matched graph hashes, paired order, windows and Exp 9 flow counts verified"
    if (OUT/"load_summary.csv").exists():
        audit["load_summary"]=rows(OUT/"load_summary.csv")
    json_out(OUT/"efficiency_audit.json",audit)
    print("Validated",len(data),"timings;",len(pair),"window pairs;",audit["n_routing_pairs"],"routing pairs")


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["shared","single","both"],default="both")
    mode=ap.parse_args().mode
    if mode!="single":
        summarize(False)
    if mode!="shared":
        summarize(True)
