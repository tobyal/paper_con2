"""Rebuild UGR'16 efficiency tables and audit from the recorded observations (stdlib only)."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/supplementary/exp11_ugr16_efficiency"
STAGES = dict(preprocess="Flow Preprocessing", graph="Graph Construction",
              inference="Model Inference", total="Total")
PEAK = "2016-08-01_H12-23"
BUDGET = 30_000_000_000


def load(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def rows(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def percentile(items,p=.95):
    v = sorted(items)
    x = (len(v)-1)*p
    j = int(x)
    return v[j]+(x-j)*(v[min(j+1,len(v)-1)]-v[j])


def fix(n):
    return round(n,6)


def stats(group, stage):
    ts = [r[stage+"_ns"] for r in group]
    base = max(r["gpu_resident_bytes"] for r in group)
    gpu = max(r["gpu_peak_bytes"] for r in group) if stage in ("inference","total") else base
    return dict(mean_ms=fix(mean(ts)/1e6),median_ms=fix(median(ts)/1e6),
                p95_ms=fix(percentile(ts)/1e6),max_ms=fix(max(ts)/1e6),
                flows_s=fix(sum(r["flows"] for r in group)*1e9/sum(ts)),
                cpu_peak_rss_mb=fix(max(r[stage+"_rss_peak_bytes"] for r in group)/1e6),
                gpu_peak_allocated_mb=fix(gpu/1e6),gpu_extra_mb=fix((gpu-base)/1e6),
                cumulative_s=round(sum(ts)/1e9,9))


def detail(data):
    return {k+"_"+col:v for k in STAGES for col,v in stats(data,k).items()}


def capacity(data):
    ids = {r["graph_id"]:r for r in data}
    times = [r["total_ns"] for r in data]
    late = {r["graph_id"] for r in data if r["total_ns"]>BUDGET}
    first = list(ids.values())
    return dict(windows=len(ids), observations=len(data),flows=sum(z["flows"] for z in first),
                raw_rows=sum(z["raw_rows"] for z in first),max_flows=max(z["flows"] for z in first),
                deadline_misses=sum(t>BUDGET for t in times),windows_exceeding_30s=len(late),
                exceeding_pct=fix(100*len(late)/len(ids)),mean_budget_pct=fix(100*mean(times)/BUDGET),
                p95_budget_pct=fix(100*percentile(times)/BUDGET),max_budget_pct=fix(100*max(times)/BUDGET),
                raw_rows_per_s=fix(sum(z["raw_rows"] for z in data)*1e9/sum(times)))


def table_summary():
    ref = load("input_reference.json")
    validated = load("validated_inputs.json")
    env = load("environment.json")
    require_files = ["environment.json","input_reference.json","validated_inputs.json",
                     "source_hashes.sha256","gpu_selection.csv","gpu_load.csv","raw_timings.csv"]
    source = {line.split()[1]:line.split()[0] for line in (OUT/"source_hashes.sha256").read_text().splitlines()}
    for h in ref["sources"]:
        check(source["data/raw/realworld/ugr16/"+h["file"]]==h["sha256"], h)
    check(len(source)==3 and "data/processed/ugr16_realworld.npz" in source,"NPZ hash")
    check(env["model"]["strict"] and not env["training"] and not env["refit"] and not env["tf32"],"inference settings")
    check(env["passes"]==3 and env["model"]["dims"]==[22,110,110,30],"model")
    load_rows = rows("gpu_load.csv")
    check(len(load_rows)==env["load"]["samples"] and
          sum(int(r["other_active"])>0 for r in load_rows)==env["load"]["other_active"],"external load")
    data = [{k:(v if k in ("start_utc","block","probability_sha256") else int(v)) for k,v in r.items()}
            for r in rows("raw_timings.csv")]
    windows = ref["windows"]
    check(len(windows)==len(validated)==239 and len(data)==717,"coverage")
    groups, blocks = defaultdict(list),defaultdict(list)
    last = 0
    for j,r in enumerate(data):
        w = windows[j%239]
        v = validated[j%239]
        check(r["repeat"]==j//239+1 and all(r[k]==w[k] for k in ("graph_id","start_utc","flows","nodes","block")),j)
        check(r["graph_id"]==v["graph_id"] and all(r[k]==v[k] for k in ("raw_rows","invalid","excluded","duplicates","first_s","last_s")),j)
        check(r["flows"]==r["probability_count"]==r["raw_rows"]-r["invalid"]-r["excluded"]-r["duplicates"],j)
        check(w["epoch"]<=r["first_s"]<=r["last_s"]<w["epoch"]+30 and len(r["probability_sha256"])==64,j)
        cuts = [r[f"p{i}_ns"] for i in range(4)]
        check(last<r["start_ns"]<=cuts[0]<cuts[1]<cuts[2]<cuts[3]<=r["end_ns"],"timer sequence")
        last = r["end_ns"]
        check(r["end_ns"]-r["start_ns"]==r["total_ns"],j)
        check([r[s+"_ns"] for s in ("preprocess","graph","inference")]==[y-x for x,y in zip(cuts,cuts[1:])],j)
        check(all(r[s+"_rss_samples"]>0 and 0<r[s+"_rss_peak_bytes"]<=r["total_rss_peak_bytes"] for s in STAGES),j)
        check(0<r["gpu_resident_bytes"]<r["gpu_peak_bytes"]<=r["gpu_reserved_bytes"],j)
        groups[r["graph_id"]].append(r)
        blocks[r["block"]].append(r)
    check(len(groups)==239 and all(len(g)==3 for g in groups.values()),"repeats")
    check([len(z)//3 for z in blocks.values()]==[48,48,47,48,48],"time blocks")
    cap = capacity(data)
    check(cap["flows"]==9987507 and cap["max_flows"]==178842,"Exp 8 cohort")
    summary = [dict(stage=k,processing_stage=name,**stats(data,k)) for k,name in STAGES.items()]
    write("efficiency_summary.csv",summary)
    by_window = [dict(graph_id=i,start_utc=rs[0]["start_utc"],block=rs[0]["block"],nodes=rs[0]["nodes"],
                      **capacity(rs), **detail(rs)) for i,rs in groups.items()]
    write("efficiency_per_window.csv",by_window)
    write("efficiency_by_time_block.csv",[dict(block=b,**capacity(rs),**detail(rs)) for b,rs in blocks.items()])
    write("efficiency_by_repeat.csv",[dict(repeat=j,**capacity(g),**detail(g)) for j in (1,2,3)
                                    for g in [[r for r in data if r["repeat"]==j]]])
    largest = max(by_window,key=lambda z:z["flows"])
    slowest = max(data,key=lambda z:z["total_ns"])
    write("table_v.csv",[{k:r[k] for k in ("processing_stage","mean_ms","p95_ms","max_ms",
                                          "cpu_peak_rss_mb","gpu_peak_allocated_mb")} for r in summary])
    write("processing_capacity.csv",[dict(**cap,average_flows_per_graph=fix(cap["flows"]/cap["windows"]),
          overall_flows_s=summary[-1]["flows_s"],**{k:summary[-1][k] for k in ("mean_ms","median_ms","p95_ms","max_ms")},
          largest_graph_utc=largest["start_utc"],largest_graph_mean_ms=largest["total_mean_ms"],
          largest_graph_max_ms=largest["total_max_ms"])])
    pm = [r for r in blocks[PEAK] if int(r["start_utc"][11:13])<18]
    counts = {k:sum(v[k] for v in validated) for k in ("raw_rows","excluded","invalid","duplicates")}
    timer_gaps = [r["total_ns"]-sum(r[k+"_ns"] for k in ("preprocess","graph","inference")) for r in data]
    per = [r["total_mean_ms"] for r in by_window]
    audit = dict(environment=env,files_sha256={n:sha256((OUT/n).read_bytes()).hexdigest() for n in require_files},
                 source_sha256=source,scalers_sha256=ref["scaler_sha256"],test_start=windows[0]["start_utc"],
                 test_end=windows[-1]["start_utc"],raw_counts=counts,window_seconds=30,stride_seconds=900,
                 missing_slot_utc="2016-08-01 00:00:00",window_checks_per_replay=["raw_sha256","time","src","dst","X","y","nodes","flows","finite_probs"],
                 npz_exact_matches=len(validated),verified_replays=len(data),capacity=cap,largest_graph=largest,
                 max_observation={k:slowest[k] for k in ("graph_id","repeat","start_utc","total_ns","flows")},
                 means_of_three_by_window=dict(p95_ms=fix(percentile(per)),max_ms=max(per),
                                              exceeding_30s=sum(t>30000 for t in per)),
                 august_1_12_to_18_utc=dict(**capacity(pm),**stats(pm,"total")),
                 repeat_identical_probability_hash_windows=sum(len({r["probability_sha256"] for r in z})==1 for z in groups.values()),
                 max_timer_gap_ns=max(timer_gaps),mean_timer_gap_ns=fix(mean(timer_gaps)),
                 statistics="717 individual times; linear percentiles; sum of retained flows / sum of wall times; late if any repeat >30s",
                 memory="decimal MB; sampled process RSS; CUDA allocated incl. model (not reserved or driver context)",
                 verified=True)
    if (OUT/"output_check.json").exists():
        result = load("output_check.json")
        checks = rows("output_check.csv")
        check(result["checkpoint_sha256"]==env["model"]["sha256"],"weights for check")
        check(result["flows"]==sum(int(x["flows"]) for x in checks)==cap["flows"],"output check flows")
        check([(int(z["graph_id"]),int(z["flows"])) for z in checks]==[(w["graph_id"],w["flows"]) for w in windows],"output check order")
        check(result["max_abs_diff"]==max(float(x["max_abs_diff"]) for x in checks),"output check max")
        for field in ("threshold_crossings","above_1e_minus_5"):
            check(result[field]==sum(int(x[field]) for x in checks),field)
        audit["output_check"] = result
        for f in ("output_check.json","output_check.csv"):
            audit["files_sha256"][f]=sha256((OUT/f).read_bytes()).hexdigest()
    (OUT/"efficiency_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Verified",len(data),"observations",cap)


if __name__=="__main__":
    table_summary()
